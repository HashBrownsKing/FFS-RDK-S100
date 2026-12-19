#!/usr/bin/env python3
"""
Real RDK S100 Board 26-ROI 3D Plane Fitting RMSE & Point-Cloud Slice Evaluator
for O2 + KL Mixed-Precision Tier A / Tier B / Tier C (.hbm) Models.

Matches Phase 3 protocol 100% identically:
  - PIL RGB -> letterbox_to_fixed (BICUBIC + edge pad) -> ImageNet normalize
  - Real RDK S100 BPU + 6-core NEON inference via libffs_l1_engine.so (ffs_l1_infer_norm)
  - unpad_2d -> rescale_disparity_strict (PIL BILINEAR * W_dst / W_src)
  - 3D Plane Fitting RMSE (SVD) on all 26 public planar ROIs (12 Middlebury-Q + 14 ETH3D)
  - 2D non-occluded stereo metrics (EPE, BP-1, BP-2, BP-3, D1)
  - Exports compact JSON to stdout (writes ZERO report files to board disk).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ffs_l1_deploy/runtime")
from ffs_l1_runtime import FFSL1S100

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

SHOWCASE_ROIS = {
    "middlebury_q__Playtable",
    "middlebury_q__ArtL",
    "middlebury_q__Shelves",
    "middlebury_q__Adirondack",
    "eth3d__electro_3l",
    "eth3d__electro_1s",
    "eth3d__delivery_area_1l",
}


def read_pfm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").rstrip()
        color = header == "PF"
        if header not in ("PF", "Pf"):
            raise ValueError(f"Not a valid PFM file: {path}")
        dim_line = f.readline().decode("ascii").strip()
        while dim_line.startswith("#"):
            dim_line = f.readline().decode("ascii").strip()
        m = re.match(r"^(\d+)\s+(\d+)$", dim_line)
        width, height = int(m.group(1)), int(m.group(2))
        scale = float(f.readline().decode("ascii").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
    shape = (height, width, 3) if color else (height, width)
    return np.flipud(np.reshape(data, shape)).copy().astype(np.float32)


def read_mask(path: Optional[str]) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path):
        return None
    raw = np.array(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    return raw == 255


def letterbox_to_fixed(img_pil: Image.Image, target_h: int, target_w: int):
    w_s, h_s = img_pil.size
    scale = min(float(target_h) / float(h_s), float(target_w) / float(w_s))
    fit_w = min(target_w, max(1, int(round(w_s * scale))))
    fit_h = min(target_h, max(1, int(round(h_s * scale))))
    resized = img_pil.resize((fit_w, fit_h), resample=Image.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None, ...]
    pad_h = target_h - fit_h
    pad_w = target_w - fit_w
    pt = pad_h // 2
    pb = pad_h - pt
    pl = pad_w // 2
    pr = pad_w - pl
    padded = np.pad(arr, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="edge")
    return padded, (pt, pb, pl, pr)


def normalize_image_np(arr_nchw_0_255: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        (arr_nchw_0_255 / np.float32(255.0) - IMAGENET_MEAN) / IMAGENET_STD,
        dtype=np.float32,
    )


def unpad_2d(arr_hw: np.ndarray, pads: Tuple[int, int, int, int]) -> np.ndarray:
    pt, pb, pl, pr = pads
    h, w = arr_hw.shape
    return arr_hw[pt : h - pb if pb > 0 else h, pl : w - pr if pr > 0 else w]


def rescale_disparity_strict(disp: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    h_src, w_src = disp.shape
    h_dst, w_dst = int(target_hw[0]), int(target_hw[1])
    if h_src == h_dst and w_src == w_dst:
        return disp.astype(np.float32, copy=True)
    scale_x = float(w_dst) / float(w_src)
    clean = np.where(np.isfinite(disp), disp, 0.0).astype(np.float32)
    resized = np.array(
        Image.fromarray(clean, mode="F").resize((w_dst, h_dst), resample=Image.BILINEAR),
        dtype=np.float32,
    )
    return resized * scale_x


def disp_to_depth(disp: np.ndarray, fx: float, baseline_m: float, doffs: float = 0.0, min_disp: float = 0.5):
    d = np.asarray(disp, dtype=np.float64)
    denom = d + float(doffs)
    valid = np.isfinite(d) & (d >= float(min_disp)) & (denom > 1e-6)
    depth = np.zeros_like(d, dtype=np.float64)
    depth[valid] = (float(fx) * float(baseline_m)) / denom[valid]
    return depth, valid


def depth_to_pointcloud(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mask: Optional[np.ndarray] = None,
    z_min: float = 0.1,
    z_max: float = 20.0,
) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m >= z_min) & (depth_m <= z_max)
    if mask is not None:
        valid &= mask.astype(bool)
    vs, us = np.nonzero(valid)
    if vs.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    zs = depth_m[vs, us]
    xs = (us.astype(np.float64) - float(cx)) * zs / float(fx)
    ys = (vs.astype(np.float64) - float(cy)) * zs / float(fy)
    return np.stack([xs, ys, zs], axis=1)


def fit_plane_svd(points: np.ndarray) -> Dict[str, float]:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        return {"rmse_mm": float("nan"), "p95_mm": float("nan"), "max_mm": float("nan"), "num_points": 0}
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    if normal[2] < 0:
        normal = -normal
    abs_dist_mm = np.abs(centered @ normal) * 1000.0
    return {
        "rmse_mm": float(np.sqrt(np.mean(abs_dist_mm ** 2))),
        "p95_mm": float(np.percentile(abs_dist_mm, 95)),
        "max_mm": float(np.max(abs_dist_mm)),
        "num_points": int(pts.shape[0]),
    }


def evaluate_plane_rmse(pred_disp: np.ndarray, calib: Dict[str, float], roi_mask: np.ndarray) -> Dict[str, float]:
    fx = calib["fx"]
    fy = calib.get("fy", fx)
    depth_pred, valid_pred = disp_to_depth(pred_disp, fx, calib["baseline_m"], doffs=calib.get("doffs", 0.0))
    pts = depth_to_pointcloud(
        depth_pred, fx, fy, calib["cx"], calib["cy"], mask=(roi_mask.astype(bool) & valid_pred)
    )
    return fit_plane_svd(pts)


def compute_stereo_metrics(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    m = valid_mask & np.isfinite(gt) & (gt > 0.0) & np.isfinite(pred)
    if not np.any(m):
        return {"EPE": float("nan"), "BP-1": float("nan"), "BP-2": float("nan"), "BP-3": float("nan"), "D1": float("nan")}
    err = np.abs(pred[m] - gt[m])
    gt_v = gt[m]
    return {
        "EPE": float(np.mean(err)),
        "BP-1": float(np.mean(err > 1.0) * 100.0),
        "BP-2": float(np.mean(err > 2.0) * 100.0),
        "BP-3": float(np.mean(err > 3.0) * 100.0),
        "D1": float(np.mean((err > 3.0) & (err > 0.05 * gt_v)) * 100.0),
    }


def infer_norm(eng: FFSL1S100, l_norm: np.ndarray, r_norm: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    lib = eng._lib
    if not hasattr(lib, "_norm_bound"):
        lib.ffs_l1_infer_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_l1_infer_norm.restype = ctypes.c_int
        lib._norm_bound = True
    lc = np.ascontiguousarray(l_norm, dtype=np.float32)
    rc = np.ascontiguousarray(r_norm, dtype=np.float32)
    disp = np.empty((eng.target_h, eng.target_w), dtype=np.float32)
    tm = (ctypes.c_double * 8)()
    ret = lib.ffs_l1_infer_norm(
        eng._handle,
        lc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        disp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tm,
    )
    if ret != 0:
        raise RuntimeError(f"ffs_l1_infer_norm failed: {ret}")
    return disp, {
        "M1_ms": float(tm[1]),
        "M2_ms": float(tm[2]),
        "M3_lookup_ms": float(tm[3]),
        "M3_bpu_ms": float(tm[4]),
        "M4_ms": float(tm[5]),
        "bpu_e2e_ms": float(tm[6]),
    }


def encode_f16_z(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--models-root", default="/root/ffs_l1_deploy/models")
    args = ap.parse_args()

    pack_dir = Path(args.pack_dir)
    idx = json.loads((pack_dir / "plane_rois_index.json").read_text(encoding="utf-8"))
    rois = idx["rois"]

    # Preload images, GT, nocc masks, ROI masks
    entries = []
    for r in rois:
        ds = r["dataset"]
        sid = r["sample_id"]
        rkey = r["roi_id"]
        im_l = Image.open(pack_dir / "data" / r["source_left"]).convert("RGB")
        im_r = Image.open(pack_dir / "data" / r["source_right"]).convert("RGB")
        gt_disp = read_pfm(str(pack_dir / "data" / r["source_gt_disp"]))
        gt_valid = np.isfinite(gt_disp) & (gt_disp > 0.0)
        nocc = read_mask(str(pack_dir / "data" / r["source_mask_nocc"])) if r.get("source_mask_nocc") else None
        valid_mask = gt_valid if nocc is None else (gt_valid & nocc)
        roi_mask = np.load(pack_dir / "rois" / r["mask_npy"]).astype(bool)
        entries.append({
            "roi_key": rkey,
            "dataset": ds,
            "sample_id": sid,
            "im_l": im_l,
            "im_r": im_r,
            "gt_disp": gt_disp,
            "valid_mask": valid_mask,
            "roi_mask": roi_mask,
            "calib": r["calib"],
        })

    tiers = [
        ("tierA", f"{args.models_root}/tierA", 6),
        ("tierB", f"{args.models_root}/tierB", 6),
        ("tierC", f"{args.models_root}/tierC", 8),
    ]

    report: Dict = {
        "board": "D-Robotics RDK S100 (Nash-e)",
        "protocol": "Phase3_exact_letterbox_bicubic_edgepad_bilinear_rescale",
        "total_rois": len(entries),
        "tiers": {},
    }

    for tname, mdir, K in tiers:
        print(f"\n>>> [REALBOARD 26-ROI] {tname} (K={K}) loading {mdir}...", file=sys.stderr, flush=True)
        eng = FFSL1S100(model_dir=mdir, iters=K, num_threads=6, prefer_fused=False)
        try:
            # 2 warmup runs
            pad_l0, _ = letterbox_to_fixed(entries[0]["im_l"], eng.target_h, eng.target_w)
            pad_r0, _ = letterbox_to_fixed(entries[0]["im_r"], eng.target_h, eng.target_w)
            ln0, rn0 = normalize_image_np(pad_l0), normalize_image_np(pad_r0)
            for _ in range(2):
                infer_norm(eng, ln0, rn0)

            per_roi = []
            showcase_roi_disp_b64: Dict[str, str] = {}
            timings_all = []
            ds_2d: Dict[str, List[Dict[str, float]]] = {"middlebury_q": [], "eth3d": []}
            rmses_all: List[float] = []
            rmses_ds: Dict[str, List[float]] = {"middlebury_q": [], "eth3d": []}

            for e in entries:
                pad_l, pads = letterbox_to_fixed(e["im_l"], eng.target_h, eng.target_w)
                pad_r, _ = letterbox_to_fixed(e["im_r"], eng.target_h, eng.target_w)
                raw_hw, tm = infer_norm(eng, normalize_image_np(pad_l), normalize_image_np(pad_r))
                timings_all.append(tm)

                pred_unpad = unpad_2d(raw_hw, pads)
                pred_eval = rescale_disparity_strict(pred_unpad, e["gt_disp"].shape)

                m2d = compute_stereo_metrics(pred_eval, e["gt_disp"], e["valid_mask"])
                pm = evaluate_plane_rmse(pred_eval, e["calib"], e["roi_mask"])
                rmse_mm = float(pm["rmse_mm"])
                rmses_all.append(rmse_mm)
                rmses_ds[e["dataset"]].append(rmse_mm)
                ds_2d[e["dataset"]].append(m2d)

                per_roi.append({
                    "roi_key": e["roi_key"],
                    "dataset": e["dataset"],
                    "sample_id": e["sample_id"],
                    "plane_rmse_mm": round(rmse_mm, 4),
                    "plane_p95_mm": round(float(pm["p95_mm"]), 4),
                    "plane_max_mm": round(float(pm["max_mm"]), 4),
                    "plane_points": int(pm["num_points"]),
                    "EPE": round(m2d["EPE"], 4),
                    "BP-1": round(m2d["BP-1"], 3),
                    "BP-2": round(m2d["BP-2"], 3),
                    "D1": round(m2d["D1"], 3),
                })

                if e["roi_key"] in SHOWCASE_ROIS:
                    # Save ONLY ROI pixels (float16 zlib+b64, ~8KB per ROI) -> 100% exact slice & hist locally!
                    showcase_roi_disp_b64[e["roi_key"]] = encode_f16_z(pred_eval[e["roi_mask"]])

                print(
                    f"  [{tname}] {e['roi_key']:30s} | PlaneRMSE={rmse_mm:6.3f}mm | "
                    f"EPE={m2d['EPE']:.3f} BP-1={m2d['BP-1']:.2f}% BP-2={m2d['BP-2']:.2f}% | "
                    f"BPU+NEON={tm['bpu_e2e_ms']:.1f}ms",
                    file=sys.stderr,
                    flush=True,
                )

            avg_tm = {k: round(float(np.mean([x[k] for x in timings_all])), 3) for k in timings_all[0].keys()}
            avg_tm["bpu_fps"] = round(1000.0 / avg_tm["bpu_e2e_ms"], 2)

            def _agg2d(lst):
                return {k: round(float(np.mean([x[k] for x in lst])), 3) for k in lst[0].keys()}

            report["tiers"][tname] = {
                "resolution": f"{eng.target_h}x{eng.target_w}",
                "iters": K,
                "models": eng.model_files,
                "plane_rmse_26_mean_mm": round(float(np.mean(rmses_all)), 4),
                "plane_rmse_26_median_mm": round(float(np.median(rmses_all)), 4),
                "plane_rmse_mb12_mean_mm": round(float(np.mean(rmses_ds["middlebury_q"])), 4),
                "plane_rmse_eth14_mean_mm": round(float(np.mean(rmses_ds["eth3d"])), 4),
                "metrics_mb12_nocc": _agg2d(ds_2d["middlebury_q"]),
                "metrics_eth14_nocc": _agg2d(ds_2d["eth3d"]),
                "mean_timings_ms": avg_tm,
                "per_roi": per_roi,
                "showcase_roi_disp_f16_zlib_b64": showcase_roi_disp_b64,
            }
            print(
                f">>> [{tname} DONE] 26-ROI Mean Plane RMSE = {report['tiers'][tname]['plane_rmse_26_mean_mm']:.4f} mm "
                f"(MB12={report['tiers'][tname]['plane_rmse_mb12_mean_mm']:.3f}mm, ETH14={report['tiers'][tname]['plane_rmse_eth14_mean_mm']:.3f}mm) | "
                f"MB12 BP-2={report['tiers'][tname]['metrics_mb12_nocc']['BP-2']:.2f}% | "
                f"ETH14 BP-1={report['tiers'][tname]['metrics_eth14_nocc']['BP-1']:.2f}% | "
                f"FPS={avg_tm['bpu_fps']}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            eng.close()

    print("===JSON_START===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
