#!/usr/bin/env python3
"""
Real RDK S100 Board Large-Sample Public Benchmark Evaluator
(Middlebury-Q 15/15 Full + ETH3D 27/27 Full + KITTI-15 40 Evenly-Spaced = 82 Stereo Pairs)
for O2 + KL Mixed-Precision Tier A / Tier B / Tier C (.hbm) Models.

Matches Phase 2/3 evaluation protocol 100% identically:
  - PIL RGB -> letterbox_to_fixed (BICUBIC + edge pad) -> ImageNet normalize
  - Real RDK S100 BPU + 6-core NEON inference via libffs_l1_engine.so (ffs_l1_infer_norm)
  - unpad_2d -> rescale_disparity_strict (PIL BILINEAR * W_dst / W_src)
  - KITTI-15 uses 16-bit PNG / 256.0 & max_disp_gt = 192.0 (nocc mask if present)
  - Middlebury-Q / ETH3D use .pfm & mask0nocc.png == 255
  - Prints compact JSON to stdout (writes ZERO report files to board disk).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ffs_l1_deploy/runtime")
from ffs_l1_runtime import FFSL1S100

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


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


def read_disp_auto(path: str, dataset: str) -> Tuple[np.ndarray, np.ndarray]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pfm":
        arr = read_pfm(path)
        valid = np.isfinite(arr) & (arr > 0.0)
        return arr, valid
    if ext == ".png":
        raw = np.array(Image.open(path))
        if raw.dtype == np.uint16 or dataset.lower().startswith("kitti"):
            raw16 = np.array(Image.open(path), dtype=np.uint16)
            valid = raw16 > 0
            disp = raw16.astype(np.float32) / 256.0
            disp[~valid] = 0.0
            return disp, valid
        arr = raw.astype(np.float32)
        valid = np.isfinite(arr) & (arr > 0.0)
        return arr, valid
    raise ValueError(f"Unsupported disparity extension: {path}")


def read_mask(path: Optional[str], dataset: str) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path):
        return None
    raw = np.array(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    ds = dataset.lower()
    if "middlebury" in ds or "eth3d" in ds:
        return raw == 255
    return raw > 0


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


def compute_stereo_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    max_disp_gt: Optional[float] = None,
) -> Dict[str, float]:
    m = valid_mask & np.isfinite(gt) & (gt > 0.0) & np.isfinite(pred)
    if max_disp_gt is not None:
        m &= (gt < float(max_disp_gt))
    if not np.any(m):
        return {"EPE": float("nan"), "RMSE": float("nan"), "BP-1": float("nan"), "BP-2": float("nan"), "BP-3": float("nan"), "D1": float("nan")}
    err = np.abs(pred[m] - gt[m])
    gt_v = gt[m]
    return {
        "EPE": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--models-root", default="/root/ffs_l1_deploy/models")
    args = ap.parse_args()

    wdir = Path(args.work_dir)
    datasets: Dict[str, List[Dict]] = {}
    for mf in sorted(wdir.glob("manifest_*.json")):
        d = json.loads(mf.read_text(encoding="utf-8"))
        for ds_name, items in d["datasets"].items():
            datasets.setdefault(ds_name, []).extend(items)

    # Preload GT & paths
    loaded: Dict[str, List[Dict]] = {}
    for ds_name in ("middlebury_q", "eth3d", "kitti15"):
        if ds_name not in datasets:
            continue
        lst = []
        for it in datasets[ds_name]:
            lp = str(wdir / "data" / it["left"])
            rp = str(wdir / "data" / it["right"])
            gp = str(wdir / "data" / it["gt_disp"])
            mp = str(wdir / "data" / it["mask_nocc"]) if it.get("mask_nocc") else None
            gt_disp, gt_valid = read_disp_auto(gp, ds_name)
            nocc = read_mask(mp, ds_name) if mp else None
            valid_mask = gt_valid if nocc is None else (gt_valid & nocc)
            lst.append({
                "sample_id": it["sample_id"],
                "left_path": lp,
                "right_path": rp,
                "gt_disp": gt_disp,
                "valid_mask": valid_mask,
            })
        loaded[ds_name] = lst
        print(f"Loaded dataset {ds_name}: {len(lst)} pairs", file=sys.stderr, flush=True)

    tiers = [
        ("tierA", f"{args.models_root}/tierA", 6),
        ("tierB", f"{args.models_root}/tierB", 6),
        ("tierC", f"{args.models_root}/tierC", 8),
    ]

    report: Dict = {
        "board": "D-Robotics RDK S100 (Nash-e)",
        "protocol": "Phase2_3_exact_letterbox_bicubic_edgepad_bilinear_rescale",
        "counts": {k: len(v) for k, v in loaded.items()},
        "tiers": {},
    }

    for tname, mdir, K in tiers:
        print(f"\n>>> [REALBOARD FULL] {tname} (K={K}) loading {mdir}...", file=sys.stderr, flush=True)
        eng = FFSL1S100(model_dir=mdir, iters=K, num_threads=6, prefer_fused=False)
        try:
            # 3 warmup runs
            first_ds = next(iter(loaded.values()))
            im_l0 = Image.open(first_ds[0]["left_path"]).convert("RGB")
            im_r0 = Image.open(first_ds[0]["right_path"]).convert("RGB")
            pl0, _ = letterbox_to_fixed(im_l0, eng.target_h, eng.target_w)
            pr0, _ = letterbox_to_fixed(im_r0, eng.target_h, eng.target_w)
            ln0, rn0 = normalize_image_np(pl0), normalize_image_np(pr0)
            for _ in range(3):
                infer_norm(eng, ln0, rn0)

            tier_res: Dict = {
                "resolution": f"{eng.target_h}x{eng.target_w}",
                "iters": K,
                "models": eng.model_files,
                "datasets": {},
            }
            all_timings = []

            for ds_name, entries in loaded.items():
                max_gt = 192.0 if ds_name == "kitti15" else None
                per_sample = []
                ds_timings = []
                for idx_i, e in enumerate(entries):
                    im_l = Image.open(e["left_path"]).convert("RGB")
                    im_r = Image.open(e["right_path"]).convert("RGB")
                    pl, pads = letterbox_to_fixed(im_l, eng.target_h, eng.target_w)
                    pr, _ = letterbox_to_fixed(im_r, eng.target_h, eng.target_w)
                    raw_hw, tm = infer_norm(eng, normalize_image_np(pl), normalize_image_np(pr))
                    ds_timings.append(tm)
                    all_timings.append(tm)

                    pred_unpad = unpad_2d(raw_hw, pads)
                    pred_eval = rescale_disparity_strict(pred_unpad, e["gt_disp"].shape)
                    m2d = compute_stereo_metrics(pred_eval, e["gt_disp"], e["valid_mask"], max_disp_gt=max_gt)
                    per_sample.append({
                        "sample_id": e["sample_id"],
                        "EPE": round(m2d["EPE"], 4),
                        "RMSE": round(m2d["RMSE"], 4),
                        "BP-1": round(m2d["BP-1"], 3),
                        "BP-2": round(m2d["BP-2"], 3),
                        "BP-3": round(m2d["BP-3"], 3),
                        "D1": round(m2d["D1"], 3),
                        "bpu_e2e_ms": round(tm["bpu_e2e_ms"], 2),
                    })

                agg = {}
                for k in ("EPE", "RMSE", "BP-1", "BP-2", "BP-3", "D1"):
                    vals = [x[k] for x in per_sample if np.isfinite(x[k])]
                    agg[k] = round(float(np.mean(vals)), 3)
                    agg[f"{k}_median"] = round(float(np.median(vals)), 3)
                ds_bpu = [x["bpu_e2e_ms"] for x in ds_timings]
                agg["n_samples"] = len(per_sample)
                agg["mean_bpu_e2e_ms"] = round(float(np.mean(ds_bpu)), 2)
                agg["mean_bpu_fps"] = round(1000.0 / float(np.mean(ds_bpu)), 2)
                tier_res["datasets"][ds_name] = {
                    "summary": agg,
                    "per_sample": per_sample,
                }
                print(
                    f"  [{tname}] {ds_name:14s} (N={len(per_sample):2d}) | "
                    f"EPE={agg['EPE']:.3f} (med {agg['EPE_median']:.3f}) | "
                    f"BP-1={agg['BP-1']:.2f}% BP-2={agg['BP-2']:.2f}% D1={agg['D1']:.2f}% | "
                    f"BPU+NEON={agg['mean_bpu_e2e_ms']:.1f}ms ({agg['mean_bpu_fps']:.2f} FPS)",
                    file=sys.stderr,
                    flush=True,
                )

            avg_tm = {k: round(float(np.mean([x[k] for x in all_timings])), 3) for k in all_timings[0].keys()}
            avg_tm["p50_bpu_e2e_ms"] = round(float(np.percentile([x["bpu_e2e_ms"] for x in all_timings], 50)), 2)
            avg_tm["p95_bpu_e2e_ms"] = round(float(np.percentile([x["bpu_e2e_ms"] for x in all_timings], 95)), 2)
            avg_tm["bpu_fps"] = round(1000.0 / avg_tm["bpu_e2e_ms"], 2)
            tier_res["overall_timings_ms"] = avg_tm
            report["tiers"][tname] = tier_res
        finally:
            eng.close()

    print("===JSON_START===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
