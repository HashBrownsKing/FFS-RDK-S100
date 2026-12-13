#!/usr/bin/env python3
"""
Fast-FoundationStereo Tier C (256x320, D'=32, K*=8) End-to-End BPU Runtime
for D-Robotics RDK S100 (Nash-e, UCP 3.13.6 / HBRT 4.7.5).

Backends:
  - cpp    : Zero-copy C++ UCP/DNN engine (libffs_tierC_zc.so). All 15 intermediate
             tensors stay permanently in BPU physical DMA memory with ping-pong buffers
             for M3 iterations, plus fused C++ BGR->RGB+ImageNet normalization (~18 FPS!).
  - python : Fallback hbm_runtime Python backend (~8.7 FPS due to per-step NumPy copies).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)


def read_pfm(path: str) -> np.ndarray:
    """Read a Middlebury/ETH3D Portable FloatMap (.pfm) file."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").rstrip()
        color = header == "PF"
        if header not in ("PF", "Pf"):
            raise ValueError(f"Not a valid PFM file: {path} (header={header!r})")
        dim_line = f.readline().decode("ascii").strip()
        while dim_line.startswith("#"):
            dim_line = f.readline().decode("ascii").strip()
        m = re.match(r"^(\d+)\s+(\d+)$", dim_line)
        if not m:
            raise ValueError(f"Malformed PFM dimensions in {path}: {dim_line!r}")
        width, height = int(m.group(1)), int(m.group(2))
        scale = float(f.readline().decode("ascii").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
    shape = (height, width, 3) if color else (height, width)
    return np.flipud(np.reshape(data, shape)).copy().astype(np.float32)


def compute_stereo_metrics(
    pred_disp: np.ndarray,
    gt_disp: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute EPE, RMSE, BP-1/2/3, and KITTI D1 on valid ground-truth pixels."""
    pred = np.asarray(pred_disp, dtype=np.float64)
    gt = np.asarray(gt_disp, dtype=np.float64)
    mask = np.isfinite(gt) & np.isfinite(pred) & (gt > 0.0)
    if valid_mask is not None:
        mask &= valid_mask.astype(bool)
    n_valid = int(mask.sum())
    if n_valid == 0:
        return {"valid_pixels": 0, "EPE": float("nan"), "RMSE": float("nan"), "BP-1": float("nan"), "BP-2": float("nan"), "BP-3": float("nan"), "D1": float("nan")}
    abs_err = np.abs(pred[mask] - gt[mask])
    gt_valid = gt[mask]
    d1_bad = (abs_err > 3.0) & ((abs_err / gt_valid) > 0.05)
    return {
        "valid_pixels": n_valid,
        "EPE": float(np.mean(abs_err)),
        "RMSE": float(np.sqrt(np.mean(abs_err ** 2))),
        "BP-1": float(100.0 * np.mean(abs_err > 1.0)),
        "BP-2": float(100.0 * np.mean(abs_err > 2.0)),
        "BP-3": float(100.0 * np.mean(abs_err > 3.0)),
        "D1": float(100.0 * np.mean(d1_bad)),
    }


def colorize_disparity(disp: np.ndarray, vmax: Optional[float] = None) -> np.ndarray:
    """Convert 2D float32 disparity map to BGR TURBO/JET visualization."""
    valid = np.isfinite(disp) & (disp > 0)
    if vmax is None:
        vmax = float(np.percentile(disp[valid], 99.0)) if np.any(valid) else 1.0
        vmax = max(vmax, 1e-3)
    norm = np.clip(disp / vmax, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(u8, cmap)


class FFSTierCS100:
    """End-to-end Tier C (256x320, K*=8) Fast-FoundationStereo BPU Runtime for RDK S100."""

    TARGET_H = 256
    TARGET_W = 320
    M2_IN_KEYS = ("feat_l4", "feat_l8", "feat_l16", "feat_l32", "feat_r4")

    def __init__(
        self,
        model_dir: str = "/root/ffs_tierC_deploy/models",
        iters: int = 8,
        backend: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.iters = int(iters)
        self.load_timings_ms: Dict[str, float] = {}
        self._zc_lib = None
        self._zc_handle = None

        paths = {
            "m1": self.model_dir / "s100_TierC_M1_featurenet_TrackB_4D.hbm",
            "m2": self.model_dir / "s100_TierC_M2_costnet_TrackB_4D.hbm",
            "m3": self.model_dir / "s100_TierC_M3_refine_E2_step_TrackB_4D.hbm",
            "m4": self.model_dir / "s100_TierC_M4_upsample_TrackB_4D.hbm",
        }
        for p in paths.values():
            if not p.exists():
                raise FileNotFoundError(f"Missing Tier C HBM model: {p}")

        so_path = Path(__file__).resolve().parent / "libffs_tierC_zc.so"
        if backend == "auto":
            backend = "cpp" if so_path.exists() else "python"
        self.backend = backend

        if self.backend == "cpp":
            if not so_path.exists():
                raise FileNotFoundError(f"Missing zero-copy library: {so_path}. Run build_zerocopy.sh first.")
            self._init_cpp(so_path, paths)
        elif self.backend == "python":
            self._init_python(paths)
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (choose 'auto', 'cpp', or 'python')")

    def _init_cpp(self, so_path: Path, paths: Dict[str, Path]) -> None:
        lib = ctypes.CDLL(str(so_path))
        lib.ffs_zc_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_zc_create.restype = ctypes.c_void_p

        lib.ffs_zc_infer_bgr.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_zc_infer_bgr.restype = ctypes.c_int

        lib.ffs_zc_infer_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_zc_infer_norm.restype = ctypes.c_int

        lib.ffs_zc_destroy.argtypes = [ctypes.c_void_p]
        lib.ffs_zc_destroy.restype = None

        lt = (ctypes.c_double * 3)()
        handle = lib.ffs_zc_create(
            str(paths["m1"]).encode("utf-8"),
            str(paths["m2"]).encode("utf-8"),
            str(paths["m3"]).encode("utf-8"),
            str(paths["m4"]).encode("utf-8"),
            self.iters,
            lt,
        )
        if not handle:
            raise RuntimeError("ffs_zc_create() failed to initialize zero-copy C++ BPU engine.")
        self._zc_lib = lib
        self._zc_handle = handle
        self.load_timings_ms = {
            "load_models_ms": round(float(lt[0]), 2),
            "alloc_mem_ms": round(float(lt[1]), 2),
            "total_load_ms": round(float(lt[2]), 2),
        }

    def _init_python(self, paths: Dict[str, Path]) -> None:
        from hbm_runtime import HB_HBMRuntime

        t_all = time.perf_counter()
        self.m1, self.m1_name = self._load_one_py(HB_HBMRuntime, "M1", paths["m1"])
        self.m2, self.m2_name = self._load_one_py(HB_HBMRuntime, "M2", paths["m2"])
        self.m3, self.m3_name = self._load_one_py(HB_HBMRuntime, "M3", paths["m3"])
        self.m4, self.m4_name = self._load_one_py(HB_HBMRuntime, "M4", paths["m4"])
        self.load_timings_ms["total_load_ms"] = round((time.perf_counter() - t_all) * 1000.0, 2)

    def _load_one_py(self, cls, tag: str, path: Path):
        t0 = time.perf_counter()
        rt = cls(str(path))
        self.load_timings_ms[f"{tag}_load_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return rt, rt.model_names[0]

    def close(self) -> None:
        if self._zc_lib is not None and self._zc_handle is not None:
            self._zc_lib.ffs_zc_destroy(self._zc_handle)
            self._zc_handle = None

    def __del__(self) -> None:
        self.close()

    def preprocess(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        l_rs = cv2.resize(left_bgr, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
        r_rs = cv2.resize(right_bgr, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
        l_rgb = cv2.cvtColor(l_rs, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None, ...].astype(np.float32)
        r_rgb = cv2.cvtColor(r_rs, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None, ...].astype(np.float32)
        l_norm = np.ascontiguousarray((l_rgb - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)
        r_norm = np.ascontiguousarray((r_rgb - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)
        return l_norm, r_norm

    def infer_norm(self, left_norm: np.ndarray, right_norm: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.backend == "cpp":
            l_c = np.ascontiguousarray(left_norm, dtype=np.float32)
            r_c = np.ascontiguousarray(right_norm, dtype=np.float32)
            disp_out = np.empty((self.TARGET_H, self.TARGET_W), dtype=np.float32)
            tm = (ctypes.c_double * 7)()
            ret = self._zc_lib.ffs_zc_infer_norm(
                self._zc_handle,
                l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                disp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                tm,
            )
            if ret != 0:
                raise RuntimeError(f"ffs_zc_infer_norm failed with code {ret}")
            return disp_out, self._pack_cpp_timings(tm)

        t_start = time.perf_counter()
        t0 = time.perf_counter()
        o_m1 = self.m1.run({"left_image": left_norm, "right_image": right_norm})[self.m1_name]
        t_m1 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        o_m2 = self.m2.run({k: o_m1[k] for k in self.M2_IN_KEYS})[self.m2_name]
        t_m2 = (time.perf_counter() - t0) * 1000.0

        m3_feed = {
            "inp": o_m1["inp"],
            "att": o_m1["att"],
            "att_inv": o_m1["att_inv"],
            "geo_vol_lvl0": o_m2["geo_vol_lvl0"],
            "geo_vol_lvl1": o_m2["geo_vol_lvl1"],
            "init_corr_lvl0": o_m2["init_corr_lvl0"],
            "init_corr_lvl1": o_m2["init_corr_lvl1"],
        }
        disp = o_m2["init_disp"]
        h = o_m1["h_0"]

        t0 = time.perf_counter()
        for _ in range(self.iters):
            m3_feed["disp_in"] = disp
            m3_feed["h_in"] = h
            o_m3 = self.m3.run(m3_feed)[self.m3_name]
            disp = o_m3["disp_out"]
            h = o_m3["h_out"]
        t_m3_total = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        o_m4 = self.m4.run({"disp_out": disp, "h_out": h, "stem_2x": o_m1["stem_2x"]})[self.m4_name]
        t_m4 = (time.perf_counter() - t0) * 1000.0

        bpu_e2e_ms = (time.perf_counter() - t_start) * 1000.0
        disp_2d = np.squeeze(o_m4["disparity"], axis=(0, 1)).astype(np.float32)
        return disp_2d, {
            "M1_ms": t_m1,
            "M2_ms": t_m2,
            "M3_total_ms": t_m3_total,
            "M3_step_ms": t_m3_total / max(self.iters, 1),
            "M4_ms": t_m4,
            "bpu_e2e_ms": bpu_e2e_ms,
            "bpu_fps": 1000.0 / max(bpu_e2e_ms, 1e-6),
        }

    def _pack_cpp_timings(self, tm) -> Dict[str, float]:
        bpu_ms = float(tm[5])
        return {
            "cpp_norm_ms": float(tm[0]),
            "M1_ms": float(tm[1]),
            "M2_ms": float(tm[2]),
            "M3_total_ms": float(tm[3]),
            "M3_step_ms": float(tm[3]) / max(self.iters, 1),
            "M4_ms": float(tm[4]),
            "bpu_e2e_ms": bpu_ms,
            "bpu_fps": 1000.0 / max(bpu_ms, 1e-6),
            "cpp_total_ms": float(tm[6]),
        }

    def infer_images(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        restore_orig_size: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        orig_h, orig_w = left_bgr.shape[:2]
        t_total = time.perf_counter()

        if self.backend == "cpp":
            t0 = time.perf_counter()
            if orig_h != self.TARGET_H or orig_w != self.TARGET_W:
                l_rs = cv2.resize(left_bgr, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
                r_rs = cv2.resize(right_bgr, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
            else:
                l_rs, r_rs = left_bgr, right_bgr
            l_rs = np.ascontiguousarray(l_rs, dtype=np.uint8)
            r_rs = np.ascontiguousarray(r_rs, dtype=np.uint8)
            resize_ms = (time.perf_counter() - t0) * 1000.0

            disp_low = np.empty((self.TARGET_H, self.TARGET_W), dtype=np.float32)
            tm = (ctypes.c_double * 7)()
            ret = self._zc_lib.ffs_zc_infer_bgr(
                self._zc_handle,
                l_rs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                r_rs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                disp_low.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                tm,
            )
            if ret != 0:
                raise RuntimeError(f"ffs_zc_infer_bgr failed with code {ret}")
            timings = self._pack_cpp_timings(tm)
            pre_ms = resize_ms + timings["cpp_norm_ms"]
        else:
            t0 = time.perf_counter()
            l_norm, r_norm = self.preprocess(left_bgr, right_bgr)
            pre_ms = (time.perf_counter() - t0) * 1000.0
            disp_low, timings = self.infer_norm(l_norm, r_norm)

        t0 = time.perf_counter()
        if restore_orig_size and (orig_h != self.TARGET_H or orig_w != self.TARGET_W):
            scale_x = float(orig_w) / float(self.TARGET_W)
            disp_out = cv2.resize(disp_low, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) * scale_x
        else:
            disp_out = disp_low
        post_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_total) * 1000.0
        timings["preproc_ms"] = pre_ms
        timings["postproc_ms"] = post_ms
        timings["total_e2e_ms"] = total_ms
        timings["total_fps"] = 1000.0 / max(total_ms, 1e-6)
        return disp_out.astype(np.float32), disp_low, timings


def eval_and_save_pair(
    engine: FFSTierCS100,
    name: str,
    left_path: Path,
    right_path: Path,
    out_dir: Path,
    gt_path: Optional[Path] = None,
    mask_path: Optional[Path] = None,
    warmup: int = 5,
    repeat: int = 30,
) -> Dict:
    left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        raise FileNotFoundError(f"Failed to read stereo pair: {left_path}, {right_path}")

    for _ in range(warmup):
        engine.infer_images(left_bgr, right_bgr, restore_orig_size=True)

    runs: List[Dict[str, float]] = []
    disp_orig = None
    disp_low = None
    for _ in range(repeat):
        disp_orig, disp_low, tm = engine.infer_images(left_bgr, right_bgr, restore_orig_size=True)
        runs.append(tm)

    avg_tm = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0].keys()}
    avg_tm["bpu_fps"] = round(1000.0 / avg_tm["bpu_e2e_ms"], 2)
    avg_tm["total_fps"] = round(1000.0 / avg_tm["total_e2e_ms"], 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(out_dir / f"{name}_disp_256x320.npy"), disp_low)

    left_small = cv2.resize(left_bgr, (engine.TARGET_W, engine.TARGET_H), interpolation=cv2.INTER_LINEAR)
    disp_vis = colorize_disparity(disp_low)
    side_by_side = np.concatenate([left_small, disp_vis], axis=1)
    cv2.imwrite(str(out_dir / f"{name}_vis.png"), side_by_side)

    rec: Dict = {
        "sample": name,
        "orig_hw": [int(left_bgr.shape[0]), int(left_bgr.shape[1])],
        "disp_256x320_min": round(float(disp_low.min()), 3),
        "disp_256x320_max": round(float(disp_low.max()), 3),
        "disp_256x320_mean": round(float(disp_low.mean()), 3),
        "timings": avg_tm,
    }

    if gt_path is not None and gt_path.exists():
        gt = read_pfm(str(gt_path)) if gt_path.suffix.lower() == ".pfm" else np.load(str(gt_path)).astype(np.float32)
        nocc = None
        if mask_path is not None and mask_path.exists():
            m_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m_img is not None and m_img.shape == gt.shape:
                nocc = m_img == 255
        rec["metrics_all"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in compute_stereo_metrics(disp_orig, gt).items()}
        if nocc is not None:
            rec["metrics_nocc"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in compute_stereo_metrics(disp_orig, gt, nocc).items()}

    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="RDK S100 Tier C Fast-FoundationStereo BPU Runtime")
    ap.add_argument("--model-dir", default="/root/ffs_tierC_deploy/models", help="Directory containing 4 Tier C .hbm models")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpp", "python"], help="Inference backend")
    ap.add_argument("--iters", type=int, default=8, help="Number of M3 refinement iterations (Tier C default: 8)")
    ap.add_argument("--left", type=str, default=None, help="Left image path (single-pair mode)")
    ap.add_argument("--right", type=str, default=None, help="Right image path (single-pair mode)")
    ap.add_argument("--gt", type=str, default=None, help="Optional GT disparity (.pfm/.npy)")
    ap.add_argument("--mask", type=str, default=None, help="Optional non-occluded mask PNG")
    ap.add_argument("--sample-dir", type=str, default=None, help="Directory of stereo sample folders (im0.png/im1.png)")
    ap.add_argument("--out", type=str, default="/root/ffs_tierC_deploy/outputs", help="Output directory")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup runs per pair")
    ap.add_argument("--repeat", type=int, default=30, help="Timed runs per pair")
    args = ap.parse_args()

    engine = FFSTierCS100(model_dir=args.model_dir, iters=args.iters, backend=args.backend)
    print(f"[Tier C Deploy] Backend={engine.backend} | K*={args.iters} | Load={engine.load_timings_ms}")

    out_dir = Path(args.out)
    results: List[Dict] = []

    try:
        if args.left and args.right:
            rec = eval_and_save_pair(
                engine,
                name=Path(args.left).stem,
                left_path=Path(args.left),
                right_path=Path(args.right),
                out_dir=out_dir,
                gt_path=Path(args.gt) if args.gt else None,
                mask_path=Path(args.mask) if args.mask else None,
                warmup=args.warmup,
                repeat=args.repeat,
            )
            results.append(rec)
        elif args.sample_dir:
            sroot = Path(args.sample_dir)
            for sub in sorted(p for p in sroot.iterdir() if p.is_dir()):
                lp, rp = sub / "im0.png", sub / "im1.png"
                if not (lp.exists() and rp.exists()):
                    continue
                gt_p = sub / "disp0GT.pfm"
                mask_p = sub / "mask0nocc.png"
                rec = eval_and_save_pair(
                    engine,
                    name=sub.name,
                    left_path=lp,
                    right_path=rp,
                    out_dir=out_dir,
                    gt_path=gt_p if gt_p.exists() else None,
                    mask_path=mask_p if mask_p.exists() else None,
                    warmup=args.warmup,
                    repeat=args.repeat,
                )
                results.append(rec)
                tm = rec["timings"]
                m_str = ""
                if "metrics_nocc" in rec:
                    mn = rec["metrics_nocc"]
                    m_str = f" | nocc EPE={mn['EPE']:.2f}px BP-2={mn['BP-2']:.2f}% D1={mn['D1']:.2f}%"
                print(
                    f"  [{sub.name:12s}] BPU={tm['bpu_e2e_ms']:6.2f}ms ({tm['bpu_fps']:5.2f} FPS) "
                    f"| Total={tm['total_e2e_ms']:6.2f}ms ({tm['total_fps']:5.2f} FPS) "
                    f"[M1={tm['M1_ms']:.2f} M2={tm['M2_ms']:.2f} 8xM3={tm['M3_total_ms']:.2f} M4={tm['M4_ms']:.2f} Pre={tm['preproc_ms']:.2f}]"
                    f"{m_str}"
                )
        else:
            raise SystemExit("Please specify either --left & --right, or --sample-dir.")
    finally:
        engine.close()

    summary = {
        "tier": "Tier C (256x320)",
        "backend": engine.backend,
        "iters": args.iters,
        "model_dir": str(args.model_dir),
        "load_timings_ms": engine.load_timings_ms,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "samples": results,
    }
    if results:
        summary["mean_bpu_e2e_ms"] = round(float(np.mean([r["timings"]["bpu_e2e_ms"] for r in results])), 3)
        summary["mean_bpu_fps"] = round(1000.0 / summary["mean_bpu_e2e_ms"], 2)
        summary["mean_total_e2e_ms"] = round(float(np.mean([r["timings"]["total_e2e_ms"] for r in results])), 3)
        summary["mean_total_fps"] = round(1000.0 / summary["mean_total_e2e_ms"], 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"tierC_e2e_results_{engine.backend}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "tierC_e2e_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[Tier C Deploy] DONE ({engine.backend})! Mean BPU E2E = {summary.get('mean_bpu_e2e_ms')} ms ({summary.get('mean_bpu_fps')} FPS), "
        f"Mean Total E2E (incl. resize+norm+post) = {summary.get('mean_total_e2e_ms')} ms ({summary.get('mean_total_fps')} FPS)"
    )
    print(f"[Tier C Deploy] Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
