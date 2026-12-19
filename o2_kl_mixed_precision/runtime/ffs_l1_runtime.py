#!/usr/bin/env python3
"""
Fast-FoundationStereo L1-Optimized Multi-Tier Runtime & 3-Thread Async Pipeline
for D-Robotics RDK S100 (Tier C 256x320 & Tier B 384x512).

Features:
  - Auto-detects fused 3-model (M12 + M3_core + M4) or split 4-model (M1 + M2 + M3_core + M4)
  - Calls libffs_l1_engine.so (6-core ARMv8 NEON sparse 10-point lookup + zero-copy BPU)
  - Supports single-pair accuracy benchmark (Middlebury-Q / ETH3D / KITTI-15) across multiple K values
  - Supports true 3-thread decoupled async pipeline benchmark (Thread1 Resize / Thread2 BPU / Thread3 Colorize+JPEG)
  - Supports optional temporal warm-start for video streams (K=2~3)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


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


def compute_stereo_metrics(
    pred_disp: np.ndarray,
    gt_disp: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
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
    valid = np.isfinite(disp) & (disp > 0)
    if vmax is None:
        vmax = float(np.percentile(disp[valid], 99.0)) if np.any(valid) else 1.0
        vmax = max(vmax, 1e-3)
    norm = np.clip(disp / vmax, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(u8, cmap)


def default_iters_for_hw(h: int, w: int) -> int:
    """Return deployment default M3 iteration count K by tier resolution."""
    if h <= 256 and w <= 320:
        return 8  # Tier C (256x320) default K=8
    if h <= 384 and w <= 512:
        return 6  # Tier B (384x512) default K=6
    return 6      # Tier A (480x736) default K=6


class FFSL1S100:
    def __init__(
        self,
        model_dir: str,
        iters: Optional[int] = None,
        num_threads: int = 6,
        prefer_fused: bool = True,
        so_path: Optional[str] = None,
    ) -> None:
        mdir = Path(model_dir)
        m12s = sorted(mdir.glob("*M12*.hbm"))
        m1s = sorted(mdir.glob("*M1_*.hbm"))
        m2s = sorted(mdir.glob("*M2_*.hbm"))
        m3s = sorted(mdir.glob("*M3*.hbm"))
        m4s = sorted(mdir.glob("*M4*.hbm"))

        if not m3s or not m4s:
            raise FileNotFoundError(f"Missing M3_core or M4 .hbm in {mdir}")

        if prefer_fused and m12s:
            self.fused_m12 = True
            p_m1 = m12s[0]
            p_m2 = None
        elif m1s and m2s:
            self.fused_m12 = False
            p_m1 = m1s[0]
            p_m2 = m2s[0]
        elif m12s:
            self.fused_m12 = True
            p_m1 = m12s[0]
            p_m2 = None
        else:
            raise FileNotFoundError(f"Missing M1/M2 or M12 .hbm in {mdir}")

        p_m3, p_m4 = m3s[0], m4s[0]
        self.model_files = [str(p) for p in ([p_m1, p_m3, p_m4] if p_m2 is None else [p_m1, p_m2, p_m3, p_m4])]

        lib_path = Path(so_path) if so_path else (Path(__file__).resolve().parent / "libffs_l1_engine.so")
        if not lib_path.exists():
            raise FileNotFoundError(f"Missing {lib_path}. Run build_l1_engine.sh first.")

        lib = ctypes.CDLL(str(lib_path))
        lib.ffs_l1_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_l1_create.restype = ctypes.c_void_p

        lib.ffs_l1_set_iters.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ffs_l1_set_iters.restype = None

        lib.ffs_l1_get_iters.argtypes = [ctypes.c_void_p]
        lib.ffs_l1_get_iters.restype = ctypes.c_int

        lib.ffs_l1_set_temporal.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        lib.ffs_l1_set_temporal.restype = None

        lib.ffs_l1_reset_temporal.argtypes = [ctypes.c_void_p]
        lib.ffs_l1_reset_temporal.restype = None

        lib.ffs_l1_infer_bgr.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_l1_infer_bgr.restype = ctypes.c_int

        lib.ffs_l1_destroy.argtypes = [ctypes.c_void_p]
        lib.ffs_l1_destroy.restype = None

        hw = (ctypes.c_int * 2)()
        lt = (ctypes.c_double * 3)()
        req_iters = -1 if iters is None else int(iters)
        handle = lib.ffs_l1_create(
            str(p_m1).encode("utf-8"),
            str(p_m2).encode("utf-8") if p_m2 else None,
            str(p_m3).encode("utf-8"),
            str(p_m4).encode("utf-8"),
            req_iters,
            int(num_threads),
            hw,
            lt,
        )
        if not handle:
            raise RuntimeError("ffs_l1_create() failed!")

        self._lib = lib
        self._handle = handle
        self.target_h = int(hw[0])
        self.target_w = int(hw[1])
        self.iters = int(lib.ffs_l1_get_iters(handle))
        self.load_timings_ms = {
            "load_models_ms": round(float(lt[0]), 2),
            "alloc_mem_ms": round(float(lt[1]), 2),
            "total_load_ms": round(float(lt[2]), 2),
        }

    def set_iters(self, iters: Optional[int]) -> None:
        req_iters = -1 if iters is None else int(iters)
        self._lib.ffs_l1_set_iters(self._handle, req_iters)
        self.iters = int(self._lib.ffs_l1_get_iters(self._handle))

    def set_temporal(self, enable: bool, diff_thresh: float = 2.5, alpha: float = 0.7) -> None:
        self._lib.ffs_l1_set_temporal(self._handle, 1 if enable else 0, float(diff_thresh), float(alpha))

    def reset_temporal(self) -> None:
        self._lib.ffs_l1_reset_temporal(self._handle)

    def close(self) -> None:
        if getattr(self, "_lib", None) and getattr(self, "_handle", None):
            self._lib.ffs_l1_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def infer_resized_bgr(self, l_bgr: np.ndarray, r_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        l_c = np.ascontiguousarray(l_bgr, dtype=np.uint8)
        r_c = np.ascontiguousarray(r_bgr, dtype=np.uint8)
        disp = np.empty((self.target_h, self.target_w), dtype=np.float32)
        tm = (ctypes.c_double * 8)()
        ret = self._lib.ffs_l1_infer_bgr(
            self._handle,
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            disp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tm,
        )
        if ret != 0:
            raise RuntimeError(f"ffs_l1_infer_bgr failed: {ret}")
        bpu_ms = float(tm[6])
        cpp_ms = float(tm[7])
        return disp, {
            "cpp_preproc_ms": float(tm[0]),
            "M1_ms": float(tm[1]),
            "M2_ms": float(tm[2]),
            "M3_lookup_ms": float(tm[3]),
            "M3_bpu_ms": float(tm[4]),
            "M3_total_ms": float(tm[3]) + float(tm[4]),
            "M4_ms": float(tm[5]),
            "bpu_e2e_ms": bpu_ms,
            "bpu_fps": 1000.0 / max(bpu_ms, 1e-6),
            "cpp_total_ms": cpp_ms,
            "cpp_fps": 1000.0 / max(cpp_ms, 1e-6),
        }

    def infer_images(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        restore_orig_size: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        orig_h, orig_w = left_bgr.shape[:2]
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        if orig_h != self.target_h or orig_w != self.target_w:
            l_rs = cv2.resize(left_bgr, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
            r_rs = cv2.resize(right_bgr, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
        else:
            l_rs, r_rs = left_bgr, right_bgr
        resize_ms = (time.perf_counter() - t0) * 1000.0

        disp_low, tm = self.infer_resized_bgr(l_rs, r_rs)

        t0 = time.perf_counter()
        if restore_orig_size and (orig_h != self.target_h or orig_w != self.target_w):
            scale_x = float(orig_w) / float(self.target_w)
            disp_out = cv2.resize(disp_low, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) * scale_x
        else:
            disp_out = disp_low
        post_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_all) * 1000.0
        tm["resize_ms"] = resize_ms
        tm["postproc_ms"] = post_ms
        tm["total_e2e_ms"] = total_ms
        tm["total_fps"] = 1000.0 / max(total_ms, 1e-6)
        return disp_out.astype(np.float32), disp_low, tm


def benchmark_3thread_async(
    engine: FFSL1S100,
    left_orig: np.ndarray,
    right_orig: np.ndarray,
    num_frames: int = 120,
    warmup: int = 15,
    do_jpeg: bool = True,
) -> Dict[str, float]:
    """
    OPT-L1-3: True 3-thread decoupled pipeline benchmark:
      Thread 1: Resize/rectify original stereo pair -> target_w x target_h BGR
      Thread 2: Dedicated BPU + 6-core NEON inference
      Thread 3: Disparity colorization + side-by-side concat + JPEG encode
    Measures steady-state wall-clock throughput FPS with zero CPU pre/post bubble on BPU!
    """
    import queue

    q_pre: queue.Queue = queue.Queue(maxsize=2)
    q_post: queue.Queue = queue.Queue(maxsize=2)
    stop_flag = threading.Event()
    total_target = warmup + num_frames

    def t1_preproc():
        for i in range(total_target):
            l_rs = cv2.resize(left_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
            r_rs = cv2.resize(right_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
            q_pre.put((i, l_rs, r_rs))
        q_pre.put(None)

    post_count = [0]

    def t3_postproc():
        while True:
            item = q_post.get()
            if item is None:
                break
            l_rs, disp = item
            vis = colorize_disparity(disp, vmax=64.0)
            canvas = np.concatenate([l_rs, vis], axis=1)
            if do_jpeg:
                cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            post_count[0] += 1

    th1 = threading.Thread(target=t1_preproc, daemon=True)
    th3 = threading.Thread(target=t3_postproc, daemon=True)
    th1.start()
    th3.start()

    t_start = 0.0
    timings = []
    while True:
        item = q_pre.get()
        if item is None:
            break
        idx, l_rs, r_rs = item
        if idx == warmup:
            t_start = time.perf_counter()
        disp, tm = engine.infer_resized_bgr(l_rs, r_rs)
        if idx >= warmup:
            timings.append(tm)
        # Non-blocking latest-frame push to postproc thread (never stall BPU!)
        if q_post.full():
            try:
                q_post.get_nowait()
            except queue.Empty:
                pass
        q_post.put((l_rs, disp))

    t_end = time.perf_counter()
    q_post.put(None)
    th1.join()
    th3.join()

    wall_ms = (t_end - t_start) * 1000.0 / max(len(timings), 1)
    avg = {k: round(float(np.mean([x[k] for x in timings])), 3) for k in timings[0].keys()}
    avg["async_3thread_ms"] = round(wall_ms, 3)
    avg["async_3thread_fps"] = round(1000.0 / max(wall_ms, 1e-6), 2)
    avg["post_frames_encoded"] = post_count[0]
    return avg


def main() -> None:
    ap = argparse.ArgumentParser(description="RDK S100 L1-Optimized Multi-Tier FFS Runtime")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--sample-dir", default="/root/ffs_tierC_deploy/samples")
    ap.add_argument(
        "--iters-list",
        default=None,
        help="Comma-separated K values to evaluate (default: auto tier default — Tier C=8, Tier B=6)",
    )
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--prefer-split", action="store_true", help="Prefer M1+M2 split instead of M12 fused")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=40)
    ap.add_argument("--bench-async", action="store_true")
    ap.add_argument("--bench-temporal", action="store_true", help="Benchmark consistency-gated temporal warm-start (K=2,3)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    k_list = [int(x) for x in args.iters_list.split(",") if x.strip()] if args.iters_list else []
    engine = FFSL1S100(
        model_dir=args.model_dir,
        iters=k_list[0] if k_list else None,
        num_threads=args.threads,
        prefer_fused=not args.prefer_split,
    )
    if not k_list:
        k_list = [engine.iters]
    print(f"[FFS-L1] Loaded {engine.target_h}x{engine.target_w} | default_K={engine.iters} | fused_m12={engine.fused_m12} | models={engine.model_files} | load={engine.load_timings_ms}", flush=True)

    sroot = Path(args.sample_dir)
    samples = []
    for sub in sorted(p for p in sroot.iterdir() if p.is_dir()):
        lp, rp = sub / "im0.png", sub / "im1.png"
        if lp.exists() and rp.exists():
            samples.append((sub.name, lp, rp, sub / "disp0GT.pfm", sub / "mask0nocc.png"))

    report: Dict = {
        "resolution": f"{engine.target_h}x{engine.target_w}",
        "fused_m12": engine.fused_m12,
        "models": engine.model_files,
        "load_timings_ms": engine.load_timings_ms,
        "threads": args.threads,
        "k_results": {},
    }

    try:
        for K in k_list:
            engine.set_iters(K)
            engine.set_temporal(False)
            print(f"\n--- Evaluating K={K} (cold-start, single-pair) ---", flush=True)
            rows = []
            for name, lp, rp, gt_p, mask_p in samples:
                l_bgr = cv2.imread(str(lp), cv2.IMREAD_COLOR)
                r_bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                for _ in range(args.warmup):
                    engine.infer_images(l_bgr, r_bgr, restore_orig_size=True)
                runs = []
                disp_orig = None
                for _ in range(args.repeat):
                    disp_orig, disp_low, tm = engine.infer_images(l_bgr, r_bgr, restore_orig_size=True)
                    runs.append(tm)
                avg_tm = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0].keys()}
                avg_tm["bpu_fps"] = round(1000.0 / avg_tm["bpu_e2e_ms"], 2)
                avg_tm["cpp_fps"] = round(1000.0 / avg_tm["cpp_total_ms"], 2)
                avg_tm["total_fps"] = round(1000.0 / avg_tm["total_e2e_ms"], 2)

                rec = {"sample": name, "timings": avg_tm}
                m_str = ""
                if gt_p.exists():
                    gt = read_pfm(str(gt_p))
                    nocc = None
                    if mask_p.exists():
                        mi = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                        if mi is not None and mi.shape == gt.shape:
                            nocc = mi == 255
                    mn = compute_stereo_metrics(disp_orig, gt, nocc)
                    rec["metrics_nocc"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in mn.items()}
                    m_str = f" | nocc EPE={mn['EPE']:.3f} BP-2={mn['BP-2']:.2f}% D1={mn['D1']:.2f}%"
                rows.append(rec)
                print(
                    f"  [{name:12s}] BPU+NEON={avg_tm['bpu_e2e_ms']:5.2f}ms ({avg_tm['bpu_fps']:5.2f} FPS) "
                    f"| SyncE2E={avg_tm['total_e2e_ms']:5.2f}ms ({avg_tm['total_fps']:5.2f} FPS) "
                    f"[M1={avg_tm['M1_ms']:.2f} M2={avg_tm['M2_ms']:.2f} Lk={avg_tm['M3_lookup_ms']:.2f} "
                    f"M3b={avg_tm['M3_bpu_ms']:.2f} M4={avg_tm['M4_ms']:.2f}]{m_str}",
                    flush=True,
                )

            k_rec: Dict = {
                "samples": rows,
                "mean_bpu_e2e_ms": round(float(np.mean([r["timings"]["bpu_e2e_ms"] for r in rows])), 3),
                "mean_bpu_fps": round(1000.0 / float(np.mean([r["timings"]["bpu_e2e_ms"] for r in rows])), 2),
                "mean_sync_e2e_ms": round(float(np.mean([r["timings"]["total_e2e_ms"] for r in rows])), 3),
                "mean_sync_fps": round(1000.0 / float(np.mean([r["timings"]["total_e2e_ms"] for r in rows])), 2),
            }
            if args.bench_async and samples:
                l0 = cv2.imread(str(samples[0][1]), cv2.IMREAD_COLOR)
                r0 = cv2.imread(str(samples[0][2]), cv2.IMREAD_COLOR)
                async_res = benchmark_3thread_async(engine, l0, r0, num_frames=100, warmup=15, do_jpeg=True)
                k_rec["async_3thread"] = async_res
                print(
                    f"  [3-Thread Async (w/ Resize+Colorize+JPEG)] "
                    f"wall={async_res['async_3thread_ms']:.2f}ms -> **{async_res['async_3thread_fps']:.2f} FPS** "
                    f"(BPU+NEON={async_res['bpu_e2e_ms']:.2f}ms)",
                    flush=True,
                )
            report["k_results"][f"K={K}"] = k_rec

        if args.bench_temporal and samples:
            report["temporal_warm_start"] = {}
            for K_ws in (1, 2, 3):
                engine.set_iters(K_ws)
                engine.set_temporal(True, diff_thresh=2.5, alpha=0.7)
                print(f"\n--- Evaluating Temporal Warm-Start K={K_ws} (steady stream) ---", flush=True)
                ws_rows = []
                for name, lp, rp, gt_p, mask_p in samples:
                    engine.reset_temporal()
                    l_bgr = cv2.imread(str(lp), cv2.IMREAD_COLOR)
                    r_bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                    # Simulate 5 consecutive frames (frame 0 cold, frames 1..4 warm-started)
                    for _ in range(max(args.warmup, 5)):
                        engine.infer_images(l_bgr, r_bgr, restore_orig_size=True)
                    runs = []
                    disp_orig = None
                    for _ in range(args.repeat):
                        disp_orig, _, tm = engine.infer_images(l_bgr, r_bgr, restore_orig_size=True)
                        runs.append(tm)
                    avg_tm = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0].keys()}
                    avg_tm["bpu_fps"] = round(1000.0 / avg_tm["bpu_e2e_ms"], 2)
                    rec = {"sample": name, "timings": avg_tm}
                    m_str = ""
                    if gt_p.exists():
                        gt = read_pfm(str(gt_p))
                        nocc = None
                        if mask_p.exists():
                            mi = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                            if mi is not None and mi.shape == gt.shape:
                                nocc = mi == 255
                        mn = compute_stereo_metrics(disp_orig, gt, nocc)
                        rec["metrics_nocc"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in mn.items()}
                        m_str = f" | nocc EPE={mn['EPE']:.3f} BP-2={mn['BP-2']:.2f}% D1={mn['D1']:.2f}%"
                    ws_rows.append(rec)
                    print(
                        f"  [WS {name:9s}] BPU+NEON={avg_tm['bpu_e2e_ms']:5.2f}ms ({avg_tm['bpu_fps']:5.2f} FPS){m_str}",
                        flush=True,
                    )
                ws_rec: Dict = {
                    "samples": ws_rows,
                    "mean_bpu_e2e_ms": round(float(np.mean([r["timings"]["bpu_e2e_ms"] for r in ws_rows])), 3),
                    "mean_bpu_fps": round(1000.0 / float(np.mean([r["timings"]["bpu_e2e_ms"] for r in ws_rows])), 2),
                }
                if args.bench_async:
                    engine.reset_temporal()
                    l0 = cv2.imread(str(samples[0][1]), cv2.IMREAD_COLOR)
                    r0 = cv2.imread(str(samples[0][2]), cv2.IMREAD_COLOR)
                    async_res = benchmark_3thread_async(engine, l0, r0, num_frames=100, warmup=15, do_jpeg=True)
                    ws_rec["async_3thread"] = async_res
                    print(
                        f"  [WS 3-Thread Async] wall={async_res['async_3thread_ms']:.2f}ms -> **{async_res['async_3thread_fps']:.2f} FPS**",
                        flush=True,
                    )
                report["temporal_warm_start"][f"K={K_ws}"] = ws_rec
            engine.set_temporal(False)
    finally:
        engine.close()

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
