#!/usr/bin/env python3
"""
Fast-FoundationStereo L1-Optimized 3-Thread Async Live Stereo Viewer for RDK S100.

Decouples the entire pipeline into 3 fully concurrent threads so Nash-e BPU is never stalled:
  - Thread 1 (Capture + Rectify + Resize):
      Supports native Rockchip RMSL321 (`--source rmsl321`, auto highest stable resolution:
      1280x1080 on USB 3.x / 640x540 on USB 2.0), UVC side-by-side (`uvc_sbs`), or `demo`.
      Preserves the original full-resolution camera left frame AND resizes L/R to model input.
  - Thread 2 (Dedicated BPU + 6-core NEON Inference):
      Executes M1+M2_notail -> K x (NEON Raw20 Lookup + M3_core) -> M4
      (default K=8 for Tier C 256x320 ~31.3 FPS; default K=6 for Tier B 384x512 ~18.8 FPS).
  - Thread 3 (External Upsample to Camera Resolution + Colorize + HUD + MJPEG Encode):
      Externally upsamples disparity from model resolution to the camera's captured resolution
      (with exact disparity x-scale factor cam_w / model_w), colorizes it at camera resolution,
      concatenates with the full-resolution camera left image, and serves HTTP MJPEG + /snapshot.jpg.
"""

from __future__ import annotations

import argparse
import ctypes
import http.server
import queue
import signal
import socketserver
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from ffs_l1_runtime import FFSL1S100, colorize_disparity


class SharedJPEG:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: Optional[bytes] = None
        self._bgr: Optional[np.ndarray] = None
        self._quality: int = 80
        self._seq = 0
        self._waiters = 0

    def update(self, bgr: np.ndarray, quality: int = 80, lazy: bool = False) -> None:
        if lazy:
            with self._cond:
                need_encode = self._waiters > 0
                if not need_encode:
                    self._bgr = bgr
                    self._quality = quality
                    self._jpeg = None
                    self._seq += 1
                    return
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._jpeg = data
            self._bgr = None
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> Optional[bytes]:
        with self._cond:
            if self._jpeg is not None:
                return self._jpeg
            bgr = self._bgr
            q = self._quality
        if bgr is None:
            return None
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return buf.tobytes() if ok else None

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> Tuple[Optional[bytes], int]:
        with self._cond:
            self._waiters += 1
            try:
                if self._seq == last_seq or self._jpeg is None:
                    self._cond.wait(timeout=timeout)
                return self._jpeg, self._seq
            finally:
                self._waiters -= 1


def start_mjpeg_server(shared: SharedJPEG, shared_depth: SharedJPEG, host: str, port: int, title: str):
    html_page = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>body{{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:14px}}"
        f"img{{max-width:98vw;max-height:86vh;border:2px solid #333;border-radius:6px}}"
        f".bar{{margin:8px 0 12px}}button{{background:#222;color:#eee;border:1px solid #555;"
        f"padding:6px 14px;margin:0 6px;border-radius:4px;cursor:pointer}}button:hover{{background:#333}}</style></head>"
        f"<body><h3>{title}</h3>"
        f"<div class='bar'>"
        f"<button onclick=\"document.getElementById('v').src='/stream.mjpg?t='+Date.now()\">Left + Upsampled Depth</button>"
        f"<button onclick=\"document.getElementById('v').src='/depth.mjpg?t='+Date.now()\">Upsampled Depth Only</button>"
        f"</div>"
        f"<img id='v' src='/stream.mjpg' /></body></html>"
    ).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _serve_snapshot(self, src: SharedJPEG):
            jpg = src.get_latest()
            if jpg is None:
                self.send_error(503, "No frame available yet")
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)

        def _serve_stream(self, src: SharedJPEG):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpg, seq = src.wait_next(seq, timeout=2.0)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_page)))
                self.end_headers()
                self.wfile.write(html_page)
                return
            if self.path.startswith("/snapshot.jpg"):
                self._serve_snapshot(shared)
                return
            if self.path.startswith("/depth_snapshot.jpg"):
                self._serve_snapshot(shared_depth)
                return
            if self.path.startswith("/stream.mjpg"):
                self._serve_stream(shared)
                return
            if self.path.startswith("/depth.mjpg"):
                self._serve_stream(shared_depth)
                return
            self.send_error(404)

    class ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(
        f"[Web] MJPEG live stream on http://{host}:{port}/ "
        f"(side-by-side: /stream.mjpg, depth-only: /depth.mjpg, snapshots: /snapshot.jpg /depth_snapshot.jpg)",
        flush=True,
    )
    return srv, th


class RMSL321Reader:
    """
    Native Rockchip RMSL321 Stereo Infrared reader via librmsl321_cap.so (RMSLSDK 1.0.9).
    high_res_mode:
      - 'auto': 1280x1080 on USB 3.x (>= 5000 Mbps), 640x540 on USB 2.0 (480 Mbps)
      - 'on'  : force 1280x1080 (USB 3.x required)
      - 'off' : force 640x540
    """

    def __init__(self, high_res_mode: str = "auto", swap_lr: bool = False, rotate_180: bool = False) -> None:
        here = Path(__file__).resolve().parent
        candidates = [
            here / "librmsl321_cap.so",
            Path("/root/ffs_tierC_deploy/librmsl321_cap.so"),
        ]
        so_path = next((p for p in candidates if p.exists()), None)
        if so_path is None:
            raise FileNotFoundError(f"Missing librmsl321_cap.so in {[str(c) for c in candidates]}")

        self._lib = ctypes.CDLL(str(so_path))
        self._has_ex = hasattr(self._lib, "rmsl_cap_open_ex")
        if self._has_ex:
            self._lib.rmsl_cap_open_ex.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
            ]
            self._lib.rmsl_cap_open_ex.restype = ctypes.c_void_p
        self._lib.rmsl_cap_open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self._lib.rmsl_cap_open.restype = ctypes.c_void_p
        self._lib.rmsl_cap_read.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        self._lib.rmsl_cap_read.restype = ctypes.c_int
        self._lib.rmsl_cap_close.argtypes = [ctypes.c_void_p]
        self._lib.rmsl_cap_close.restype = None

        self._mode_int = {"off": 0, "on": 1, "auto": 2}[high_res_mode]
        self._swap_lr = swap_lr
        self._rotate_180 = rotate_180
        self._handle = None
        self.width = 640
        self.height = 540
        self.usb_mbps = -1.0
        self._buf_l: Optional[np.ndarray] = None
        self._buf_r: Optional[np.ndarray] = None
        self._ptr_l = None
        self._ptr_r = None
        self._consec_errs = 0
        self._open_device()

    def _open_device(self) -> bool:
        if self._handle:
            self._lib.rmsl_cap_close(self._handle)
            self._handle = None
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        mbps = ctypes.c_double(-1.0)
        if self._has_ex:
            handle = self._lib.rmsl_cap_open_ex(self._mode_int, ctypes.byref(w), ctypes.byref(h), ctypes.byref(mbps))
        else:
            handle = self._lib.rmsl_cap_open(1 if self._mode_int == 1 else 0, ctypes.byref(w), ctypes.byref(h))
        if not handle:
            return False
        self._handle = handle
        self.width = int(w.value)
        self.height = int(h.value)
        self.usb_mbps = float(mbps.value)
        self._buf_l = np.empty((self.height, self.width), dtype=np.uint8)
        self._buf_r = np.empty((self.height, self.width), dtype=np.uint8)
        self._ptr_l = self._buf_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._ptr_r = self._buf_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._consec_errs = 0
        print(
            f"[RMSL321] Ready: {self.width}x{self.height} stereo IR (USB={self.usb_mbps:.0f} Mbps)",
            flush=True,
        )
        return True

    def read(self, timeout_ms: int = 1500) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._handle:
            time.sleep(1.0)
            self._open_device()
            return None
        ret = self._lib.rmsl_cap_read(self._handle, self._ptr_l, self._ptr_r, timeout_ms)
        if ret != 0:
            self._consec_errs += 1
            time.sleep(0.05)
            if self._consec_errs >= 3:
                print(f"[RMSL321] Stream stalled/disconnected (ret={ret}), reconnecting...", flush=True)
                self._lib.rmsl_cap_close(self._handle)
                self._handle = None
                self._consec_errs = 0
            return None
        self._consec_errs = 0
        l_bgr = cv2.cvtColor(self._buf_l, cv2.COLOR_GRAY2BGR)
        r_bgr = cv2.cvtColor(self._buf_r, cv2.COLOR_GRAY2BGR)
        if self._rotate_180:
            l_bgr = cv2.rotate(l_bgr, cv2.ROTATE_180)
            r_bgr = cv2.rotate(r_bgr, cv2.ROTATE_180)
        if self._swap_lr:
            l_bgr, r_bgr = r_bgr, l_bgr
        return l_bgr, r_bgr

    def close(self) -> None:
        if self._handle:
            self._lib.rmsl_cap_close(self._handle)
            self._handle = None


class RealSenseY8IReader:
    """
    Zero-copy V4L2 MMAP + ARMv8 NEON deinterleave stereo IR reader for
    Intel RealSense D555 / D4xx (Y8I interleaved 8-bit Left+Right IR).
    When req_w=0 or req_h=0, automatically selects the maximum resolution
    supported at req_fps (e.g. 1280x720 @ 30fps on D555).
    """

    def __init__(
        self,
        dev_path: str = "auto",
        req_w: int = 0,
        req_h: int = 0,
        req_fps: int = 30,
        swap_lr: bool = False,
        rotate_180: bool = False,
    ) -> None:
        here = Path(__file__).resolve().parent
        so_path = here / "libv4l2_y8i_cap.so"
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path} (run build_v4l2_y8i_cap.sh)")
        self._lib = ctypes.CDLL(str(so_path))
        self._lib.y8i_cap_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.y8i_cap_open.restype = ctypes.c_void_p
        self._lib.y8i_cap_read.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        self._lib.y8i_cap_read.restype = ctypes.c_int
        self._lib.y8i_cap_close.argtypes = [ctypes.c_void_p]
        self._lib.y8i_cap_close.restype = None

        self._dev_req = dev_path
        self._req_w = req_w
        self._req_h = req_h
        self._req_fps = req_fps
        self._swap_lr = swap_lr
        self._rotate_180 = rotate_180
        self._handle = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.dev_used = ""
        self._buf_l: Optional[np.ndarray] = None
        self._buf_r: Optional[np.ndarray] = None
        self._ptr_l = None
        self._ptr_r = None
        self._consec_errs = 0
        self._open_device()

    def _open_device(self) -> bool:
        if self._handle:
            self._lib.y8i_cap_close(self._handle)
            self._handle = None
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        fps = ctypes.c_double(0.0)
        dev_buf = ctypes.create_string_buffer(64)
        handle = self._lib.y8i_cap_open(
            self._dev_req.encode("utf-8"),
            self._req_w,
            self._req_h,
            self._req_fps,
            ctypes.byref(w),
            ctypes.byref(h),
            ctypes.byref(fps),
            dev_buf,
            64,
        )
        if not handle:
            return False
        self._handle = handle
        self.width = int(w.value)
        self.height = int(h.value)
        self.fps = float(fps.value)
        self.dev_used = dev_buf.value.decode("utf-8", errors="ignore")
        self._buf_l = np.empty((self.height, self.width), dtype=np.uint8)
        self._buf_r = np.empty((self.height, self.width), dtype=np.uint8)
        self._ptr_l = self._buf_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._ptr_r = self._buf_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._consec_errs = 0
        print(
            f"[RealSense-Y8I] Ready on {self.dev_used}: {self.width}x{self.height} @ {self.fps:.2f} FPS (stereo IR Y8I)",
            flush=True,
        )
        return True

    def read(self, timeout_ms: int = 1500) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._handle:
            time.sleep(1.0)
            self._open_device()
            return None
        ret = self._lib.y8i_cap_read(self._handle, self._ptr_l, self._ptr_r, timeout_ms)
        if ret != 0:
            self._consec_errs += 1
            time.sleep(0.02)
            if self._consec_errs >= 5:
                print(f"[RealSense-Y8I] Stream error/stalled (ret={ret}), reconnecting...", flush=True)
                self._lib.y8i_cap_close(self._handle)
                self._handle = None
                self._consec_errs = 0
            return None
        self._consec_errs = 0
        l_bgr = cv2.cvtColor(self._buf_l, cv2.COLOR_GRAY2BGR)
        r_bgr = cv2.cvtColor(self._buf_r, cv2.COLOR_GRAY2BGR)
        if self._rotate_180:
            l_bgr = cv2.rotate(l_bgr, cv2.ROTATE_180)
            r_bgr = cv2.rotate(r_bgr, cv2.ROTATE_180)
        if self._swap_lr:
            l_bgr, r_bgr = r_bgr, l_bgr
        return l_bgr, r_bgr

    def close(self) -> None:
        if self._handle:
            self._lib.y8i_cap_close(self._handle)
            self._handle = None


def main() -> None:
    ap = argparse.ArgumentParser(description="RDK S100 L1 3-Thread Async Live Stereo Viewer")
    ap.add_argument("--model-dir", default="/root/ffs_l1_deploy/models/tierC")
    ap.add_argument("--source", choices=["realsense_y8i", "rmsl321", "uvc_sbs", "demo"], default="rmsl321")
    ap.add_argument("--y8i-dev", default="auto", help="V4L2 device path for realsense_y8i (default: auto)")
    ap.add_argument(
        "--high-res",
        choices=["auto", "on", "off"],
        default="auto",
        help="RMSL321 IR resolution: auto (1280x1080 on USB3, 640x540 on USB2), on (1280x1080), off (640x540)",
    )
    ap.add_argument("--swap-lr", action="store_true", help="Swap left and right images")
    ap.add_argument("--rotate-180", action="store_true", help="Rotate camera frames 180 deg")
    ap.add_argument("--calib", type=str, default=None, help="Optional stereo_calib.npz for cv2.remap rectification")
    ap.add_argument("--sample-dir", default="/root/ffs_tierC_deploy/samples")
    ap.add_argument(
        "--iters",
        type=int,
        default=None,
        help="M3 refinement iterations (default: auto by tier — Tier C=8, Tier B=6)",
    )
    ap.add_argument("--temporal", action="store_true", help="Enable consistency-gated temporal warm-start")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument(
        "--upsample-to-cam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Externally upsample disparity to camera captured resolution & stream full-res Left|Disparity (default: True)",
    )
    ap.add_argument("--vmax", type=float, default=64.0, help="Fixed disparity colormap max (in model px; scaled automatically when upsampled; 0=auto)")
    ap.add_argument("--jpeg-quality", type=int, default=82)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    engine = FFSL1S100(model_dir=args.model_dir, iters=args.iters, num_threads=args.threads)
    if args.temporal:
        engine.set_temporal(True, diff_thresh=2.5, alpha=0.7)
    print(
        f"[Live-L1] Engine ready: {engine.target_h}x{engine.target_w} K={engine.iters} "
        f"temporal={args.temporal} upsample_to_cam={args.upsample_to_cam} load={engine.load_timings_ms}",
        flush=True,
    )

    rect_maps = None
    if args.calib:
        z = np.load(args.calib)
        rect_maps = (z["map1_l"], z["map2_l"], z["map1_r"], z["map2_r"])
        print(f"[Rectify] Loaded stereo rectification maps from {args.calib}", flush=True)

    shared_jpg = SharedJPEG()
    shared_depth_jpg = SharedJPEG()
    http_srv = None
    if args.port > 0:
        title = (
            f"FFS L1 ({engine.target_h}x{engine.target_w}, K={engine.iters}, "
            f"src={args.source}, upsample={'CAM' if args.upsample_to_cam else 'MODEL'}) - RDK S100"
        )
        http_srv, _ = start_mjpeg_server(shared_jpg, shared_depth_jpg, "0.0.0.0", args.port, title)

    q_pre: queue.Queue = queue.Queue(maxsize=1)
    q_post: queue.Queue = queue.Queue(maxsize=1)
    stop_ev = threading.Event()

    def put_latest(q: queue.Queue, item) -> None:
        if q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                pass
        q.put(item)

    def apply_rectify(l_img: np.ndarray, r_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if rect_maps is None:
            return l_img, r_img
        m1l, m2l, m1r, m2r = rect_maps
        return cv2.remap(l_img, m1l, m2l, cv2.INTER_LINEAR), cv2.remap(r_img, m1r, m2r, cv2.INTER_LINEAR)

    # Thread 1: Capture + Rectify + Resize (keeps full-res l_orig for external upsampled display)
    def capture_worker():
        if args.source == "realsense_y8i":
            reader = RealSenseY8IReader(
                dev_path=args.y8i_dev,
                req_w=args.width,
                req_h=args.height,
                req_fps=args.fps,
                swap_lr=args.swap_lr,
                rotate_180=args.rotate_180,
            )
            try:
                while not stop_ev.is_set():
                    pair = reader.read(timeout_ms=1500)
                    if pair is None:
                        continue
                    l_orig, r_orig = apply_rectify(*pair)
                    l_rs = cv2.resize(l_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    r_rs = cv2.resize(r_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    put_latest(q_pre, (l_orig, l_rs, r_rs))
            finally:
                reader.close()
        elif args.source == "rmsl321":
            reader = RMSL321Reader(high_res_mode=args.high_res, swap_lr=args.swap_lr, rotate_180=args.rotate_180)
            try:
                while not stop_ev.is_set():
                    pair = reader.read(timeout_ms=1500)
                    if pair is None:
                        continue
                    l_orig, r_orig = apply_rectify(*pair)
                    l_rs = cv2.resize(l_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    r_rs = cv2.resize(r_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    put_latest(q_pre, (l_orig, l_rs, r_rs))
            finally:
                reader.close()
        elif args.source == "demo":
            pairs = []
            for sub in sorted(Path(args.sample_dir).iterdir()):
                lp, rp = sub / "im0.png", sub / "im1.png"
                if lp.exists() and rp.exists():
                    l_img = cv2.imread(str(lp), cv2.IMREAD_COLOR)
                    r_img = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                    if l_img is not None and r_img is not None:
                        pairs.append((l_img, r_img))
            idx = 0
            t_sw = time.monotonic()
            while not stop_ev.is_set():
                if time.monotonic() - t_sw > 3.0:
                    idx = (idx + 1) % len(pairs)
                    t_sw = time.monotonic()
                l_orig, r_orig = apply_rectify(*pairs[idx])
                l_rs = cv2.resize(l_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                r_rs = cv2.resize(r_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                put_latest(q_pre, (l_orig, l_rs, r_rs))
        else:
            cap = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            try:
                while not stop_ev.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.002)
                        continue
                    if args.rotate_180:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                    mid = frame.shape[1] // 2
                    l_orig, r_orig = frame[:, :mid], frame[:, mid:]
                    if args.swap_lr:
                        l_orig, r_orig = r_orig, l_orig
                    l_orig, r_orig = apply_rectify(l_orig, r_orig)
                    l_rs = cv2.resize(l_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    r_rs = cv2.resize(r_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                    put_latest(q_pre, (l_orig, l_rs, r_rs))
            finally:
                cap.release()

    # Thread 3: External Upsampling to Camera Resolution + Colorize + HUD + JPEG encode
    def post_worker():
        while not stop_ev.is_set():
            try:
                item = q_post.get(timeout=0.5)
            except queue.Empty:
                continue
            frame_cnt, l_orig, l_rs, disp_low, tm, fps_ema = item
            cam_h, cam_w = l_orig.shape[:2]

            t_up = time.perf_counter()
            if args.upsample_to_cam and (cam_h != engine.target_h or cam_w != engine.target_w):
                scale_x = float(cam_w) / float(engine.target_w)
                disp_out = cv2.resize(disp_low, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR) * scale_x
                vmax_use = (args.vmax * scale_x) if args.vmax > 0 else None
                left_vis = l_orig
            else:
                disp_out = disp_low
                vmax_use = args.vmax if args.vmax > 0 else None
                left_vis = l_rs
            disp_vis = colorize_disparity(disp_out, vmax=vmax_use)
            up_ms = (time.perf_counter() - t_up) * 1000.0

            canvas = np.concatenate([left_vis, disp_vis], axis=1)
            out_h, out_w = left_vis.shape[:2]
            bar_h = 30 if out_w >= 640 else 24
            font_s = 0.58 if out_w >= 640 else 0.45
            hud = (
                f"#{frame_cnt} | Cam:{cam_w}x{cam_h} -> Mod:{engine.target_w}x{engine.target_h} K={engine.iters} "
                f"-> Out:{out_w}x{out_h}x2 | BPU:{tm['bpu_e2e_ms']:.1f}ms ({tm['bpu_fps']:.1f}FPS) "
                f"| Pipe:{fps_ema:.1f}FPS | Up:{up_ms:.1f}ms"
            )
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_h), (0, 0, 0), -1)
            cv2.putText(canvas, hud, (8, bar_h - 9), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 180), 1, cv2.LINE_AA)
            if args.port > 0:
                shared_jpg.update(canvas, quality=args.jpeg_quality, lazy=True)
                depth_hud = disp_vis.copy()
                cv2.rectangle(depth_hud, (0, 0), (depth_hud.shape[1], bar_h), (0, 0, 0), -1)
                cv2.putText(
                    depth_hud,
                    f"#{frame_cnt} | Upsampled Depth: {out_w}x{out_h} (from {engine.target_w}x{engine.target_h} K={engine.iters}) | {fps_ema:.1f}FPS",
                    (8, bar_h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_s,
                    (0, 255, 180),
                    1,
                    cv2.LINE_AA,
                )
                shared_depth_jpg.update(depth_hud, quality=args.jpeg_quality, lazy=True)

    th1 = threading.Thread(target=capture_worker, daemon=True)
    th3 = threading.Thread(target=post_worker, daemon=True)
    th1.start()
    th3.start()

    # Thread 2 (Main): Dedicated BPU + NEON Inference
    frame_cnt = 0
    fps_ema = 0.0
    t_prev = time.perf_counter()
    try:
        while True:
            try:
                l_orig, l_rs, r_rs = q_pre.get(timeout=2.0)
            except queue.Empty:
                continue
            disp_low, tm = engine.infer_resized_bgr(l_rs, r_rs)
            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            fps_ema = inst_fps if frame_cnt == 0 else (0.85 * fps_ema + 0.15 * inst_fps)
            frame_cnt += 1
            put_latest(q_post, (frame_cnt, l_orig, l_rs, disp_low, tm, fps_ema))
            if frame_cnt == 1 or frame_cnt % 30 == 0:
                cam_h, cam_w = l_orig.shape[:2]
                print(
                    f"[Live-L1] #{frame_cnt} | Cam={cam_w}x{cam_h} | Pipe={fps_ema:.1f} FPS | "
                    f"BPU+NEON={tm['bpu_e2e_ms']:.2f}ms ({tm['bpu_fps']:.1f} FPS) "
                    f"(M1={tm['M1_ms']:.1f} M2={tm['M2_ms']:.1f} Lk={tm['M3_lookup_ms']:.1f} "
                    f"M3b={tm['M3_bpu_ms']:.1f} M4={tm['M4_ms']:.1f})",
                    flush=True,
                )
            if args.max_frames > 0 and frame_cnt >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        if http_srv is not None:
            try:
                http_srv.shutdown()
                http_srv.server_close()
            except Exception:
                pass
        th1.join(timeout=2.0)
        th3.join(timeout=2.0)
        engine.close()


if __name__ == "__main__":
    main()
