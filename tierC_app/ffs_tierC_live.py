#!/usr/bin/env python3
"""
Fast-FoundationStereo Tier C (256x320) Live Stereo Capture & Real-Time Preview
for D-Robotics RDK S100 (C++ Zero-Copy ~16-17 FPS Engine).

Supported input sources (--source):
  - ros2     : Subscribe to stereo ROS 2 Image topics (ideal for Inuitive/Xming RMSL321
               via inuros2 on ROS 2 Humble, e.g. left/right infra or color rectified topics).
  - uvc_sbs  : Single USB UVC side-by-side stereo camera (/dev/video0, MJPG).
  - uvc_dual : Dual USB UVC cameras (/dev/video0 + /dev/video2).
  - demo     : Loop bundled Middlebury-Q stereo pairs to test live web preview pipeline.

Preview modes:
  - Built-in HTTP MJPEG server on port 8080 (view remotely via:
      ssh -N -L 8080:127.0.0.1:8080 rdk-s100  ->  http://127.0.0.1:8080)
  - Optional local HDMI window via --show
"""

from __future__ import annotations

import argparse
import ctypes
import http.server
import socketserver
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from ffs_tierC_runtime import FFSTierCS100, colorize_disparity


# ---------------------------------------------------------------------------
# Shared latest-frame container & MJPEG HTTP server (zero external deps)
# ---------------------------------------------------------------------------
class SharedJPEG:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: Optional[bytes] = None
        self._seq = 0

    def update(self, bgr: np.ndarray, quality: int = 80) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._jpeg = data
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> Tuple[Optional[bytes], int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq


def start_mjpeg_server(shared: SharedJPEG, host: str, port: int) -> threading.Thread:
    html_page = (
        b"<!DOCTYPE html><html><head><meta charset='utf-8'>"
        b"<title>FFS Tier C Live (RDK S100)</title>"
        b"<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:16px}"
        b"img{max-width:98vw;border:2px solid #333;border-radius:6px}</style></head>"
        b"<body><h3>Fast-FoundationStereo Tier C (256x320) &mdash; RDK S100 Live BPU</h3>"
        b"<img src='/stream.mjpg' /></body></html>"
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_page)))
                self.end_headers()
                self.wfile.write(html_page)
                return
            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        jpg, seq = shared.wait_next(seq, timeout=2.0)
                        if jpg is None:
                            continue
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_error(404)

    class ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"[Web] MJPEG live stream listening on http://{host}:{port}/  (SSH forward: ssh -N -L {port}:127.0.0.1:{port} rdk-s100)")
    return th


# ---------------------------------------------------------------------------
# Optional Stereo Rectification Loader (stereo_calib.npz)
# ---------------------------------------------------------------------------
class StereoRectifier:
    def __init__(self, calib_npz: Optional[str]) -> None:
        self.enabled = False
        if not calib_npz:
            return
        z = np.load(calib_npz)
        self.map1_l = z["map1_l"]
        self.map2_l = z["map2_l"]
        self.map1_r = z["map1_r"]
        self.map2_r = z["map2_r"]
        self.enabled = True
        print(f"[Rectify] Loaded stereo rectification maps from {calib_npz}")

    def apply(self, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.enabled:
            return left, right
        l_rect = cv2.remap(left, self.map1_l, self.map2_l, cv2.INTER_LINEAR)
        r_rect = cv2.remap(right, self.map1_r, self.map2_r, cv2.INTER_LINEAR)
        return l_rect, r_rect


# ---------------------------------------------------------------------------
# Stereo Capture Backends (decoupled grabber threads -> always latest frame)
# ---------------------------------------------------------------------------
class StereoSourceBase:
    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class DemoStereoSource(StereoSourceBase):
    def __init__(self, sample_dir: str) -> None:
        self.pairs = []
        for sub in sorted(Path(sample_dir).iterdir()):
            lp, rp = sub / "im0.png", sub / "im1.png"
            if lp.exists() and rp.exists():
                l_img = cv2.imread(str(lp), cv2.IMREAD_COLOR)
                r_img = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                if l_img is not None and r_img is not None:
                    self.pairs.append((sub.name, l_img, r_img))
        if not self.pairs:
            raise RuntimeError(f"No stereo samples found in {sample_dir}")
        self._idx = 0
        self._t_switch = time.monotonic()

    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if time.monotonic() - self._t_switch > 3.0:
            self._idx = (self._idx + 1) % len(self.pairs)
            self._t_switch = time.monotonic()
        _, l_img, r_img = self.pairs[self._idx]
        return l_img, r_img


class UVCSideBySideSource(StereoSourceBase):
    def __init__(self, device: int, width: int, height: int, fps: int, swap_lr: bool, rotate_180: bool) -> None:
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open V4L2 device /dev/video{device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.swap_lr = swap_lr
        self.rotate_180 = rotate_180

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        print(
            f"[UVC-SBS] Opened /dev/video{device} @ "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"fps={self.cap.get(cv2.CAP_PROP_FPS):.1f}"
        )

    def _loop(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if self.rotate_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            mid = frame.shape[1] // 2
            l_img, r_img = frame[:, :mid], frame[:, mid:]
            if self.swap_lr:
                l_img, r_img = r_img, l_img
            with self._cond:
                self._pair = (l_img, r_img)
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        with self._cond:
            if self._pair is None:
                self._cond.wait(timeout=timeout)
            pair = self._pair
            self._pair = None
            return pair

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=1.0)
        self.cap.release()


class UVCDualSource(StereoSourceBase):
    def __init__(self, left_dev: int, right_dev: int, width: int, height: int, fps: int, rotate_180: bool) -> None:
        self.cap_l = cv2.VideoCapture(left_dev, cv2.CAP_V4L2)
        self.cap_r = cv2.VideoCapture(right_dev, cv2.CAP_V4L2)
        if not (self.cap_l.isOpened() and self.cap_r.isOpened()):
            raise RuntimeError(f"Cannot open /dev/video{left_dev} and /dev/video{right_dev}")
        for cap in (self.cap_l, self.cap_r):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.rotate_180 = rotate_180
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self) -> None:
        while not self._stop:
            ok1 = self.cap_l.grab()
            ok2 = self.cap_r.grab()
            if not (ok1 and ok2):
                time.sleep(0.005)
                continue
            ok1, l_img = self.cap_l.retrieve()
            ok2, r_img = self.cap_r.retrieve()
            if not (ok1 and ok2):
                continue
            if self.rotate_180:
                l_img = cv2.rotate(l_img, cv2.ROTATE_180)
                r_img = cv2.rotate(r_img, cv2.ROTATE_180)
            with self._cond:
                self._pair = (l_img, r_img)
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        with self._cond:
            if self._pair is None:
                self._cond.wait(timeout=timeout)
            pair = self._pair
            self._pair = None
            return pair

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=1.0)
        self.cap_l.release()
        self.cap_r.release()


class RMSL321StereoSource(StereoSourceBase):
    """
    Native Rockchip RMSL321 Stereo Infrared source via librmsl321_cap.so (RMSLSDK 1.0.9).
    Produces synchronized 640x540 (or 1280x1080) landscape BGR stereo pairs (GRAY2BGR),
    with automatic USB disconnect/re-enumeration recovery.
    """

    def __init__(self, high_res: bool = False, swap_lr: bool = False, rotate_180: bool = False) -> None:
        so_path = Path(__file__).resolve().parent / "librmsl321_cap.so"
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path}. Run build_rmsl321_cap.sh first.")
        self._lib = ctypes.CDLL(str(so_path))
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

        self._high_res = high_res
        self._swap_lr = swap_lr
        self._rotate_180 = rotate_180
        self._handle = None
        self._w = 1280 if high_res else 640
        self._h = 1080 if high_res else 540
        if not self._open_device():
            raise RuntimeError(
                "Failed to open RMSL321 via RMSLSDK! Check USB connection and usb_profile."
            )

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        print(f"[RMSL321] Live stereo IR stream started: {self._w}x{self._h} (high_res={high_res}, auto-reconnect=ON)")

    def _open_device(self) -> bool:
        if self._handle:
            self._lib.rmsl_cap_close(self._handle)
            self._handle = None
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        handle = self._lib.rmsl_cap_open(1 if self._high_res else 0, ctypes.byref(w), ctypes.byref(h))
        if not handle:
            return False
        self._handle = handle
        self._w = int(w.value)
        self._h = int(h.value)
        return True

    def _loop(self) -> None:
        buf_l = np.empty((self._h, self._w), dtype=np.uint8)
        buf_r = np.empty((self._h, self._w), dtype=np.uint8)
        ptr_l = buf_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        ptr_r = buf_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        consecutive_errs = 0
        while not self._stop:
            if not self._handle:
                time.sleep(1.0)
                if self._open_device():
                    print("[RMSL321] Reconnected successfully!")
                    buf_l = np.empty((self._h, self._w), dtype=np.uint8)
                    buf_r = np.empty((self._h, self._w), dtype=np.uint8)
                    ptr_l = buf_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    ptr_r = buf_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    consecutive_errs = 0
                continue

            ret = self._lib.rmsl_cap_read(self._handle, ptr_l, ptr_r, 1500)
            if ret != 0:
                consecutive_errs += 1
                time.sleep(0.05)
                if consecutive_errs >= 3:
                    print(f"[RMSL321] Stream stalled/disconnected (ret={ret}), reconnecting...")
                    self._lib.rmsl_cap_close(self._handle)
                    self._handle = None
                    consecutive_errs = 0
                continue

            consecutive_errs = 0
            l_bgr = cv2.cvtColor(buf_l, cv2.COLOR_GRAY2BGR)
            r_bgr = cv2.cvtColor(buf_r, cv2.COLOR_GRAY2BGR)
            if self._rotate_180:
                l_bgr = cv2.rotate(l_bgr, cv2.ROTATE_180)
                r_bgr = cv2.rotate(r_bgr, cv2.ROTATE_180)
            if self._swap_lr:
                l_bgr, r_bgr = r_bgr, l_bgr
            with self._cond:
                self._pair = (l_bgr, r_bgr)
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        with self._cond:
            if self._pair is None:
                self._cond.wait(timeout=timeout)
            pair = self._pair
            self._pair = None
            return pair

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=2.0)
        if self._handle:
            self._lib.rmsl_cap_close(self._handle)
            self._handle = None


class ROS2StereoSource(StereoSourceBase):
    """
    ROS 2 Humble stereo subscriber (works directly with Inuitive/Xming RMSL321 `inuros2` node!).
    Converts mono8 / rgb8 / bgr8 / yuv422 sensor_msgs/Image directly to BGR uint8 without cv_bridge.
    """

    def __init__(self, left_topic: str, right_topic: str, swap_lr: bool = False) -> None:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("ffs_tierC_stereo_sub")
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._left: Optional[np.ndarray] = None
        self._right: Optional[np.ndarray] = None
        self._pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._swap_lr = swap_lr
        self._stop = False

        self._node.create_subscription(Image, left_topic, self._cb_left, qos_profile_sensor_data)
        self._node.create_subscription(Image, right_topic, self._cb_right, qos_profile_sensor_data)
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()
        print(f"[ROS2] Subscribed to left={left_topic}, right={right_topic}")

    @staticmethod
    def _msg_to_bgr(msg) -> np.ndarray:
        h, w = msg.height, msg.width
        enc = msg.encoding.lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if enc in ("mono8", "8uc1"):
            gray = buf.reshape((h, msg.step))[:, :w]
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if enc in ("bgr8", "8uc3"):
            return buf.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3)).copy()
        if enc in ("rgb8",):
            rgb = buf.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if enc in ("bgra8",):
            bgra = buf.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        if enc in ("rgba8",):
            rgba = buf.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        if enc in ("yuyv", "yuv422_yuy2"):
            yuv = buf.reshape((h, msg.step))[:, : w * 2].reshape((h, w, 2))
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_YUY2)
        if enc in ("uyvy", "yuv422"):
            yuv = buf.reshape((h, msg.step))[:, : w * 2].reshape((h, w, 2))
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_UYVY)
        raise ValueError(f"Unsupported ROS2 Image encoding: {msg.encoding}")

    def _cb_left(self, msg) -> None:
        img = self._msg_to_bgr(msg)
        with self._cond:
            self._left = img
            if self._right is not None:
                self._pair = (self._right, self._left) if self._swap_lr else (self._left, self._right)
                self._cond.notify_all()

    def _cb_right(self, msg) -> None:
        img = self._msg_to_bgr(msg)
        with self._cond:
            self._right = img
            if self._left is not None:
                self._pair = (self._right, self._left) if self._swap_lr else (self._left, self._right)
                self._cond.notify_all()

    def _spin(self) -> None:
        while not self._stop and self._rclpy.ok():
            self._rclpy.spin_once(self._node, timeout_sec=0.05)

    def read(self, timeout: float = 2.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        with self._cond:
            if self._pair is None:
                self._cond.wait(timeout=timeout)
            pair = self._pair
            self._pair = None
            return pair

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=1.0)
        self._node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()


# ---------------------------------------------------------------------------
# Main Live Loop
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="RDK S100 Tier C Live Stereo Disparity & Web Viewer")
    ap.add_argument("--source", choices=["rmsl321", "ros2", "uvc_sbs", "uvc_dual", "demo"], default="rmsl321",
                    help="Stereo input source ('rmsl321' for Rockchip RMSL321, 'ros2', 'uvc_sbs', 'uvc_dual', 'demo')")
    ap.add_argument("--high-res", action="store_true", help="Use 1280x1080 IR mode on RMSL321 (default: 640x540)")
    ap.add_argument("--model-dir", default="/root/ffs_tierC_deploy/models")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--calib", type=str, default=None, help="Optional stereo_calib.npz for cv2.remap rectification")
    # UVC args
    ap.add_argument("--dev", type=int, default=0, help="Primary V4L2 device index (/dev/video<N>)")
    ap.add_argument("--dev-right", type=int, default=2, help="Right V4L2 device index for uvc_dual")
    ap.add_argument("--width", type=int, default=1280, help="Capture width (1280 for 640x480 SBS)")
    ap.add_argument("--height", type=int, default=480, help="Capture height")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--swap-lr", action="store_true", help="Swap left and right images")
    ap.add_argument("--rotate-180", action="store_true", help="Rotate frames 180 deg (upside-down mount)")
    # ROS 2 args (Inuitive / Xming RMSL321 inuros2 default stereo topics)
    ap.add_argument("--left-topic", default="/sensor_name/camera/left/image_raw",
                    help="Left ROS 2 Image topic (check exact names with `ros2 topic list`)")
    ap.add_argument("--right-topic", default="/sensor_name/camera/right/image_raw",
                    help="Right ROS 2 Image topic")
    # Preview & display args
    ap.add_argument("--sample-dir", default="/root/ffs_tierC_deploy/samples")
    ap.add_argument("--port", type=int, default=8080, help="HTTP MJPEG preview port (0 to disable)")
    ap.add_argument("--show", action="store_true", help="Also show local OpenCV HDMI window")
    ap.add_argument("--vmax", type=float, default=64.0, help="Fixed disparity colormap max (px at 256x320; 0=auto)")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=run forever)")
    args = ap.parse_args()

    engine = FFSTierCS100(model_dir=args.model_dir, iters=args.iters, backend="auto")
    print(f"[Live] Engine ready: backend={engine.backend}, load={engine.load_timings_ms}")
    rectifier = StereoRectifier(args.calib)

    if args.source == "rmsl321":
        src: StereoSourceBase = RMSL321StereoSource(high_res=args.high_res, swap_lr=args.swap_lr, rotate_180=args.rotate_180)
    elif args.source == "demo":
        src = DemoStereoSource(args.sample_dir)
    elif args.source == "uvc_sbs":
        src = UVCSideBySideSource(args.dev, args.width, args.height, args.fps, args.swap_lr, args.rotate_180)
    elif args.source == "uvc_dual":
        src = UVCDualSource(args.dev, args.dev_right, args.width, args.height, args.fps, args.rotate_180)
    elif args.source == "ros2":
        src = ROS2StereoSource(args.left_topic, args.right_topic, swap_lr=args.swap_lr)
    else:
        raise SystemExit(f"Unknown source: {args.source}")

    shared_jpg = SharedJPEG()
    if args.port > 0:
        start_mjpeg_server(shared_jpg, "0.0.0.0", args.port)

    vmax = args.vmax if args.vmax > 0 else None
    frame_cnt = 0
    fps_ema = 0.0
    t_prev = time.perf_counter()

    print("[Live] Streaming started. Press Ctrl+C to stop.")
    try:
        while True:
            pair = src.read(timeout=2.0)
            if pair is None:
                print("[Live] Waiting for stereo frames...")
                continue
            left_bgr, right_bgr = rectifier.apply(*pair)
            _, disp_low, tm = engine.infer_images(left_bgr, right_bgr, restore_orig_size=False)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            fps_ema = inst_fps if frame_cnt == 0 else (0.85 * fps_ema + 0.15 * inst_fps)
            frame_cnt += 1

            left_vis = cv2.resize(left_bgr, (engine.TARGET_W, engine.TARGET_H), interpolation=cv2.INTER_LINEAR)
            disp_vis = colorize_disparity(disp_low, vmax=vmax)
            canvas = np.concatenate([left_vis, disp_vis], axis=1)

            hud = (
                f"#{frame_cnt} | BPU:{tm['bpu_e2e_ms']:.1f}ms ({tm['bpu_fps']:.1f}FPS) "
                f"| Cam:{fps_ema:.1f}FPS | Disp:[{disp_low.min():.1f},{disp_low.max():.1f}]"
            )
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (0, 0, 0), -1)
            cv2.putText(canvas, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1, cv2.LINE_AA)

            if args.port > 0:
                shared_jpg.update(canvas, quality=args.jpeg_quality)
            if args.show:
                cv2.imshow("FFS Tier C Live (Left | Disparity)", canvas)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if frame_cnt % 30 == 0:
                print(f"[Live] frame={frame_cnt} | {hud}")
            if args.max_frames > 0 and frame_cnt >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[Live] Stopped by user.")
    finally:
        src.close()
        engine.close()
        if args.show:
            cv2.destroyAllWindows()
        print("[Live] Cleanly released camera and BPU resources.")


if __name__ == "__main__":
    main()
