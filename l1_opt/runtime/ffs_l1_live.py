#!/usr/bin/env python3
"""
Fast-FoundationStereo L1-Optimized 3-Thread Async Live Stereo Viewer for RDK S100.

Decouples the entire pipeline into 3 fully concurrent threads so Nash-e BPU is 100% utilized:
  - Thread 1 (Capture + Rectify + Resize): pulls latest camera/demo stereo pair & resizes into target BGR
  - Thread 2 (Dedicated BPU + 6-core NEON Inference): executes M12/M1+M2 -> M3_core -> M4 nonstop
  - Thread 3 (Colorize + HUD + MJPEG Encode): renders visualization and serves HTTP MJPEG stream
"""

from __future__ import annotations

import argparse
import http.server
import queue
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


def start_mjpeg_server(shared: SharedJPEG, host: str, port: int, title: str) -> threading.Thread:
    html_page = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>body{{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:16px}}"
        f"img{{max-width:98vw;border:2px solid #333;border-radius:6px}}</style></head>"
        f"<body><h3>{title}</h3><img src='/stream.mjpg' /></body></html>"
    ).encode("utf-8")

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
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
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
    print(f"[Web] MJPEG live stream on http://{host}:{port}/", flush=True)
    return th


def main() -> None:
    ap = argparse.ArgumentParser(description="RDK S100 L1 3-Thread Async Live Stereo Viewer")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--source", choices=["demo", "uvc_sbs"], default="demo")
    ap.add_argument("--sample-dir", default="/root/ffs_tierC_deploy/samples")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--temporal", action="store_true", help="Enable consistency-gated temporal warm-start")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--vmax", type=float, default=64.0)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    engine = FFSL1S100(model_dir=args.model_dir, iters=args.iters, num_threads=args.threads)
    if args.temporal:
        engine.set_temporal(True, diff_thresh=2.5, alpha=0.7)
    print(f"[Live-L1] Ready {engine.target_h}x{engine.target_w} K={args.iters} temporal={args.temporal} load={engine.load_timings_ms}", flush=True)

    shared_jpg = SharedJPEG()
    if args.port > 0:
        start_mjpeg_server(shared_jpg, "0.0.0.0", args.port, f"FFS L1 ({engine.target_h}x{engine.target_w}, K={args.iters}) - RDK S100")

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

    # Thread 1: Capture & Resize
    def capture_worker():
        if args.source == "demo":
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
                l_orig, r_orig = pairs[idx]
                l_rs = cv2.resize(l_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                r_rs = cv2.resize(r_orig, (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                put_latest(q_pre, (l_rs, r_rs))
        else:
            cap = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not stop_ev.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.002)
                    continue
                mid = frame.shape[1] // 2
                l_rs = cv2.resize(frame[:, :mid], (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                r_rs = cv2.resize(frame[:, mid:], (engine.target_w, engine.target_h), interpolation=cv2.INTER_LINEAR)
                put_latest(q_pre, (l_rs, r_rs))
            cap.release()

    # Thread 3: Postprocess, HUD, JPEG encode
    vmax = args.vmax if args.vmax > 0 else None

    def post_worker():
        while not stop_ev.is_set():
            try:
                item = q_post.get(timeout=0.5)
            except queue.Empty:
                continue
            frame_cnt, l_rs, disp, tm, fps_ema = item
            disp_vis = colorize_disparity(disp, vmax=vmax)
            canvas = np.concatenate([l_rs, disp_vis], axis=1)
            hud = (
                f"#{frame_cnt} | {engine.target_h}x{engine.target_w} K={args.iters} | "
                f"BPU:{tm['bpu_e2e_ms']:.1f}ms ({tm['bpu_fps']:.1f}FPS) | Pipe:{fps_ema:.1f}FPS"
            )
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (0, 0, 0), -1)
            cv2.putText(canvas, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1, cv2.LINE_AA)
            if args.port > 0:
                shared_jpg.update(canvas, quality=args.jpeg_quality)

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
                l_rs, r_rs = q_pre.get(timeout=2.0)
            except queue.Empty:
                continue
            disp, tm = engine.infer_resized_bgr(l_rs, r_rs)
            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            fps_ema = inst_fps if frame_cnt == 0 else (0.85 * fps_ema + 0.15 * inst_fps)
            frame_cnt += 1
            put_latest(q_post, (frame_cnt, l_rs, disp, tm, fps_ema))
            if frame_cnt % 60 == 0:
                print(
                    f"[Live-L1] #{frame_cnt} | Pipe={fps_ema:.1f} FPS | BPU+NEON={tm['bpu_e2e_ms']:.2f}ms "
                    f"(M1={tm['M1_ms']:.1f} M2={tm['M2_ms']:.1f} Lk={tm['M3_lookup_ms']:.1f} M3b={tm['M3_bpu_ms']:.1f} M4={tm['M4_ms']:.1f})",
                    flush=True,
                )
            if args.max_frames > 0 and frame_cnt >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        th1.join(timeout=1.0)
        th3.join(timeout=1.0)
        engine.close()


if __name__ == "__main__":
    main()
