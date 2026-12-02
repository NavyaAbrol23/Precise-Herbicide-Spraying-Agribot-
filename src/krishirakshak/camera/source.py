"""Continuous frame capture from a USB camera or a video file.

A background thread always keeps only the newest frame, so a slow model never
builds up latency (we process "now", not a growing backlog). Camera unplug /
replug is handled by reopening with a back-off.
"""
from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
}


@dataclass
class Frame:
    image: np.ndarray       # BGR uint8
    index: int
    timestamp: float        # time.monotonic() at capture


class FrameSource:
    def __init__(self, source, width=1280, height=720, fps=30, fourcc="MJPG", backend="auto",
                 reconnect_delay_s=2.0, max_reconnect_attempts=0, loop_video=False, video_realtime=True):
        self.is_file = isinstance(source, str) and not source.isdigit()
        self.source = source if self.is_file else int(source)
        if self.is_file and not Path(self.source).is_file():
            raise FileNotFoundError(f"Video file not found: {self.source}")
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.fourcc, self.backend = fourcc, backend
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_attempts = max_reconnect_attempts
        self.loop_video, self.video_realtime = loop_video, video_realtime

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._new = threading.Event()
        self._consumed = threading.Event()
        self._consumed.set()
        # video file + not realtime -> lossless hand-off (every frame processed, for evaluation)
        self.lossless = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._index = 0
        self.connected = False
        self.finished = False           # video reached its end (and not looping)
        self.status = "init"
        self.native_fps = None

    # ------------------------------------------------------------------ open
    @classmethod
    def from_config(cls, cam_cfg: dict, source_override=None):
        src = source_override if source_override is not None else cam_cfg.get("source", 0)
        return cls(str(src), cam_cfg.get("width", 1280), cam_cfg.get("height", 720), cam_cfg.get("fps", 30),
                   cam_cfg.get("fourcc", "MJPG"), cam_cfg.get("backend", "auto"),
                   cam_cfg.get("reconnect_delay_s", 2.0), cam_cfg.get("max_reconnect_attempts", 0),
                   cam_cfg.get("loop_video", False), cam_cfg.get("video_realtime", True))

    def _open(self) -> bool:
        if self.is_file:
            cap = cv2.VideoCapture(str(self.source))
        else:
            be = self.backend
            if be == "auto":
                be = "dshow" if platform.system() == "Windows" else ("v4l2" if platform.system() == "Linux" else None)
            cap = cv2.VideoCapture(self.source, _BACKENDS[be]) if be in _BACKENDS else cv2.VideoCapture(self.source)
            if cap.isOpened():
                if self.fourcc:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        self.native_fps = cap.get(cv2.CAP_PROP_FPS) or None
        aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not self.is_file and (aw, ah) != (self.width, self.height):
            print(f"[camera] WARNING: requested {self.width}x{self.height}, camera gave {aw}x{ah}. "
                  f"Calibration must be done at the resolution you actually run.")
        self.connected = True
        self.status = f"open {aw}x{ah} @ {self.native_fps or '?'} fps"
        print(f"[camera] {self.status} ({'file' if self.is_file else 'device'} {self.source})")
        return True

    # ------------------------------------------------------------- thread loop
    def start(self) -> "FrameSource":
        if not self._open():
            if self.is_file:
                raise RuntimeError(f"Could not open video file {self.source} (codec missing?)")
            print(f"[camera] Could not open camera index {self.source}; will keep retrying...")
        self.lossless = self.is_file and not self.video_realtime
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        attempts = 0
        period = 1.0 / self.native_fps if (self.is_file and self.video_realtime and self.native_fps) else 0.0
        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                self.connected = False
                self.status = "disconnected - reconnecting"
                if self.max_reconnect_attempts and attempts >= self.max_reconnect_attempts:
                    self.status = "gave up reconnecting"
                    self.finished = True
                    return
                time.sleep(self.reconnect_delay_s)
                attempts += 1
                if self._open():
                    attempts = 0
                continue
            if self.lossless:
                while not self._consumed.wait(0.1):
                    if self._stop.is_set():
                        return
            t0 = time.monotonic()
            ok, img = self._cap.read()
            if not ok or img is None:
                if self.is_file:
                    if self.loop_video:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.finished = True
                    self.status = "end of video"
                    return
                print("[camera] read failed - camera unplugged? reopening")
                self._cap.release()
                self._cap = None
                continue
            with self._lock:
                self._index += 1
                self._latest = Frame(img, self._index, time.monotonic())
                self._consumed.clear()
            self._new.set()
            if period:
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def read(self, timeout: float = 1.0) -> Frame | None:
        """Newest frame not yet returned, or None on timeout / end of video."""
        if not self._new.wait(timeout):
            return None
        with self._lock:
            self._new.clear()
            self._consumed.set()
            return self._latest

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
