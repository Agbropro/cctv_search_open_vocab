"""Camera capture adapters: synthetic demo stream."""

import threading
import time

import cv2
import numpy as np

from cctv_search import CameraCfg, Snapshot
from src.ports.camera import CameraStream


class SyntheticCameraStream(threading.Thread, CameraStream):
    """In-memory moving scene used when `app.py --demo` is selected."""

    def __init__(self, cfg: CameraCfg, stop_event: threading.Event) -> None:
        super().__init__(daemon=True, name=f"synthetic-{cfg.id}")
        self.cfg, self.stop_event = cfg, stop_event
        self.online, self.reconnects, self.last_error = False, 0, None
        self._lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._process_fps = cfg.process_fps

    def set_process_fps(self, value: float) -> None:
        """Set the capture frame rate."""
        value = float(value)
        if value <= 0:
            raise ValueError("process_fps harus lebih besar dari nol")
        with self._lock:
            self._process_fps = value

    def snapshot(self, max_age: float = 5.0) -> Snapshot | None:
        """Return the latest frame snapshot, or None if stale."""
        with self._lock:
            snapshot = self._snapshot
        return snapshot if snapshot and time.time() - snapshot.ts <= max_age else None

    def run(self) -> None:
        """Generate demo frames until stopped."""
        self.online = True
        sequence = 0
        hue = sum(ord(char) for char in self.cfg.id) % 180
        while True:
            with self._lock:
                interval = 1.0 / max(self._process_fps, 0.1)
            if self.stop_event.wait(interval):
                break
            sequence += 1
            hsv = np.full((360, 640, 3), (hue, 90, 55), dtype=np.uint8)
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            position = int((sequence * 9) % 410) + 80
            cv2.rectangle(frame, (position, 80), (position + 90, 325), (45, 110, 45), -1)
            cv2.circle(frame, (position + 45, 55), 28, (120, 170, 210), -1)
            cv2.putText(frame, f"DEMO - {self.cfg.name}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            with self._lock:
                self._snapshot = Snapshot(sequence, time.time(), frame)
        self.online = False
