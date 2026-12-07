"""Detector adapters: Ultralytics YOLO+ByteTrack and a deterministic fake."""

import time
from typing import TYPE_CHECKING

from src.domain.models import Detection, Query
from src.ports.detector import Detector

if TYPE_CHECKING:
    import numpy as np


def pick_device(arg: str) -> str:
    """Resolve 'auto' to cuda device '0' if available, else 'cpu'."""
    if arg != "auto":
        return arg
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class UltralyticsByteTrackDetector(Detector):
    """YOLO detector with independent ByteTrack state per camera."""

    def __init__(self, model: str = "yolo26s.pt", tracker: str = "bytetrack.yaml", device: str = "auto", image_size: int = 960) -> None:
        self.model_path, self.tracker, self.device, self.image_size = model, tracker, pick_device(device), image_size
        self._models: dict[str, object] = {}

    def _model(self, camera_id: str):
        if camera_id not in self._models:
            from ultralytics import YOLO

            self._models[camera_id] = YOLO(self.model_path)
        return self._models[camera_id]

    def track(self, camera_id: str, frame: "np.ndarray", query: Query, confidence: float) -> list[Detection]:
        """Detect and track query targets in one frame."""
        result = self._model(camera_id).track(
            frame, persist=True, classes=[query.target.coco_id], conf=confidence,
            imgsz=self.image_size, device=self.device, tracker=self.tracker, verbose=False,
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().tolist()
        return [Detection(int(i), tuple(float(v) for v in box), float(s)) for i, box, s in zip(ids, boxes, confidences)]

    def reset(self) -> None:
        """Clear all tracking state."""
        self._models.clear()


class FakeDetector(Detector):
    """Deterministic detector for demo mode and tests."""

    def track(self, camera_id: str, frame: "np.ndarray", query: Query, confidence: float) -> list[Detection]:
        """Return one moving box derived from the camera id."""
        height, width = frame.shape[:2]
        seed = sum(ord(c) for c in camera_id) % max(1, width // 4)
        travel = max(1, width // 3)
        x1 = int(width * 0.25 + (time.monotonic() * 25 + seed) % travel)
        y1 = int(height * 0.18)
        x2 = min(width - 1, x1 + max(40, int(width * 0.18)))
        y2 = min(height - 1, y1 + max(90, int(height * 0.68)))
        return [Detection(1, (float(x1), float(y1), float(x2), float(y2)), 0.93)]

    def reset(self) -> None:
        """No-op reset."""
        return None
