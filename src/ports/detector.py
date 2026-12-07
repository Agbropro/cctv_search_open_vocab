"""Outbound port for object detection and tracking."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from src.domain.models import Detection, Query

if TYPE_CHECKING:
    import numpy as np


class Detector(ABC):
    """Port implemented by every detector/tracker adapter."""

    @abstractmethod
    def track(self, camera_id: str, frame: "np.ndarray", query: Query, confidence: float) -> list[Detection]:
        """Detect and track query targets in one frame."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear all tracking state."""
        ...
