"""Service layer: the search use case that composes ports and adapters."""

from src.adapter.camera import SyntheticCameraStream
from src.adapter.detector import FakeDetector, UltralyticsByteTrackDetector
from src.domain.models import CameraView, Detection, SearchEvent, ServiceSettings, VerificationJob
from src.ports.detector import Detector
from src.service.search import SearchService

__all__ = [
    "CameraView",
    "Detection",
    "Detector",
    "FakeDetector",
    "SearchEvent",
    "SearchService",
    "ServiceSettings",
    "SyntheticCameraStream",
    "UltralyticsByteTrackDetector",
    "VerificationJob",
]
