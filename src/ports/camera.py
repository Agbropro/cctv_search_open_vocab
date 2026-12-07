"""Outbound port for camera frame capture."""

from abc import ABC, abstractmethod

from src.domain.models import CameraCfg, Snapshot


class CameraStream(ABC):
    """Port implemented by every camera capture adapter."""

    cfg: CameraCfg
    online: bool
    reconnects: int
    last_error: str | None

    @abstractmethod
    def snapshot(self, max_age: float = 5.0) -> Snapshot | None:
        """Return the latest frame snapshot, or None if stale."""
        ...

    @abstractmethod
    def set_process_fps(self, value: float) -> None:
        """Set the capture frame rate."""
        ...

    @abstractmethod
    def start(self) -> None:
        """Start the capture thread."""
        ...

    @abstractmethod
    def join(self, timeout: float | None = None) -> None:
        """Wait for the capture thread to stop."""
        ...
