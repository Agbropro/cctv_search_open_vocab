"""Domain models and rules."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from src.domain.enums import Target

if TYPE_CHECKING:
    import numpy as np

VerdictValue = Literal["true", "false", "unknown"]


@dataclass(frozen=True, slots=True)
class Detection:
    """One tracked box returned by a detector."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass
class ServiceSettings:
    """Runtime tuning knobs for the search service."""

    det_conf: float = 0.65
    attr_threshold: float = 0.65
    cycle_hz: float = 5.0
    image_size: int = 960
    min_box_height: int = 80
    crop_padding: float = 0.20
    min_track_frames: int = 3
    max_attempts: int = 3
    retry_gap_seconds: float = 3.0
    track_ttl_seconds: float = 60.0
    match_hold_seconds: float = 8.0
    queue_size: int = 8
    show_non_matches: bool = True
    retention_days: int = 14
    retention_cleanup_interval_seconds: float = 3600.0

    def validate(self) -> None:
        """Reject out-of-range settings."""
        for name in ("det_conf", "attr_threshold"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} harus berada pada rentang 0..1")
        if self.cycle_hz <= 0:
            raise ValueError("cycle_hz harus lebih besar dari 0")
        if self.min_track_frames < 1 or self.max_attempts < 1 or self.queue_size < 1:
            raise ValueError("min_track_frames, max_attempts, dan queue_size minimal 1")
        if self.retention_days < 0:
            raise ValueError("retention_days tidak boleh negatif")
        if self.retention_cleanup_interval_seconds <= 0:
            raise ValueError("retention_cleanup_interval_seconds harus lebih besar dari 0")


@dataclass(frozen=True, slots=True)
class SearchEvent:
    """Append-only UI event (query state, match, error)."""

    id: int
    kind: str
    time: str
    text: str
    query_generation: int
    camera_id: str | None = None
    camera_name: str | None = None
    score: float | None = None
    image: str | None = None
    crop: str | None = None
    verdicts: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class Query:
    """A user search request resolved to a detector target and visual attributes."""

    raw: str
    target: Target
    attributes: tuple[str, ...]
    generation: int

    def describe(self) -> str:
        """Render a human-readable confirmation of the interpreted query."""
        details = "\n".join(f"{index}. {attribute}" for index, attribute in enumerate(self.attributes, 1))
        return (
            f"Aku mengerti targetnya **{self.target}**, dengan ciri:\n{details}\n\n"
            "Pemantauan semua kamera sudah dimulai. Ketik ulang bila tafsiran ini keliru."
        )


@dataclass(frozen=True, slots=True)
class Verdict:
    """One attribute checked against a crop."""

    attribute: str
    verdict: VerdictValue
    reason: str = ""


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of checking every attribute against a crop."""

    verdicts: tuple[Verdict, ...]
    matched: bool
    score: float
    true_count: int
    false_count: int
    unknown_count: int

    @classmethod
    def decide(cls, verdicts: Sequence[Verdict], threshold: float = 0.65) -> "VerificationResult":
        """Build a result: any false fails, score = true/total must meet threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus berada pada rentang 0..1")
        rows = tuple(verdicts)
        true_count = sum(row.verdict == "true" for row in rows)
        false_count = sum(row.verdict == "false" for row in rows)
        unknown_count = sum(row.verdict == "unknown" for row in rows)
        score = true_count / len(rows) if rows else 0.0
        return cls(rows, bool(rows) and false_count == 0 and score >= threshold, score, true_count, false_count, unknown_count)


@dataclass
class TrackState:
    """Per-track progress toward a match for the active query."""

    generation: int
    last_seen: float
    frames: int = 0
    best_quality: float = 0.0
    best_crop: "np.ndarray | None" = None
    best_frame: "np.ndarray | None" = None
    best_box: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    attempts: int = 0
    last_try: float = -1e9
    matched_until: float = 0.0
    score: float = 0.0
    verdicts: list[dict[str, object]] = field(default_factory=list)
    event_emitted: bool = False


@dataclass(frozen=True)
class VerificationJob:
    """A queued crop awaiting VLM verification."""

    camera_id: str
    track_id: int
    generation: int
    query: Query
    crop: "np.ndarray"
    frame: "np.ndarray"
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class CameraView:
    """Read-model of one camera tile for the UI."""

    id: str
    name: str
    frame: "np.ndarray"
    online: bool
    matched: bool
    score: float
    status: str
    updated_at: float
    reconnects: int
    last_error: str | None
    verdicts: tuple[dict[str, object], ...]


@dataclass
class CameraRuntime:
    """Mutable per-camera state owned by the service."""

    frame: "np.ndarray | None" = None
    updated_at: float = 0.0
    online: bool = False
    detections: list[Detection] = field(default_factory=list)
    match_until: float = 0.0
    match_score: float = 0.0
    verdicts: list[dict[str, object]] = field(default_factory=list)
    last_error: str | None = None


@dataclass(frozen=True)
class QueryCommand:
    """A queued raw query with its generation."""

    raw: str
    generation: int


@dataclass(frozen=True, slots=True)
class CameraCfg:
    """Static configuration for one camera."""

    id: str
    name: str
    url: str
    process_fps: float


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One captured frame with its sequence number and timestamp."""

    seq: int
    ts: float
    frame: "np.ndarray"


class CameraConfigError(ValueError):
    """Raised when camera configuration is invalid or incomplete."""


decide = VerificationResult.decide
