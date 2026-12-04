"""Threaded search service shared by every dashboard session.

The service owns camera capture, detector/tracker inference, VLM verification,
rendered frames, and the append-only event history.  UI handlers only enqueue
commands and read snapshots from this module.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from cctv_search import CameraCfg, CameraStream, Snapshot, pick_device
from core.query import COCO_IDS, Query, QueryInterpreter, QueryUnderstandingError
from core.verifier import VerificationResult, Verifier

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float


class Detector(Protocol):
    def track(self, camera_id: str, frame: np.ndarray, query: Query, confidence: float) -> list[Detection]: ...

    def reset(self) -> None: ...


@dataclass
class ServiceSettings:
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


@dataclass
class TrackState:
    generation: int
    last_seen: float
    frames: int = 0
    best_quality: float = 0.0
    best_crop: np.ndarray | None = None
    best_frame: np.ndarray | None = None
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
    camera_id: str
    track_id: int
    generation: int
    query: Query
    crop: np.ndarray
    frame: np.ndarray
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class SearchEvent:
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


@dataclass(frozen=True)
class CameraView:
    id: str
    name: str
    frame: np.ndarray
    online: bool
    matched: bool
    score: float
    status: str
    updated_at: float
    reconnects: int
    last_error: str | None
    verdicts: tuple[dict[str, object], ...]


@dataclass
class _CameraRuntime:
    frame: np.ndarray | None = None
    updated_at: float = 0.0
    online: bool = False
    detections: list[Detection] = field(default_factory=list)
    match_until: float = 0.0
    match_score: float = 0.0
    verdicts: list[dict[str, object]] = field(default_factory=list)
    last_error: str | None = None


@dataclass(frozen=True)
class _QueryCommand:
    raw: str
    generation: int


def _crop(frame: np.ndarray, box: Sequence[float], padding: float) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in box)
    box_width, box_height = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - padding * box_width))
    x2 = min(width, int(x2 + padding * box_width))
    y1 = max(0, int(y1 - padding * box_height))
    y2 = min(height, int(y2 + padding * box_height))
    return frame[y1:y2, x1:x2].copy()


def _crop_quality(crop: np.ndarray, box: Sequence[float]) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    area = max(0.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1])))
    return area * (0.5 + min(sharpness, 300.0) / 300.0)


class UltralyticsByteTrackDetector:
    """YOLO detector with independent ByteTrack state for each camera.

    Ultralytics attaches tracker state to its predictor.  Independent model
    wrappers prevent IDs from different cameras from contaminating each other.
    Instances are created lazily only after a query becomes active.
    """

    def __init__(
        self,
        model: str = "yolo26s.pt",
        tracker: str = "bytetrack.yaml",
        device: str = "auto",
        image_size: int = 960,
    ) -> None:
        self.model_path = model
        self.tracker = tracker
        self.device = pick_device(device)
        self.image_size = image_size
        self._models: dict[str, object] = {}

    def _model(self, camera_id: str):
        if camera_id not in self._models:
            from ultralytics import YOLO

            self._models[camera_id] = YOLO(self.model_path)
        return self._models[camera_id]

    def track(self, camera_id: str, frame: np.ndarray, query: Query, confidence: float) -> list[Detection]:
        class_id = COCO_IDS.get(query.target)
        if class_id is None:
            return []
        result = self._model(camera_id).track(
            frame,
            persist=True,
            classes=[class_id],
            conf=confidence,
            imgsz=self.image_size,
            device=self.device,
            tracker=self.tracker,
            verbose=False,
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().tolist()
        return [
            Detection(int(track_id), tuple(float(value) for value in box), float(score))
            for track_id, box, score in zip(ids, boxes, confidences)
        ]

    def reset(self) -> None:
        self._models.clear()


class FakeDetector:
    """Deterministic detector for demo mode and end-to-end tests."""

    def track(self, camera_id: str, frame: np.ndarray, query: Query, confidence: float) -> list[Detection]:
        height, width = frame.shape[:2]
        seed = sum(ord(char) for char in camera_id) % max(1, width // 4)
        travel = max(1, width // 3)
        x1 = int(width * 0.25 + (time.monotonic() * 25 + seed) % travel)
        y1 = int(height * 0.18)
        x2 = min(width - 1, x1 + max(40, int(width * 0.18)))
        y2 = min(height - 1, y1 + max(90, int(height * 0.68)))
        return [Detection(1, (float(x1), float(y1), float(x2), float(y2)), 0.93)]

    def reset(self) -> None:
        return None


class SyntheticCameraStream(threading.Thread):
    """In-memory moving scene used when `app.py --demo` is selected."""

    def __init__(self, cfg: CameraCfg, stop_event: threading.Event) -> None:
        super().__init__(daemon=True, name=f"synthetic-{cfg.id}")
        self.cfg = cfg
        self.stop_event = stop_event
        self.online = False
        self.reconnects = 0
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._process_fps = cfg.process_fps

    def set_process_fps(self, value: float) -> None:
        value = float(value)
        if value <= 0:
            raise ValueError("process_fps harus lebih besar dari nol")
        with self._lock:
            self._process_fps = value

    def snapshot(self, max_age: float = 5.0) -> Snapshot | None:
        with self._lock:
            snapshot = self._snapshot
        return snapshot if snapshot and time.time() - snapshot.ts <= max_age else None

    def run(self) -> None:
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
            cv2.putText(
                frame,
                f"DEMO - {self.cfg.name}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            with self._lock:
                self._snapshot = Snapshot(sequence, time.time(), frame)
        self.online = False


class SearchService:
    def __init__(
        self,
        cameras: Sequence[CameraCfg],
        interpreter: QueryInterpreter,
        verifier: Verifier,
        detector: Detector,
        *,
        output_dir: str | Path = "captures_vlm",
        settings: ServiceSettings | None = None,
        stream_factory: Callable[[CameraCfg, threading.Event], object] = CameraStream,
        event_limit: int = 500,
    ) -> None:
        if not cameras:
            raise ValueError("SearchService membutuhkan minimal satu kamera")
        self.cameras = list(cameras)
        self.interpreter = interpreter
        self.verifier = verifier
        self.detector = detector
        self.settings = settings or ServiceSettings()
        self.settings.validate()
        self.output_dir = Path(output_dir)
        self.stream_factory = stream_factory

        self._lock = threading.RLock()
        self._detector_lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._query_commands: queue.Queue[_QueryCommand] = queue.Queue(maxsize=1)
        self._jobs: queue.Queue[VerificationJob] = queue.Queue(maxsize=self.settings.queue_size)
        self._events: deque[SearchEvent] = deque(maxlen=event_limit)
        self._history: deque[SearchEvent] = deque(maxlen=event_limit)
        self._camera_state = {camera.id: _CameraRuntime() for camera in self.cameras}
        self._tracks: dict[tuple[str, int], TrackState] = {}
        self._streams: list[object] = []
        self._threads: list[threading.Thread] = []
        self._query: Query | None = None
        self._generation = 0
        self._event_sequence = 0
        self._running = False
        self._started_once = False
        self._last_sequences: dict[str, int] = {}
        self._load_history()

    @classmethod
    def demo(
        cls,
        interpreter: QueryInterpreter,
        verifier: Verifier,
        *,
        camera_count: int = 7,
        output_dir: str | Path = "captures_demo",
    ) -> SearchService:
        cameras = [
            CameraCfg(f"demo-{index + 1}", f"Demo Camera {index + 1}", f"synthetic://{index + 1}", 5.0)
            for index in range(camera_count)
        ]
        return cls(
            cameras,
            interpreter,
            verifier,
            FakeDetector(),
            output_dir=output_dir,
            stream_factory=SyntheticCameraStream,
            settings=ServiceSettings(min_box_height=40, min_track_frames=2, retry_gap_seconds=0.2),
        )

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            if self._started_once:
                raise RuntimeError("SearchService tidak dapat di-start ulang setelah stop; buat instance baru")
            self._started_once = True
            self._streams = [self.stream_factory(camera, self._stop_event) for camera in self.cameras]
            for stream in self._streams:
                set_fps = getattr(stream, "set_process_fps", None)
                if set_fps is not None:
                    set_fps(self.settings.cycle_hz)
            self._threads = [
                threading.Thread(target=self._query_loop, daemon=True, name="query-interpreter"),
                threading.Thread(target=self._verification_loop, daemon=True, name="vlm-verifier"),
                threading.Thread(target=self._engine_loop, daemon=True, name="search-engine"),
            ]
            self._running = True
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cleanup_retention()
        self._last_retention_cleanup = time.monotonic()
        for stream in self._streams:
            stream.start()
        for thread in self._threads:
            thread.start()
        self._emit("service_started", "Layanan pencarian aktif dan kamera sedang dihubungkan.")

    def stop(self, timeout: float = 12.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._generation += 1
            self._query = None
            self._tracks.clear()
            for state in self._camera_state.values():
                state.match_until = 0.0
                state.match_score = 0.0
                state.verdicts.clear()
            self._stop_event.set()
            while True:
                try:
                    self._query_commands.get_nowait()
                except queue.Empty:
                    break
        self._drain_jobs()
        deadline = time.monotonic() + timeout
        for thread in [*self._threads, *self._streams]:
            remaining = max(0.0, deadline - time.monotonic())
            if thread is not threading.current_thread():
                thread.join(timeout=remaining)
        remaining = max(0.0, deadline - time.monotonic())
        detector_acquired = self._detector_lock.acquire(timeout=remaining)
        if detector_acquired:
            try:
                self.detector.reset()
            finally:
                self._detector_lock.release()
        else:
            LOGGER.warning("Detector masih sibuk setelah batas stop %.1f detik; reset dilewati", timeout)
        self._emit("service_stopped", "Layanan pencarian dihentikan.")

    def set_query(self, raw: str) -> int:
        """Queue a replacement query and return its generation immediately."""
        text = raw.strip()
        if not text:
            raise ValueError("Query tidak boleh kosong")
        with self._lock:
            self._generation += 1
            generation = self._generation
            # A replacement query takes effect immediately. If parsing fails,
            # the old search must not continue silently in the background.
            self._query = None
            self._tracks.clear()
            for state in self._camera_state.values():
                state.match_until = 0.0
                state.match_score = 0.0
                state.verdicts.clear()
            while True:
                try:
                    self._query_commands.get_nowait()
                except queue.Empty:
                    break
            self._query_commands.put_nowait(_QueryCommand(text, generation))
        self._drain_jobs()
        self._emit(
            "query_received",
            f"Memahami permintaan baru: {text}",
            generation=generation,
        )
        return generation

    submit_query = set_query

    def stop_query(self) -> None:
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._query = None
            self._tracks.clear()
            for state in self._camera_state.values():
                state.match_until = 0.0
                state.match_score = 0.0
                state.verdicts.clear()
        self._drain_jobs()
        with self._detector_lock:
            self.detector.reset()
        self._emit("query_stopped", "Pencarian aktif dihentikan; streaming kamera tetap berjalan.", generation=generation)

    def update_settings(
        self,
        *,
        det_conf: float | None = None,
        attr_threshold: float | None = None,
        cycle_hz: float | None = None,
        show_non_matches: bool | None = None,
    ) -> ServiceSettings:
        with self._lock:
            candidate = ServiceSettings(**asdict(self.settings))
            if det_conf is not None:
                candidate.det_conf = float(det_conf)
            if attr_threshold is not None:
                candidate.attr_threshold = float(attr_threshold)
            if cycle_hz is not None:
                candidate.cycle_hz = float(cycle_hz)
            if show_non_matches is not None:
                candidate.show_non_matches = bool(show_non_matches)
            candidate.validate()
            self.settings = candidate
            streams = list(self._streams)
            result = ServiceSettings(**asdict(candidate))
        if cycle_hz is not None:
            for stream in streams:
                set_fps = getattr(stream, "set_process_fps", None)
                if set_fps is not None:
                    set_fps(candidate.cycle_hz)
        return result

    def get_events(self, after_id: int = 0) -> list[SearchEvent]:
        with self._lock:
            return [event for event in self._events if event.id > after_id]

    def pop_events(self) -> list[SearchEvent]:
        """Compatibility helper for single-consumer scripts; the UI uses cursors."""
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def get_tiles(self, include_all: bool = True) -> list[CameraView]:
        now = time.monotonic()
        streams = {stream.cfg.id: stream for stream in self._streams}
        views: list[CameraView] = []
        with self._lock:
            for camera in self.cameras:
                state = self._camera_state[camera.id]
                stream = streams.get(camera.id)
                online = bool(getattr(stream, "online", state.online))
                reconnects = int(getattr(stream, "reconnects", 0))
                last_error = getattr(stream, "last_error", None) or state.last_error
                matched = state.match_until > now
                if state.frame is None:
                    frame = self._placeholder(camera.name, "menghubungkan" if online else "offline")
                else:
                    frame = cv2.cvtColor(state.frame.copy(), cv2.COLOR_BGR2RGB)
                status = "MATCH" if matched else ("idle" if online else "offline")
                views.append(
                    CameraView(
                        camera.id,
                        camera.name,
                        frame,
                        online,
                        matched,
                        state.match_score if matched else 0.0,
                        status,
                        state.updated_at,
                        reconnects,
                        last_error,
                        tuple(dict(row) for row in state.verdicts),
                    )
                )
        views.sort(key=lambda view: (not view.matched, not view.online, view.name.lower()))
        if include_all:
            return views
        return [view for view in views if view.matched]

    def get_frame(self, camera_id: str) -> np.ndarray:
        """Return a copy of the latest rendered RGB frame for one camera."""
        for view in self.get_tiles():
            if view.id == camera_id:
                return view.frame.copy()
        raise KeyError(f"Kamera tidak dikenal: {camera_id}")

    def get_status(self) -> dict[str, object]:
        """Return a URL-free machine-readable snapshot for diagnostics/tests."""
        views = self.get_tiles()
        with self._lock:
            query = self._query
            generation = self._generation
            running = self._running
            queue_depth = self._jobs.qsize()
            settings = asdict(self.settings)
        return {
            "running": running,
            "generation": generation,
            "query": query.raw if query else None,
            "queue_depth": queue_depth,
            "settings": settings,
            "cameras": [
                {
                    "id": view.id,
                    "name": view.name,
                    "online": view.online,
                    "matched": view.matched,
                    "score": view.score,
                    "status": view.status,
                    "updated_at": view.updated_at,
                    "reconnects": view.reconnects,
                    "last_error": view.last_error,
                }
                for view in views
            ],
        }

    def status_summary(self) -> str:
        views = self.get_tiles()
        matches = [view.name for view in views if view.matched]
        online = sum(view.online for view in views)
        with self._lock:
            query = self._query
            queue_depth = self._jobs.qsize()
            settings = ServiceSettings(**asdict(self.settings))
        query_text = query.raw if query else "tidak ada query aktif"
        match_text = ", ".join(matches) if matches else "belum ada"
        return (
            f"**Query:** {query_text}  \n"
            f"**Kamera online:** {online}/{len(views)} · **Match:** {match_text} · "
            f"**Antrean VLM:** {queue_depth}/{settings.queue_size}  \n"
            f"**Threshold:** deteksi {settings.det_conf:.2f} · atribut {settings.attr_threshold:.2f} · "
            f"siklus {settings.cycle_hz:.1f} Hz"
        )

    def health_rows(self) -> list[list[object]]:
        return [
            [
                view.name,
                "online" if view.online else "offline",
                view.status,
                view.reconnects,
                datetime.fromtimestamp(view.updated_at).strftime("%H:%M:%S") if view.updated_at else "-",
                view.last_error or "-",
            ]
            for view in self.get_tiles()
        ]

    def history_gallery(self, limit: int = 30) -> list[tuple[str, str]]:
        with self._lock:
            events = [event for event in self._history if event.image]
        return [
            (event.image or "", f"{event.camera_name} · {event.time[11:19]} · skor {event.score:.2f}")
            for event in reversed(events[-limit:])
            if event.image and Path(event.image).exists()
        ]

    def latest_verdict_rows(self) -> list[list[object]]:
        with self._lock:
            event = next((item for item in reversed(self._history) if item.verdicts), None)
        if event is None:
            return []
        return [
            [row.get("attribute", ""), row.get("verdict", "unknown"), row.get("reason", "")]
            for row in event.verdicts
        ]

    def spotlight(self, camera_id: str | None) -> tuple[np.ndarray, str, list[list[object]]]:
        views = {view.id: view for view in self.get_tiles()}
        view = views.get(camera_id or "") or next(iter(views.values()))
        detail = (
            f"### {view.name}\n"
            f"Status: **{view.status}**"
            + (f" · skor atribut **{view.score:.2f}**" if view.matched else "")
            + "\n\nHasil adalah kandidat untuk ditinjau manusia, bukan bukti final."
        )
        rows = [
            [row.get("attribute", ""), row.get("verdict", "unknown"), row.get("reason", "")]
            for row in view.verdicts
        ]
        return view.frame, detail, rows

    def _query_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                command = self._query_commands.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                query = self.interpreter.understand(command.raw, command.generation)
            except QueryUnderstandingError as exc:
                with self._lock:
                    current = (
                        not self._stop_event.is_set()
                        and self._running
                        and command.generation == self._generation
                    )
                if current:
                    self._emit(
                        "query_error",
                        f"VLM tidak dapat memahami query: {exc}",
                        generation=command.generation,
                    )
                continue
            except Exception as exc:  # defensive boundary around external adapters
                LOGGER.exception("Unexpected query interpreter failure")
                with self._lock:
                    current = (
                        not self._stop_event.is_set()
                        and self._running
                        and command.generation == self._generation
                    )
                if current:
                    self._emit(
                        "query_error",
                        f"Parser query gagal: {type(exc).__name__}: {exc}",
                        generation=command.generation,
                    )
                continue
            with self._lock:
                if (
                    self._stop_event.is_set()
                    or not self._running
                    or command.generation != self._generation
                ):
                    continue
                self._query = query
                self._tracks.clear()
                for state in self._camera_state.values():
                    state.match_until = 0.0
                    state.match_score = 0.0
                    state.verdicts.clear()
            self._drain_jobs()
            with self._detector_lock:
                self.detector.reset()
            self._emit("query_ready", query.describe(), generation=query.generation)

    def _engine_loop(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            streams = list(self._streams)
            with self._lock:
                query = self._query
                settings = ServiceSettings(**asdict(self.settings))
            for stream in streams:
                if self._stop_event.is_set():
                    break
                camera = stream.cfg
                snapshot = stream.snapshot()
                with self._lock:
                    runtime = self._camera_state[camera.id]
                    runtime.online = bool(stream.online)
                    stream_error = getattr(stream, "last_error", None)
                    if stream_error:
                        runtime.last_error = str(stream_error)
                if snapshot is None or snapshot.seq == self._last_sequences.get(camera.id):
                    continue
                self._last_sequences[camera.id] = snapshot.seq
                detections: list[Detection] = []
                if query is not None:
                    try:
                        with self._detector_lock:
                            detections = self.detector.track(camera.id, snapshot.frame, query, settings.det_conf)
                        with self._lock:
                            query_is_current = (
                                self._running
                                and not self._stop_event.is_set()
                                and self._query is query
                                and query.generation == self._generation
                            )
                        if not query_is_current:
                            continue
                        self._process_detections(camera, snapshot, query, detections, settings)
                    except Exception as exc:
                        with self._lock:
                            current = self._running and not self._stop_event.is_set()
                            if current:
                                self._camera_state[camera.id].last_error = (
                                    f"detector: {type(exc).__name__}: {exc}"
                                )
                        if current:
                            LOGGER.exception("Detector failure for %s", camera.id)
                if self._stop_event.is_set():
                    break
                with self._lock:
                    current_query = self._query
                    if current_query is not query:
                        query = current_query
                        detections = []
                rendered = self._render(camera, snapshot.frame, detections, query, settings)
                with self._lock:
                    runtime = self._camera_state[camera.id]
                    runtime.frame = rendered
                    runtime.updated_at = snapshot.ts
                    runtime.detections = detections
                    runtime.online = bool(stream.online)
            self._cleanup_tracks(settings)
            if time.monotonic() - getattr(self, "_last_retention_cleanup", 0.0) >= settings.retention_cleanup_interval_seconds:
                self.cleanup_retention()
                self._last_retention_cleanup = time.monotonic()
            elapsed = time.monotonic() - started
            self._stop_event.wait(max(0.0, 1.0 / settings.cycle_hz - elapsed))

    def _process_detections(
        self,
        camera: CameraCfg,
        snapshot: Snapshot,
        query: Query,
        detections: Sequence[Detection],
        settings: ServiceSettings,
    ) -> None:
        now = time.monotonic()
        for detection in detections:
            with self._lock:
                if (
                    not self._running
                    or self._stop_event.is_set()
                    or self._query is not query
                    or query.generation != self._generation
                ):
                    return
            y1, y2 = detection.bbox[1], detection.bbox[3]
            if y2 - y1 < settings.min_box_height:
                continue
            crop = _crop(snapshot.frame, detection.bbox, settings.crop_padding)
            if crop.size == 0:
                continue
            key = (camera.id, detection.track_id)
            with self._lock:
                if (
                    not self._running
                    or self._stop_event.is_set()
                    or self._query is not query
                    or query.generation != self._generation
                ):
                    return
                state = self._tracks.get(key)
                if state is None or state.generation != query.generation:
                    state = TrackState(query.generation, now)
                    self._tracks[key] = state
                state.frames += 1
                state.last_seen = now
                state.confidence = detection.confidence
                quality = _crop_quality(crop, detection.bbox)
                if quality > state.best_quality:
                    state.best_quality = quality
                    state.best_crop = crop
                    state.best_frame = snapshot.frame.copy()
                    state.best_box = detection.bbox
                if state.event_emitted:
                    # Keep a continuously visible match active without
                    # generating duplicate alert events for the same track.
                    state.matched_until = now + settings.match_hold_seconds
                    runtime = self._camera_state[camera.id]
                    runtime.match_until = state.matched_until
                    runtime.match_score = state.score
                    runtime.verdicts = [dict(row) for row in state.verdicts]
                    continue
                if (
                    state.attempts >= settings.max_attempts
                    or state.frames < settings.min_track_frames
                    or now - state.last_try < settings.retry_gap_seconds
                    or state.best_crop is None
                    or state.best_frame is None
                    or state.best_box is None
                ):
                    continue
                job = VerificationJob(
                    camera.id,
                    detection.track_id,
                    query.generation,
                    query,
                    state.best_crop.copy(),
                    state.best_frame.copy(),
                    state.best_box,
                    detection.confidence,
                )
                try:
                    self._jobs.put_nowait(job)
                except queue.Full:
                    continue
                state.attempts += 1
                state.last_try = now

    def _verification_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            with self._lock:
                if job.generation != self._generation or self._query is None:
                    continue
                threshold = self.settings.attr_threshold
            try:
                result = self.verifier.verify(job.query, job.crop, threshold)
            except Exception as exc:
                with self._lock:
                    current = (
                        self._running
                        and not self._stop_event.is_set()
                        and job.generation == self._generation
                    )
                if current:
                    LOGGER.exception("Verifier failure for %s track %s", job.camera_id, job.track_id)
                    self._emit(
                        "verifier_error",
                        f"VLM verifier tidak merespons: {type(exc).__name__}: {exc}",
                        generation=job.generation,
                        camera_id=job.camera_id,
                    )
                continue
            self._apply_verification(job, result)

    def _apply_verification(self, job: VerificationJob, result: VerificationResult) -> None:
        now = time.monotonic()
        verdicts = [
            {"attribute": row.attribute, "verdict": row.verdict, "reason": row.reason}
            for row in result.verdicts
        ]
        key = (job.camera_id, job.track_id)
        with self._lock:
            if job.generation != self._generation:
                return
            state = self._tracks.get(key)
            if state is None or state.generation != job.generation:
                return
            state.score = result.score
            state.verdicts = verdicts
            if not result.matched or state.event_emitted:
                return
            state.event_emitted = True
            state.matched_until = now + self.settings.match_hold_seconds
            runtime = self._camera_state[job.camera_id]
            runtime.match_until = state.matched_until
            runtime.match_score = result.score
            runtime.verdicts = verdicts
        # Image encoding may be slow; keep it outside the shared-state lock.
        # Publication below rechecks generation and discards staged files when
        # a replacement query wins the race.
        try:
            image_path, crop_path, record = self._write_match_files(job, result)
        except (OSError, cv2.error) as exc:
            with self._lock:
                current_state = self._tracks.get(key)
                if job.generation != self._generation or current_state is not state:
                    return
                state.event_emitted = False
                state.matched_until = 0.0
                runtime.match_until = 0.0
                runtime.last_error = f"storage: {type(exc).__name__}: {exc}"
                self._emit(
                    "storage_error",
                    f"Alert tidak dapat disimpan: {type(exc).__name__}: {exc}",
                    generation=job.generation,
                    camera_id=job.camera_id,
                )
            return

        with self._lock:
            current_state = self._tracks.get(key)
            if job.generation != self._generation or current_state is not state:
                self._discard_staged_files(image_path, crop_path)
                return
            try:
                self._append_result(record)
            except OSError as exc:
                self._discard_staged_files(image_path, crop_path)
                state.event_emitted = False
                state.matched_until = 0.0
                runtime.match_until = 0.0
                runtime.last_error = f"storage: {type(exc).__name__}: {exc}"
                self._emit(
                    "storage_error",
                    f"Alert tidak dapat disimpan: {type(exc).__name__}: {exc}",
                    generation=job.generation,
                    camera_id=job.camera_id,
                )
                return
            camera = next(camera for camera in self.cameras if camera.id == job.camera_id)
            self._emit(
                "match",
                (
                    f"Ditemukan di **{camera.name}**: {result.true_count}/{len(result.verdicts)} "
                    f"ciri terpenuhi (skor {result.score:.2f})."
                ),
                generation=job.generation,
                camera_id=camera.id,
                camera_name=camera.name,
                score=result.score,
                image=str(image_path),
                crop=str(crop_path),
                verdicts=verdicts,
            )

    def _write_match_files(
        self, job: VerificationJob, result: VerificationResult
    ) -> tuple[Path, Path, dict[str, object]]:
        now = datetime.now()
        folder = self.output_dir / now.strftime("%Y%m%d") / job.camera_id
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{now:%H%M%S_%f}_track{job.track_id}"
        image_path = folder / f"{stem}.jpg"
        crop_path = folder / f"{stem}_crop.jpg"
        annotated = job.frame.copy()
        self._draw_box(annotated, job.bbox, (30, 210, 60), f"match {result.score:.2f} · track#{job.track_id}")
        image_written = cv2.imwrite(str(image_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        crop_written = cv2.imwrite(str(crop_path), job.crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not image_written or not crop_written:
            raise OSError(f"OpenCV gagal menulis alert ke {folder}")
        camera = next(camera for camera in self.cameras if camera.id == job.camera_id)
        record = {
            "time": now.isoformat(timespec="milliseconds"),
            "camera_id": camera.id,
            "camera_name": camera.name,
            "track_id": job.track_id,
            "query": job.query.raw,
            "target": job.query.target,
            "bbox": [round(value, 1) for value in job.bbox],
            "det_conf": round(job.confidence, 4),
            "attr_score": round(result.score, 4),
            "matched": result.matched,
            "verdicts": [
                {"attribute": row.attribute, "verdict": row.verdict, "reason": row.reason}
                for row in result.verdicts
            ],
            "image": str(image_path),
            "crop": str(crop_path),
        }
        return image_path, crop_path, record

    def _append_result(self, record: dict[str, object]) -> None:
        with self._result_lock, (self.output_dir / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _discard_staged_files(*paths: Path) -> None:
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Tidak dapat menghapus file alert stale: %s", path, exc_info=True)

    def _render(
        self,
        camera: CameraCfg,
        frame: np.ndarray,
        detections: Sequence[Detection],
        query: Query | None,
        settings: ServiceSettings,
    ) -> np.ndarray:
        image = frame.copy()
        now = time.monotonic()
        with self._lock:
            tracks = {key: value for key, value in self._tracks.items() if key[0] == camera.id}
        for detection in detections:
            state = tracks.get((camera.id, detection.track_id))
            matched = bool(state and state.matched_until > now)
            if not matched and not settings.show_non_matches:
                continue
            if matched:
                color = (30, 210, 60)
                label = f"match {state.score:.2f} · track#{detection.track_id}"
            else:
                color = (145, 145, 145)
                target = query.target if query is not None else "object"
                label = f"{target} {detection.confidence:.2f} · track#{detection.track_id}"
            self._draw_box(image, detection.bbox, color, label)
        banner = f"{camera.name}  |  {datetime.now():%Y-%m-%d %H:%M:%S}"
        if query is not None:
            banner += f"  |  query: {query.raw[:55]}"
        cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(image, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    @staticmethod
    def _draw_box(image: np.ndarray, bbox: Sequence[float], color: tuple[int, int, int], label: str) -> None:
        x1, y1, x2, y2 = (int(value) for value in bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(height + 8, y1)
        cv2.rectangle(image, (x1, label_y - height - 8), (x1 + width + 8, label_y), color, -1)
        cv2.putText(
            image,
            label,
            (x1 + 4, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    def cleanup_retention(self, now: datetime | None = None) -> int:
        """Delete alert folders and history entries older than retention_days."""
        with self._lock:
            retention_days = self.settings.retention_days
        if retention_days <= 0 or not self.output_dir.exists():
            return 0
        reference = now or datetime.now()
        cutoff_date = reference.date() - timedelta(days=retention_days)
        cutoff_dt = reference - timedelta(days=retention_days)
        removed = 0
        for entry in list(self.output_dir.iterdir()):
            if not entry.is_dir() or len(entry.name) != 8 or not entry.name.isdigit():
                continue
            try:
                folder_date = datetime.strptime(entry.name, "%Y%m%d").date()
            except ValueError:
                continue
            if folder_date < cutoff_date:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        results_path = self.output_dir / "results.jsonl"
        if results_path.exists():
            with self._result_lock:
                try:
                    lines = results_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    LOGGER.warning("Gagal membaca %s saat cleanup retensi", results_path, exc_info=True)
                    return removed
                kept: list[str] = []
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        record_time = datetime.fromisoformat(str(row.get("time", "")))
                    except (ValueError, json.JSONDecodeError):
                        kept.append(line)
                        continue
                    if record_time.tzinfo is not None and cutoff_dt.tzinfo is None:
                        record_cmp = record_time.replace(tzinfo=None)
                    else:
                        record_cmp = record_time
                    if record_cmp < cutoff_dt:
                        removed += 1
                    else:
                        kept.append(line)
                if len(kept) != len([line for line in lines if line.strip()]):
                    tmp_path = self.output_dir / "results.jsonl.tmp"
                    tmp_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                    tmp_path.replace(results_path)
        if removed:
            LOGGER.info("Retention cleanup menghapus %d folder/entri lebih lama dari %d hari", removed, retention_days)
        return removed

    def _cleanup_tracks(self, settings: ServiceSettings) -> None:
        now = time.monotonic()
        with self._lock:
            stale = [key for key, state in self._tracks.items() if now - state.last_seen > settings.track_ttl_seconds]
            for key in stale:
                del self._tracks[key]

    def _drain_jobs(self) -> None:
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                return

    def _emit(
        self,
        kind: str,
        text: str,
        *,
        generation: int | None = None,
        camera_id: str | None = None,
        camera_name: str | None = None,
        score: float | None = None,
        image: str | None = None,
        crop: str | None = None,
        verdicts: Sequence[dict[str, object]] = (),
    ) -> SearchEvent:
        with self._lock:
            self._event_sequence += 1
            event = SearchEvent(
                self._event_sequence,
                kind,
                datetime.now().isoformat(timespec="seconds"),
                text,
                self._generation if generation is None else generation,
                camera_id,
                camera_name,
                score,
                image,
                crop,
                tuple(dict(row) for row in verdicts),
            )
            self._events.append(event)
            if kind == "match":
                self._history.append(event)
            return event

    def _load_history(self) -> None:
        path = self.output_dir / "results.jsonl"
        if not path.exists():
            return
        try:
            lines = path.read_text(encoding="utf-8").splitlines()[-self._history.maxlen :]
            for line in lines:
                row = json.loads(line)
                self._event_sequence += 1
                self._history.append(
                    SearchEvent(
                        self._event_sequence,
                        "match",
                        str(row.get("time", "")),
                        f"Riwayat match di {row.get('camera_name', row.get('camera_id', '-'))}",
                        0,
                        row.get("camera_id"),
                        row.get("camera_name"),
                        float(row.get("attr_score", 0.0)),
                        row.get("image"),
                        row.get("crop"),
                        tuple(row.get("verdicts", [])),
                    )
                )
        except (OSError, ValueError, json.JSONDecodeError):
            LOGGER.warning("Tidak dapat membaca riwayat %s", path, exc_info=True)

    @staticmethod
    def _placeholder(name: str, status: str) -> np.ndarray:
        image = np.full((360, 640, 3), (22, 25, 29), dtype=np.uint8)
        cv2.putText(image, name, (28, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (225, 225, 225), 2, cv2.LINE_AA)
        cv2.putText(image, status, (28, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (135, 145, 155), 2, cv2.LINE_AA)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
