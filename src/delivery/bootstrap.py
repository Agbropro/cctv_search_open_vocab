"""Composition root: builds a SearchService from CLI args."""

import argparse

from src.adapter.camera_config import load_cameras
from src.adapter.detector import UltralyticsByteTrackDetector
from src.adapter.fake_query import FakeQueryInterpreter
from src.adapter.fake_verifier import FakeVerifier
from src.adapter.ollama_query import OllamaQueryInterpreter
from src.adapter.ollama_verifier import OllamaVerifier
from src.domain.models import ServiceSettings
from src.service import SearchService


def build_service(args: argparse.Namespace) -> SearchService:
    """Wire adapters and settings into a SearchService."""
    settings = ServiceSettings(
        det_conf=args.det_conf,
        attr_threshold=args.attr_threshold,
        cycle_hz=args.fps,
        image_size=args.imgsz,
        min_box_height=args.min_box,
        match_hold_seconds=args.match_hold,
        retention_days=args.retention_days,
    )
    if args.demo:
        service = SearchService.demo(FakeQueryInterpreter(), FakeVerifier(), camera_count=args.demo_cameras, output_dir=args.output)
        service.update_settings(det_conf=settings.det_conf, attr_threshold=settings.attr_threshold, cycle_hz=settings.cycle_hz)
        return service
    cameras = load_cameras(args.cameras, default_fps=args.fps)
    return SearchService(
        cameras,
        OllamaQueryInterpreter(args.ollama, args.vlm, args.query_timeout),
        OllamaVerifier(args.ollama, args.vlm, args.vlm_timeout),
        UltralyticsByteTrackDetector(args.detector, args.tracker, args.device, args.imgsz),
        output_dir=args.output,
        settings=settings,
    )
