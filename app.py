#!/usr/bin/env python3
"""Entry point: loads config/config.yaml, wires auth, and runs the dashboard."""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.adapter.camera_config import load_env_file
from src.domain.models import CameraConfigError
from src.delivery.bootstrap import build_service
from src.delivery.gradio import create_app, launch

DEFAULT_CONFIG = "config/config.yaml"


@dataclass
class Config:
    """Runtime settings loaded from config/config.yaml."""

    log_level: str
    demo: bool
    demo_cameras: int
    output: str
    cameras: str
    env_file: str
    detector: str
    tracker: str
    device: str
    imgsz: int
    min_box: int
    det_conf: float
    attr_threshold: float
    fps: float
    match_hold: float
    retention_days: int
    ollama: str
    vlm: str
    query_timeout: float
    vlm_timeout: float
    server_name: str
    port: int
    auth_user: str | None
    auth_password: str | None


def load_config(path: str = DEFAULT_CONFIG) -> Config:
    """Read config/config.yaml and return typed settings."""
    file = Path(path)
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {} if file.exists() else {}
    app, files, det, search, vlm, server, auth = (
        data.get("app", {}),
        data.get("files", {}),
        data.get("detector", {}),
        data.get("search", {}),
        data.get("vlm", {}),
        data.get("server", {}),
        data.get("auth", {}),
    )
    return Config(
        log_level=app.get("log_level", "INFO"),
        demo=app.get("demo", False),
        demo_cameras=app.get("demo_cameras", 7),
        output=app.get("output", "captures_vlm"),
        cameras=files.get("cameras", "cameras.json"),
        env_file=files.get("env_file", "credentials.env"),
        detector=det.get("model", "yolo26s.pt"),
        tracker=det.get("tracker", "bytetrack.yaml"),
        device=det.get("device", "auto"),
        imgsz=det.get("image_size", 960),
        min_box=det.get("min_box_height", 80),
        det_conf=det.get("det_conf", 0.65),
        attr_threshold=search.get("attr_threshold", 0.65),
        fps=search.get("fps", 5.0),
        match_hold=search.get("match_hold", 8.0),
        retention_days=search.get("retention_days", 14),
        ollama=vlm.get("host", "http://127.0.0.1:11434"),
        vlm=vlm.get("model", "qwen2.5vl:3b"),
        query_timeout=vlm.get("query_timeout", 180.0),
        vlm_timeout=vlm.get("timeout", 180.0),
        server_name=server.get("name", "127.0.0.1"),
        port=server.get("port", 7860),
        auth_user=auth.get("username"),
        auth_password=auth.get("password"),
    )


def _load_runtime_environment(env_file: str) -> None:
    """Load secrets from an env file if present."""
    path = Path(env_file)
    if path.exists():
        if not path.is_file():
            raise CameraConfigError(f"env_file harus menunjuk file, bukan directory: {path}")
        load_env_file(path)


def _auth(config: Config) -> tuple[str, str]:
    """Resolve and validate dashboard credentials, with environment overrides."""
    username = os.environ.get("DASHBOARD_USER", config.auth_user or "")
    password = os.environ.get("DASHBOARD_PASSWORD", config.auth_password or "")
    if not username or not password:
        raise CameraConfigError("Dashboard wajib memakai autentikasi. Isi auth di config.yaml atau DASHBOARD_USER/DASHBOARD_PASSWORD.")
    if password.startswith("replace-with"):
        raise CameraConfigError("DASHBOARD_PASSWORD tidak boleh memakai nilai contoh")
    return username, password


def main() -> None:
    """Run the dashboard until shutdown."""
    config = load_config()
    logging.basicConfig(level=getattr(logging, config.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _load_runtime_environment(config.env_file)
    auth = _auth(config)
    service = build_service(config)
    dashboard = create_app(service)
    service.start()
    try:
        launch(dashboard, auth=auth, output_dir=config.output, server_name=config.server_name, port=config.port)
    finally:
        service.stop()


if __name__ == "__main__":
    main()
