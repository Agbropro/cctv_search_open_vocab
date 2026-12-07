#!/usr/bin/env python3
"""Entry point: CLI, auth, and lifecycle for the CCTV search dashboard."""

import argparse
import logging
import os
from pathlib import Path

from src.adapter.camera_config import load_env_file
from src.domain.models import CameraConfigError
from src.delivery.bootstrap import build_service
from src.delivery.gradio import create_app, launch

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Dashboard CCTV Chat Search")
    parser.add_argument("--demo", action="store_true", help="stream, detector, dan VLM palsu tanpa perangkat eksternal")
    parser.add_argument("--demo-cameras", type=int, default=7)
    parser.add_argument("--cameras", default="cameras.json")
    parser.add_argument("--env-file", default="credentials.env")
    parser.add_argument("--output", default="captures_vlm")
    parser.add_argument("--detector", default="yolo26s.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--min-box", type=int, default=80)
    parser.add_argument("--det-conf", type=float, default=0.65)
    parser.add_argument("--attr-threshold", type=float, default=0.65)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--match-hold", type=float, default=8.0)
    parser.add_argument("--retention-days", type=int, default=14, help="hapus folder alert dan riwayat lebih lama dari N hari (0 = nonaktif)")
    parser.add_argument("--vlm", default="qwen2.5vl:3b")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--query-timeout", type=float, default=180.0)
    parser.add_argument("--vlm-timeout", type=float, default=180.0)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--auth-user")
    parser.add_argument("--auth-password")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args(argv)


def _load_runtime_environment(env_file: str) -> None:
    """Load secrets from an env file if present."""
    path = Path(env_file)
    if path.exists():
        if not path.is_file():
            raise CameraConfigError(f"--env-file harus menunjuk file, bukan directory: {path}")
        load_env_file(path)


def _auth(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve and validate dashboard credentials."""
    username = args.auth_user or os.environ.get("DASHBOARD_USER", "")
    password = args.auth_password or os.environ.get("DASHBOARD_PASSWORD", "")
    if not username or not password:
        raise CameraConfigError("Dashboard wajib memakai autentikasi. Isi DASHBOARD_USER/DASHBOARD_PASSWORD atau gunakan --auth-user/--auth-password.")
    if len(password) < 12 or password.startswith("replace-with"):
        raise CameraConfigError("DASHBOARD_PASSWORD minimal 12 karakter dan tidak boleh memakai nilai contoh")
    return username, password


def main(argv: list[str] | None = None) -> None:
    """Run the dashboard until shutdown."""
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _load_runtime_environment(args.env_file)
    auth = _auth(args)
    service = build_service(args)
    dashboard = create_app(service)
    service.start()
    try:
        launch(dashboard, auth=auth, output_dir=args.output, server_name=args.server_name, port=args.port)
    finally:
        service.stop()


if __name__ == "__main__":
    main()
