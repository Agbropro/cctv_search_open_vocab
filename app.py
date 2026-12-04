#!/usr/bin/env python3
"""Authenticated Gradio dashboard for the threaded CCTV search service."""

from __future__ import annotations

import argparse
import logging
import os
import threading
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from cctv_search import CameraConfigError, load_cameras, load_env_file
from core.query import FakeQueryInterpreter, OllamaQueryInterpreter
from core.service import SearchService, ServiceSettings, UltralyticsByteTrackDetector
from core.verifier import FakeVerifier, OllamaVerifier

LOGGER = logging.getLogger("cctv_chat_search")

CSS = """
.dashboard-title { margin-bottom: 0 !important; }
.candidate-note { color: #a66b00; }
.camera-label p { margin: 0.1rem 0 0.25rem 0; }
.camera-tile img { object-fit: contain !important; background: #101317; }
"""


def _blank_frame() -> np.ndarray:
    return np.full((360, 640, 3), (22, 25, 29), dtype=np.uint8)


def _tile_label(name: str, status: str, score: float = 0.0) -> str:
    if status == "MATCH":
        return f"### 🟢 {name} · MATCH {score:.2f}"
    if status == "idle":
        return f"### ⚪ {name} · idle"
    return f"### ⛔ {name} · offline"


def create_app(service: SearchService) -> gr.Blocks:
    """Build the UI without starting threads or opening a network port."""

    camera_count = len(service.cameras)
    camera_choices = [(camera.name, camera.id) for camera in service.cameras]
    initial_camera = service.cameras[0].id
    initial_views = service.get_tiles()
    chat_lock = threading.Lock()
    chat_log: list[dict[str, Any]] = []
    refresh_lock = threading.Lock()

    def submit_message(message: str, _history: list[dict[str, Any]] | None):
        text = (message or "").strip()
        if not text:
            with chat_lock:
                return "", list(chat_log[-100:])
        command = text.casefold()
        if command in {"stop", "berhenti"}:
            service.stop_query()
            reply = "Pencarian dihentikan. Streaming kamera tetap aktif."
        elif command == "status":
            reply = service.status_summary()
        else:
            service.set_query(text)
            reply = "Memahami permintaanmu di latar belakang…"
        with chat_lock:
            chat_log.append({"role": "user", "content": text})
            chat_log.append({"role": "assistant", "content": reply})
            if len(chat_log) > 200:
                del chat_log[:-100]
            return "", list(chat_log[-100:])

    def refresh(
        event_cursor: float | None,
        show_all: bool,
        spotlight_camera: str,
    ):
        if not refresh_lock.acquire(blocking=False):
            return [gr.skip()] * (camera_count * 2 + 9)
        try:
            cursor = int(event_cursor or 0)
            events = service.get_events(cursor)
            new_chat_messages: list[dict[str, Any]] = []
            has_match_event = False
            for event in events:
                cursor = max(cursor, event.id)
                if event.kind == "match":
                    has_match_event = True
                if event.kind in {
                    "query_ready",
                    "query_error",
                    "query_stopped",
                    "match",
                    "verifier_error",
                    "storage_error",
                }:
                    prefix = "[ALERT] " if event.kind == "match" else ""
                    new_chat_messages.append({"role": "assistant", "content": prefix + event.text})

            if new_chat_messages:
                with chat_lock:
                    chat_log.extend(new_chat_messages)
                    if len(chat_log) > 200:
                        del chat_log[:-100]
                    chat_out: Any = list(chat_log[-100:])
            else:
                chat_out = gr.skip()

            views = service.get_tiles(include_all=bool(show_all))
            frames: list[np.ndarray] = []
            labels: list[str] = []
            for index in range(camera_count):
                if index < len(views):
                    view = views[index]
                    frames.append(view.frame)
                    labels.append(_tile_label(view.name, view.status, view.score))
                else:
                    frames.append(_blank_frame())
                    labels.append("### —")

            spotlight_frame, spotlight_text, spotlight_rows = service.spotlight(spotlight_camera)
            gallery_out: Any = service.history_gallery() if has_match_event else gr.skip()
            verdicts_out: Any = service.latest_verdict_rows() if has_match_event else gr.skip()
            return [
                *frames,
                *labels,
                service.status_summary(),
                chat_out,
                gallery_out,
                verdicts_out,
                service.health_rows(),
                spotlight_frame,
                spotlight_text,
                spotlight_rows,
                cursor,
            ]
        finally:
            refresh_lock.release()

    def update_settings(det_conf: float, attr_threshold: float, cycle_hz: float, show_non_matches: bool):
        service.update_settings(
            det_conf=det_conf,
            attr_threshold=attr_threshold,
            cycle_hz=cycle_hz,
            show_non_matches=show_non_matches,
        )
        return service.status_summary()

    with gr.Blocks(title="CCTV Chat Search", fill_width=True) as dashboard:
        gr.Markdown("# CCTV Chat Search", elem_classes="dashboard-title")
        gr.Markdown(
            "<span class='candidate-note'>Hasil adalah kandidat untuk ditinjau manusia, bukan bukti final.</span>"
        )
        event_cursor = gr.State(0)

        with gr.Accordion("Pengaturan runtime", open=False):
            with gr.Row():
                det_conf = gr.Slider(
                    0.05,
                    0.95,
                    value=service.settings.det_conf,
                    step=0.05,
                    label="Threshold deteksi",
                )
                attr_threshold = gr.Slider(
                    0.05,
                    1.0,
                    value=service.settings.attr_threshold,
                    step=0.05,
                    label="Threshold atribut",
                )
                cycle_hz = gr.Slider(
                    0.5,
                    10.0,
                    value=service.settings.cycle_hz,
                    step=0.5,
                    label="Siklus inferensi (Hz)",
                )
                show_non_matches = gr.Checkbox(
                    value=service.settings.show_non_matches,
                    label="Gambar bbox non-match",
                )
            apply_settings = gr.Button("Terapkan pengaturan", variant="secondary")

        status = gr.Markdown(service.status_summary())

        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=320):
                gr.Markdown("## Chat")
                chat = gr.Chatbot(
                    height=590,
                    placeholder="Ketik deskripsi target untuk mulai memantau kamera.",
                    buttons=["copy"],
                )
                message = gr.Textbox(
                    placeholder="Bantu aku mencari orang berbaju hijau tua…",
                    show_label=False,
                )
                with gr.Row():
                    send = gr.Button("Kirim", variant="primary")
                    stop = gr.Button("Berhenti", variant="stop")
            with gr.Column(scale=5, min_width=720):
                with gr.Row():
                    gr.Markdown("## Kamera", scale=4)
                    show_all = gr.Checkbox(value=True, label="Tampilkan semua", scale=1)
                tile_images: list[gr.Image] = []
                tile_labels: list[gr.Markdown] = []
                for row_start in range(0, camera_count, 3):
                    with gr.Row():
                        for index in range(row_start, min(row_start + 3, camera_count)):
                            view = initial_views[index]
                            with gr.Column(min_width=230):
                                label = gr.Markdown(
                                    _tile_label(view.name, view.status, view.score),
                                    elem_classes="camera-label",
                                )
                                image = gr.Image(
                                    value=view.frame,
                                    interactive=False,
                                    show_label=False,
                                    height=230,
                                    elem_classes="camera-tile",
                                )
                                tile_labels.append(label)
                                tile_images.append(image)

        with gr.Tabs():
            with gr.Tab("Spotlight"):
                spotlight_camera = gr.Dropdown(
                    choices=camera_choices,
                    value=initial_camera,
                    label="Kamera",
                )
                with gr.Row():
                    spotlight_image = gr.Image(
                        value=initial_views[0].frame,
                        interactive=False,
                        show_label=False,
                        height=520,
                        scale=3,
                    )
                    with gr.Column(scale=2):
                        spotlight_detail = gr.Markdown("Belum ada hasil verifikasi.")
                        spotlight_verdicts = gr.Dataframe(
                            headers=["Ciri", "Verdict", "Alasan"],
                            value=[],
                            type="array",
                            interactive=False,
                            wrap=True,
                        )
            with gr.Tab("Riwayat"):
                gallery = gr.Gallery(
                    value=service.history_gallery(),
                    label="Alert terbaru",
                    columns=4,
                    rows=2,
                    height=430,
                    preview=True,
                )
                latest_verdicts = gr.Dataframe(
                    headers=["Ciri", "Verdict", "Alasan"],
                    value=service.latest_verdict_rows(),
                    type="array",
                    interactive=False,
                    wrap=True,
                    label="Verdict alert terbaru",
                )
            with gr.Tab("Kesehatan"):
                health = gr.Dataframe(
                    headers=["Kamera", "Koneksi", "Status", "Reconnect", "Frame terakhir", "Error"],
                    value=service.health_rows(),
                    type="array",
                    interactive=False,
                    wrap=True,
                )

        send.click(submit_message, [message, chat], [message, chat], queue=False, show_progress="hidden")
        message.submit(submit_message, [message, chat], [message, chat], queue=False, show_progress="hidden")
        stop.click(
            lambda history: submit_message("berhenti", history),
            [chat],
            [message, chat],
            queue=False,
            show_progress="hidden",
        )
        apply_settings.click(
            update_settings,
            [det_conf, attr_threshold, cycle_hz, show_non_matches],
            status,
            queue=False,
            show_progress="hidden",
        )

        timer_outputs = [
            *tile_images,
            *tile_labels,
            status,
            chat,
            gallery,
            latest_verdicts,
            health,
            spotlight_image,
            spotlight_detail,
            spotlight_verdicts,
            event_cursor,
        ]
        gr.Timer(1.0).tick(
            refresh,
            [event_cursor, show_all, spotlight_camera],
            timer_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

    return dashboard


def build_service(args: argparse.Namespace) -> SearchService:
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
        service = SearchService.demo(
            FakeQueryInterpreter(),
            FakeVerifier(),
            camera_count=args.demo_cameras,
            output_dir=args.output,
        )
        service.update_settings(
            det_conf=settings.det_conf,
            attr_threshold=settings.attr_threshold,
            cycle_hz=settings.cycle_hz,
        )
        return service

    cameras = load_cameras(args.cameras, default_fps=args.fps)
    interpreter = OllamaQueryInterpreter(args.ollama, args.vlm, args.query_timeout)
    verifier = OllamaVerifier(args.ollama, args.vlm, args.vlm_timeout)
    detector = UltralyticsByteTrackDetector(args.detector, args.tracker, args.device, args.imgsz)
    return SearchService(
        cameras,
        interpreter,
        verifier,
        detector,
        output_dir=args.output,
        settings=settings,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument(
        "--retention-days",
        type=int,
        default=14,
        help="hapus folder alert dan riwayat lebih lama dari N hari (0 = nonaktif)",
    )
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
    path = Path(env_file)
    if path.exists():
        if not path.is_file():
            raise CameraConfigError(f"--env-file harus menunjuk file, bukan directory: {path}")
        load_env_file(path)


def _auth(args: argparse.Namespace) -> tuple[str, str]:
    username = args.auth_user or os.environ.get("DASHBOARD_USER", "")
    password = args.auth_password or os.environ.get("DASHBOARD_PASSWORD", "")
    if not username or not password:
        raise CameraConfigError(
            "Dashboard wajib memakai autentikasi. Isi DASHBOARD_USER/DASHBOARD_PASSWORD "
            "atau gunakan --auth-user/--auth-password."
        )
    if len(password) < 12 or password.startswith("replace-with"):
        raise CameraConfigError("DASHBOARD_PASSWORD minimal 12 karakter dan tidak boleh memakai nilai contoh")
    return username, password


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _load_runtime_environment(args.env_file)
    auth = _auth(args)
    service = build_service(args)
    dashboard = create_app(service)
    service.start()
    try:
        dashboard.queue(default_concurrency_limit=8, max_size=64).launch(
            server_name=args.server_name,
            server_port=args.port,
            auth=auth,
            auth_message="Masuk dengan akun operator CCTV yang berwenang.",
            share=False,
            show_error=False,
            run_history=False,
            enable_monitoring=False,
            footer_links=[],
            allowed_paths=[str(Path(args.output).resolve())],
            quiet=False,
        )
    finally:
        service.stop()


if __name__ == "__main__":
    main()
