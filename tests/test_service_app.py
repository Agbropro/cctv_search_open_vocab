from __future__ import annotations

import gc
import os
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path

from dataclasses import replace
from unittest.mock import patch

from app import _auth, build_service, create_app, load_config
from src.adapter.fake_query import FakeQueryInterpreter
from src.adapter.fake_verifier import FakeVerifier
from src.domain.models import CameraConfigError, Detection, Query
from src.ports.query import QueryError as QueryUnderstandingError
from src.service import SearchService


class SearchServiceIntegrationTests(unittest.TestCase):
    def test_demo_runs_query_to_match_and_persists_history(self):
        with tempfile.TemporaryDirectory() as folder:
            service = SearchService.demo(
                FakeQueryInterpreter(),
                FakeVerifier(),
                camera_count=2,
                output_dir=folder,
            )
            service.start()
            try:
                generation = service.set_query(
                    "Cari orang berbaju hijau tua membawa laptop dengan tangan kanan"
                )
                deadline = time.monotonic() + 5.0
                match = None
                while time.monotonic() < deadline:
                    match = next(
                        (
                            event
                            for event in service.get_events()
                            if event.kind == "match" and event.query_generation == generation
                        ),
                        None,
                    )
                    if match is not None:
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(match)
                assert match is not None
                self.assertTrue(Path(match.image or "").is_file())
                self.assertTrue(Path(match.crop or "").is_file())
                self.assertTrue((Path(folder) / "results.jsonl").is_file())
                self.assertTrue(any(view.matched for view in service.get_tiles()))
                self.assertEqual(service.get_frame("demo-1").shape, (360, 640, 3))
                machine_status = service.get_status()
                self.assertTrue(machine_status["running"])
                self.assertNotIn("url", str(machine_status).lower())
                self.assertTrue(service.history_gallery())
                self.assertIn("**Kamera online:** 2/2", service.status_summary())
            finally:
                service.stop()

        self.assertFalse(service.running)

    def test_query_stop_keeps_service_running(self):
        with tempfile.TemporaryDirectory() as folder:
            service = SearchService.demo(
                FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=folder
            )
            service.start()
            try:
                service.set_query("orang membawa tas")
                service.stop_query()
                self.assertTrue(service.running)
                self.assertIn("tidak ada query aktif", service.status_summary())
            finally:
                service.stop()

    def test_continuously_visible_match_refreshes_hold_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            service = SearchService.demo(
                FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=folder
            )
            service.settings.match_hold_seconds = 0.35
            service.start()
            try:
                service.set_query("orang membawa laptop")
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not any(
                    event.kind == "match" for event in service.get_events()
                ):
                    time.sleep(0.05)
                self.assertTrue(any(event.kind == "match" for event in service.get_events()))
                time.sleep(1.0)
                self.assertTrue(service.get_tiles()[0].matched)
                self.assertEqual(
                    sum(event.kind == "match" for event in service.get_events()),
                    1,
                    "same track must not emit duplicate alerts",
                )
            finally:
                service.stop()

    def test_late_query_parser_result_cannot_mutate_stopped_service(self):
        class BlockingInterpreter:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def interpret(self, raw, generation):
                self.started.set()
                self.release.wait(2.0)
                return Query(raw, "person", ("is visible",), generation)

        with tempfile.TemporaryDirectory() as folder:
            interpreter = BlockingInterpreter()
            service = SearchService.demo(
                interpreter, FakeVerifier(), camera_count=1, output_dir=folder
            )
            service.start()
            service.set_query("orang")
            self.assertTrue(interpreter.started.wait(1.0))
            service.stop(timeout=0.05)
            stopped_event_id = max(event.id for event in service.get_events())
            interpreter.release.set()
            time.sleep(0.1)

            late_events = service.get_events(stopped_event_id)
            self.assertFalse(any(event.kind == "query_ready" for event in late_events))
            self.assertIn("tidak ada query aktif", service.status_summary())
            with self.assertRaises(RuntimeError):
                service.start()

    def test_failed_replacement_does_not_leave_old_query_active(self):
        class FailsSecondQuery(FakeQueryInterpreter):
            def interpret(self, raw, generation):
                if raw == "bad replacement":
                    raise QueryUnderstandingError("simulated outage")
                return super().interpret(raw, generation)

        with tempfile.TemporaryDirectory() as folder:
            service = SearchService.demo(
                FailsSecondQuery(), FakeVerifier(), camera_count=1, output_dir=folder
            )
            service.start()
            try:
                first_generation = service.set_query("orang membawa tas")
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    event.kind == "query_ready" and event.query_generation == first_generation
                    for event in service.get_events()
                ):
                    time.sleep(0.02)
                self.assertIn("orang membawa tas", service.status_summary())

                second_generation = service.set_query("bad replacement")
                self.assertIn("tidak ada query aktif", service.status_summary())
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    event.kind == "query_error" and event.query_generation == second_generation
                    for event in service.get_events()
                ):
                    time.sleep(0.02)
                self.assertIn("tidak ada query aktif", service.status_summary())
            finally:
                service.stop()

    def test_slow_alert_write_cannot_publish_stale_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            service = SearchService.demo(
                FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=folder
            )
            staging_started = threading.Event()
            release_write = threading.Event()
            original_write = service._write_match_files

            def blocked_write(job, result):
                staging_started.set()
                release_write.wait(2.0)
                return original_write(job, result)

            service._write_match_files = blocked_write
            service.start()
            try:
                old_generation = service.set_query("orang membawa laptop")
                self.assertTrue(staging_started.wait(3.0))
                started = time.monotonic()
                service.set_query("query replacement")
                self.assertLess(time.monotonic() - started, 0.25)
                service.stop_query()
                release_write.set()
                time.sleep(0.2)

                self.assertFalse(
                    any(
                        event.kind == "match" and event.query_generation == old_generation
                        for event in service.get_events()
                    )
                )
                self.assertFalse((Path(folder) / "results.jsonl").exists())
                self.assertFalse(list(Path(folder).rglob("*.jpg")))
            finally:
                release_write.set()
                service.stop()

    def test_late_verifier_error_is_not_emitted_after_stop(self):
        class BlockingVerifier:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def verify(self, query, crop, threshold):
                self.started.set()
                self.release.wait(2.0)
                raise RuntimeError("late verifier failure")

        with tempfile.TemporaryDirectory() as folder:
            verifier = BlockingVerifier()
            service = SearchService.demo(
                FakeQueryInterpreter(), verifier, camera_count=1, output_dir=folder
            )
            service.start()
            service.set_query("orang membawa laptop")
            self.assertTrue(verifier.started.wait(3.0))
            service.stop(timeout=0.05)
            stopped_event_id = max(event.id for event in service.get_events())
            verifier.release.set()
            time.sleep(0.1)
            self.assertFalse(
                any(event.kind == "verifier_error" for event in service.get_events(stopped_event_id))
            )

    def test_detector_finishing_after_stop_cannot_repopulate_tracks(self):
        class BlockingDetector:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def track(self, camera_id, frame, query, confidence):
                self.started.set()
                self.release.wait(2.0)
                return [Detection(1, (100.0, 50.0, 240.0, 330.0), 0.9)]

            def reset(self):
                return None

        with tempfile.TemporaryDirectory() as folder:
            detector = BlockingDetector()
            service = SearchService.demo(
                FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=folder
            )
            service.detector = detector
            service.start()
            service.set_query("orang")
            self.assertTrue(detector.started.wait(3.0))
            with self.assertLogs("src.service.search", level="WARNING"):
                service.stop(timeout=0.05)
            stopped_event_id = max(event.id for event in service.get_events())
            detector.release.set()
            time.sleep(0.1)

            self.assertFalse(service._tracks)
            self.assertFalse(any(event.kind == "match" for event in service.get_events(stopped_event_id)))


class AppTests(unittest.TestCase):
    def test_dashboard_builds_without_starting_service(self):
        with tempfile.TemporaryDirectory() as folder:
            args = replace(
                load_config(),
                demo=True,
                demo_cameras=2,
                output=folder,
                auth_user="operator",
                auth_password="a-strong-password",
            )
            service = build_service(args)
            # Gradio 6.33 creates short-lived asyncio validators while building
            # components; collect them inside a narrow warning scope.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResourceWarning)
                dashboard = create_app(service)
                config = dashboard.get_config_file()
                dashboard.close()
                del dashboard
                gc.collect()

        self.assertFalse(service.running)
        self.assertGreater(len(config["components"]), 10)
        self.assertTrue(any(component["type"] == "chatbot" for component in config["components"]))

    @patch.dict(os.environ, {}, clear=True)
    def test_authentication_is_required_and_rejects_example_password(self):
        with self.assertRaises(CameraConfigError):
            _auth(replace(load_config(), auth_user=None, auth_password=None))
        with self.assertRaises(CameraConfigError):
            _auth(replace(load_config(), auth_user="operator", auth_password="replace-with-password"))

    @patch.dict(os.environ, {"DASHBOARD_USER": "env-user", "DASHBOARD_PASSWORD": "env-password"})
    def test_environment_credentials_override_yaml(self):
        config = replace(load_config(), auth_user="yaml-user", auth_password="yaml-password")
        self.assertEqual(_auth(config), ("env-user", "env-password"))


if __name__ == "__main__":
    unittest.main()
