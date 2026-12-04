from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from cctv_search import (
    CameraCfg,
    CameraConfigError,
    CameraStream,
    expand_env_strict,
    load_cameras,
    load_env_file,
    mask_url,
)


class CameraConfigTests(unittest.TestCase):
    def write_json(self, folder: str, payload: dict) -> Path:
        path = Path(folder) / "cameras.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_load_cameras_expands_environment_and_skips_disabled(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_json(
                folder,
                {
                    "defaults": {"process_fps": 3},
                    "cameras": [
                        {
                            "id": "lobby",
                            "name": "Lobby",
                            "url": "rtsp://${CCTV_USER}:${CCTV_PASS}@camera/stream",
                        },
                        {"id": "off", "url": "ignored", "enabled": False},
                    ],
                },
            )
            cameras = load_cameras(
                path,
                environ={"CCTV_USER": "operator", "CCTV_PASS": "p%40ss"},
            )

        self.assertEqual(len(cameras), 1)
        self.assertEqual(cameras[0].id, "lobby")
        self.assertEqual(cameras[0].url, "rtsp://operator:p%40ss@camera/stream")
        self.assertEqual(cameras[0].process_fps, 3.0)

    def test_missing_environment_is_rejected_without_leaking_url(self):
        with self.assertRaisesRegex(CameraConfigError, "CCTV_PASS") as caught:
            expand_env_strict("rtsp://${CCTV_USER}:${CCTV_PASS}@camera", {"CCTV_USER": "operator"})
        self.assertNotIn("rtsp://", str(caught.exception))

        with self.assertRaisesRegex(CameraConfigError, "CCTV_PASS"):
            expand_env_strict("rtsp://${CCTV_PASS}@camera", {"CCTV_PASS": ""})

    def test_duplicate_and_empty_camera_lists_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            duplicate = self.write_json(
                folder,
                {
                    "cameras": [
                        {"id": "same", "url": "a.mp4"},
                        {"id": "same", "url": "b.mp4"},
                    ]
                },
            )
            with self.assertRaisesRegex(CameraConfigError, "duplikat"):
                load_cameras(duplicate, environ={})

            empty = self.write_json(
                folder,
                {"cameras": [{"id": "off", "url": "x", "enabled": False}]},
            )
            with self.assertRaisesRegex(CameraConfigError, "Tidak ada kamera aktif"):
                load_cameras(empty, environ={})

    def test_camera_id_cannot_escape_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_json(
                folder,
                {"cameras": [{"id": "../../outside", "url": "clip.mp4"}]},
            )
            with self.assertRaisesRegex(CameraConfigError, "ID kamera tidak aman"):
                load_cameras(path, environ={})

    def test_dotenv_quotes_comments_and_existing_environment_wins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "credentials.env"
            path.write_text(
                "# secrets\nexport CCTV_USER=admin\nCCTV_PASS='Nu$4 p4l4' # comment\n",
                encoding="utf-8",
            )
            os.chmod(path, 0o600)
            target = {"CCTV_USER": "already-set"}
            loaded = load_env_file(path, environ=target)

        self.assertEqual(target["CCTV_USER"], "already-set")
        self.assertEqual(target["CCTV_PASS"], "Nu$4 p4l4")
        self.assertEqual(loaded["CCTV_USER"], "already-set")

    @unittest.skipUnless(os.name == "posix", "permission bits are POSIX-specific")
    def test_dotenv_with_loose_permissions_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "credentials.env"
            path.write_text("CCTV_PASS=secret\n", encoding="utf-8")
            os.chmod(path, 0o644)
            with self.assertRaisesRegex(PermissionError, "chmod 600"):
                load_env_file(path, environ={})

    def test_mask_url_hides_password(self):
        masked = mask_url("rtsp://admin:Nu%244p%40ss@192.0.2.1/stream")
        self.assertEqual(masked, "rtsp://admin:***@192.0.2.1/stream")
        self.assertNotIn("Nu", masked)


class FakeCapture:
    def __init__(self):
        self.frames = [
            np.full((8, 8, 3), 10, dtype=np.uint8),
            np.full((8, 8, 3), 20, dtype=np.uint8),
        ]
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES and value == 0:
            self.index = 0
            return True
        return False

    def release(self):
        self.released = True


class FakeFileStream(CameraStream):
    def __init__(self, cfg, stop_event, capture):
        self.capture = capture
        super().__init__(cfg, stop_event)

    def _open(self, local_path=None):
        return self.capture


class CameraStreamTests(unittest.TestCase):
    def test_local_file_loops_and_publishes_latest_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "clip.mp4"
            video.touch()
            stop = threading.Event()
            capture = FakeCapture()
            stream = FakeFileStream(
                CameraCfg("demo", "Demo", str(video), 100.0),
                stop,
                capture,
            )
            stream.start()
            deadline = time.monotonic() + 1.0
            snapshot = None
            while time.monotonic() < deadline:
                snapshot = stream.snapshot()
                if snapshot and snapshot.seq >= 3:
                    break
                time.sleep(0.01)
            stop.set()
            stream.join(timeout=1.0)

        self.assertIsNotNone(snapshot)
        self.assertGreaterEqual(snapshot.seq, 3)
        self.assertGreaterEqual(stream.loops, 1)
        self.assertTrue(capture.released)
        self.assertFalse(stream.is_alive())

    def test_process_fps_is_runtime_adjustable(self):
        stream = CameraStream(
            CameraCfg("demo", "Demo", "rtsp://camera", 2.0),
            threading.Event(),
        )
        stream.set_process_fps(7.5)
        self.assertEqual(stream.process_fps, 7.5)
        with self.assertRaises(ValueError):
            stream.set_process_fps(0)


if __name__ == "__main__":
    unittest.main()
