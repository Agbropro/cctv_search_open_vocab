import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from src.adapter.camera import SyntheticCameraStream
from src.adapter.detector import FakeDetector
from src.adapter.fake_query import FakeQueryInterpreter
from src.adapter.fake_verifier import FakeVerifier
from src.domain.models import CameraCfg, ServiceSettings
from src.service import SearchService


class RetentionTests(unittest.TestCase):
    def test_retention_cleanup_deletes_old_folders_and_prunes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            now = datetime(2026, 12, 4, 12, 0, 0)
            old_date = (now - timedelta(days=20)).strftime("%Y%m%d")
            recent_date = (now - timedelta(days=2)).strftime("%Y%m%d")

            old_dir = out / old_date / "cam-1"
            recent_dir = out / recent_date / "cam-1"
            old_dir.mkdir(parents=True)
            recent_dir.mkdir(parents=True)
            (old_dir / "old.jpg").write_bytes(b"old")
            (recent_dir / "recent.jpg").write_bytes(b"recent")

            old_record = {"time": (now - timedelta(days=20)).isoformat(), "camera_id": "cam-1"}
            recent_record = {"time": (now - timedelta(days=2)).isoformat(), "camera_id": "cam-1"}
            (out / "results.jsonl").write_text(
                json.dumps(old_record) + "\n" + json.dumps(recent_record) + "\n",
                encoding="utf-8",
            )

            service = SearchService.demo(FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=out)
            service.settings.retention_days = 14
            removed = service.cleanup_retention(now=now)

            self.assertEqual(removed, 2)
            self.assertFalse((out / old_date).exists())
            self.assertTrue((out / recent_date / "cam-1" / "recent.jpg").exists())
            remaining_lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(remaining_lines), 1)
            self.assertEqual(json.loads(remaining_lines[0])["time"], recent_record["time"])

    def test_retention_zero_disables_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            old_dir = out / "20200101" / "cam-1"
            old_dir.mkdir(parents=True)
            (old_dir / "old.jpg").write_bytes(b"old")

            service = SearchService.demo(FakeQueryInterpreter(), FakeVerifier(), camera_count=1, output_dir=out)
            service.settings.retention_days = 0
            removed = service.cleanup_retention()

            self.assertEqual(removed, 0)
            self.assertTrue(old_dir.exists())


class SoakTests(unittest.TestCase):
    def test_soak_7_cameras_query_churn_and_bounded_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cameras = [
                CameraCfg(f"soak-{i}", f"Soak Cam {i}", f"synthetic://{i}", 15.0)
                for i in range(1, 8)
            ]
            settings = ServiceSettings(
                cycle_hz=20.0,
                min_box_height=40,
                min_track_frames=2,
                retry_gap_seconds=0.1,
                track_ttl_seconds=1.0,
                queue_size=8,
            )
            service = SearchService(
                cameras,
                FakeQueryInterpreter(),
                FakeVerifier(),
                FakeDetector(),
                output_dir=tmp,
                stream_factory=SyntheticCameraStream,
                settings=settings,
            )
            service.start()
            try:
                queries = [
                    "orang berbaju hijau membawa laptop",
                    "orang memakai helm putih",
                    "orang membawa tas ransel hitam",
                ]
                for idx, query in enumerate(queries):
                    service.set_query(query)
                    deadline = time.monotonic() + 0.5
                    while time.monotonic() < deadline:
                        tiles = service.get_tiles()
                        status = service.get_status()
                        self.assertEqual(len(tiles), 7)
                        self.assertLessEqual(int(status["queue_depth"]), settings.queue_size)
                        _ = service.pop_events()
                        _ = service.health_rows()
                        time.sleep(0.05)
                    if idx % 2 == 1:
                        service.stop_query()
                        time.sleep(0.1)

                with service._lock:
                    self.assertLessEqual(len(service._events), service._events.maxlen or 200)
                    self.assertLessEqual(len(service._history), service._history.maxlen or 200)
                    self.assertLessEqual(len(service._tracks), 50)
            finally:
                service.stop(timeout=5.0)
            self.assertFalse(service.running)


if __name__ == "__main__":
    unittest.main()
