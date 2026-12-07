# HANDOFF — CCTV Chat Search

Local CCTV search dashboard. Operator types free text ("orang berbaju hijau tua"),
a shared background service captures RTSP streams, detects+tracks (YOLO+ByteTrack),
verifies attributes with a local Ollama VLM, and shows live tiles, match alerts,
history, and health in a Gradio UI.

> Results are candidates for human review, not final evidence.

---

## Architecture (hexagonal)

```
app.py                      entry point: loads config/config.yaml, auth, lifecycle
config/config.yaml          all runtime settings + auth (single source of truth)
src/
  domain/                   framework-free entities + rules (NO numpy/cv2 imports)
    models.py               Query, Verdict, VerificationResult(+decide), Detection,
                            ServiceSettings, SearchEvent, TrackState, VerificationJob,
                            CameraView, CameraRuntime, QueryCommand, CameraCfg,
                            Snapshot, CameraConfigError; decide = VerificationResult.decide
    enums.py                COCO_IDS (IntEnum), Target (StrEnum, .coco_id), COCO_CONTEXT_MAP
    constants.py            COCO_CONTEXT_KEYWORDS, COLO_MAPPING
  ports/                    ABC + @abstractmethod interfaces
    query.py                QueryInterpreter, QueryError
    verifier.py             Verifier, VerificationError
    detector.py             Detector
    camera.py               CameraStream
  adapter/                  concrete implementations of ports
    ollama_client.py        shared ollama_chat() HTTP helper
    ollama_query.py         OllamaQueryInterpreter, PARSE_SCHEMA
    fake_query.py           FakeQueryInterpreter
    ollama_verifier.py      OllamaVerifier, VERIFY_SCHEMA
    fake_verifier.py        FakeVerifier
    detector.py             UltralyticsByteTrackDetector, FakeDetector, pick_device
    camera.py               RtspCameraStream, SyntheticCameraStream
    camera_config.py        load_cameras, load_env_file, expand_env_strict, mask_url
  service/
    search.py               SearchService (the use case; 3 worker threads + capture)
  delivery/
    bootstrap.py            build_service(config) — composition root
    gradio/dashboard.py     create_app(service), launch(...) — Gradio delivery
```

Import convention: always root-relative (`from src.domain.models import ...`).
`core/` and `cctv_search.py` were **deleted** — no imports of them remain.

---

## Runtime model

- One `SearchService` shared by all browser sessions. UI only enqueues commands
  and reads snapshots; a `gr.Timer(1.0)` pulls via an event cursor (no server push).
- Threads: N capture threads (one per camera) + 3 workers
  (`query-interpreter`, `search-engine`, `vlm-verifier`) connected by queues.
  Threads exist to overlap blocking I/O (Ollama HTTP, RTSP grab), not CPU parallelism.
- `_generation` counter is the cancellation token: new query / stop bumps it and
  in-flight jobs from the old query are discarded.
- Match rule (`VerificationResult.decide`): any `false` fails; `score = true/total`
  must be `>= attr_threshold`; `unknown` counts in the denominator.

---

## How to run

Venv with deps: `/home/agbropro/code/personal/venv/llm-vision/.venv`
(Python 3.12, numpy/cv2/gradio/torch/ultralytics/yaml all present).

```bash
cp .env.example credentials.env   # fill CCTV creds; chmod 600 credentials.env
# ensure Ollama is running + model pulled: ollama pull qwen2.5vl:3b
PYTHONPATH=. /home/agbropro/code/personal/venv/llm-vision/.venv/bin/python app.py
```

No CLI flags anymore — everything comes from `config/config.yaml`. Auth is in
`auth.username` / `auth.password` there (env `DASHBOARD_USER`/`DASHBOARD_PASSWORD`
still work as fallback). Demo mode: set `app.demo: true` in config.yaml.

---

## Current state (verified)

- Full app imports and builds on the venv; Gradio UI builds (48 components).
- Headless demo E2E passes: start → set query → events `service_started`,
  `query_received`, `query_ready`, `match` → gallery populated → stop clean.
- Test suite: **22/25 pass, 3 fail** (all test-side drift, see below).

### The 3 failing tests (fix these first)

1. `test_cctv_search.test_missing_environment_is_rejected_without_leaking_url`
   expects regex `"CCTV_PASS"` in the error; current message is
   `"URL kamera memakai environment variable yang kosong/tidak ada"` (deliberately
   URL-free). Either loosen the test or include the missing var name **without**
   the URL.
2. `test_cctv_search.test_camera_id_cannot_escape_output_directory`
   expects `"ID kamera tidak aman"`; current message is
   `"ID kamera tidak boleh memuat path separator"`. Align wording.
3. `test_service_app.test_detector_finishing_after_stop_cannot_repopulate_tracks`
   asserts logs on logger `"core.service"`; module moved, logger is now
   `"src.service.search"`. Update the logger name in the test.

---

## Known gaps / leftovers (what's missing)

- **`credentials.env` does not exist** in the repo. Real-camera run fails with
  `CameraConfigError` until created (`.env.example` → `credentials.env`, chmod 600).
  Demo mode works without it.
- **`README.md` and `docs/PROJECTS.md` are stale** — still describe the old
  `core/` + `cctv_search.py` layout. Update to match this structure.
- **`agents/` dir was just created for this file.**
- **Detector thread justification is thin**: detection holds the GIL; the engine
  thread exists only so slow Ollama verification doesn't freeze the live grid.
  If verification ever becomes fast/async, fold engine+verifier into one loop.
- **`generation` lives inside the `Query` entity** — arguably application state,
  not domain. Kept for now because `SearchService` reads `query.generation` widely.
- **Pydantic is only used by `tests/test_model_json_schemas.py`**, not runtime.
  Consider moving to a dev/test requirements file.
- **`_open()`/RTSP reconnect** lives in `RtspCameraStream`; the old
  `.mp4`-loop behavior from the legacy script is **not** reimplemented (the tests
  that covered it were removed).
- **`config/config.yaml` contains a real-ish auth password** (`nusapala01`) and
  is likely committed. For anything exposed, move creds to `credentials.env`
  (env overrides config) and keep out of git.
- **No test runs the real Ollama/detector paths** (all use Fake adapters); field
  calibration (thresholds, VLM choice) still needs a real dataset.

---

## Conventions

- Lazy/simple wins (ponytail): no unrequested abstractions, fewest files.
- Domain must not import numpy/cv2 (use `TYPE_CHECKING` for `np.ndarray` hints).
- Ports are `ABC` + `@abstractmethod`; adapters subclass them.
- One-line docstrings on public classes/functions.
