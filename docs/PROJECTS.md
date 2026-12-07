# Project Breakdown — CCTV Chat Search

This document explains what `app.py` does, then traces every local file it
actually uses and explains only those files. Unused work-in-progress modules
(such as `src/domain/*`) are intentionally left out.

> Results are a **candidate for human review**, not final evidence.

---

## 1. Purpose in one sentence

`app.py` is an **authenticated Gradio web dashboard** that lets an operator type a
free-text description ("look for someone in a dark green shirt"), then runs a
single shared background **search service** that captures many CCTV (RTSP)
streams, detects + tracks objects with YOLO + ByteTrack, verifies clothing/object
attributes with a vision-language model (Ollama), and streams live frames, match
alerts, history, and health back to the browser.

One `SearchService` is shared by all browser sessions; the UI only sends commands
and reads snapshots.

---

## 2. File map (only files used by `app.py`)

```
app.py                      UI, CLI args, auth, process lifecycle
├── cctv_search.py          (config loading + camera capture)  <-- NOTE: see warning below
│     ├── load_cameras()    parse cameras.json, expand ${ENV} placeholders
│     ├── load_env_file()   load credentials.env into os.environ
│     ├── CameraCfg         per-camera config dataclass
│     ├── CameraStream      thread: RTSP -> latest frame (Snapshot)
│     ├── Snapshot          seq + timestamp + frame
│     └── pick_device()     choose cpu/cuda for YOLO
└── core/
    ├── query.py            free text  -> Query(target, attributes)
    ├── verifier.py         crop image -> Verdict(true/false/unknown) + score
    └── service.py          all threads, queues, state, storage, rendering
```

Supporting data / config read at runtime:

- `cameras.json` — camera list with `${ENV}` placeholders.
- `credentials.env` (default `--env-file`) — secrets for `cameras.json` and login.
- `captures_vlm/` (default `--output`) — written alert images + `results.jsonl`.

> **⚠ Important:** `cctv_search.py` is imported by `app.py` **and**
> `core/service.py`, but it is **not present in the current working tree**
> (it was deleted in commit `85b693f`, while the README/tests still reference
> it). Running `app.py` today fails with `ModuleNotFoundError: cctv_search`.
> The descriptions below are based on the module's previous version
> (`git show 85b693f^:cctv_search.py`). To make the app runnable, either restore
> that file or migrate its `CameraCfg`, `CameraStream`, `Snapshot`,
> `pick_device`, `load_cameras`, and `load_env_file` into `core/`.

---

## 3. `app.py` — the entry point

### 3.1 Startup sequence (`main` → `build_service` → `create_app`)

1. **`parse_args`** reads CLI flags (`--demo`, `--cameras`, `--ollama`, `--vlm`,
   `--det-conf`, `--port`, `--auth-user`, `--auth-password`, …).
2. **`_load_runtime_environment`** loads `--env-file` (default `credentials.env`)
   via `load_env_file`, so `${CCTV_USER}` etc. in `cameras.json` resolve.
3. **`_auth`** enforces login: user/password from flags or `DASHBOARD_USER` /
   `DASHBOARD_PASSWORD`; password must be ≥12 chars and not the sample value.
4. **`build_service`** constructs the `SearchService`:
   - `--demo` → `SearchService.demo(FakeQueryInterpreter, FakeVerifier, ...)`
     with synthetic cameras (no RTSP/YOLO/Ollama needed).
   - otherwise → `load_cameras` + `OllamaQueryInterpreter` + `OllamaVerifier` +
     `UltralyticsByteTrackDetector`.
5. **`create_app`** builds the Gradio UI (no threads/ports yet).
6. **`service.start()`** launches capture + engine + VLM threads.
7. **`dashboard.queue(...).launch(...)`** serves the UI with auth; `finally`
   calls **`service.stop()`** on shutdown.

### 3.2 The UI (`create_app`)

| Area | What it shows | Service call |
|------|---------------|--------------|
| Runtime settings accordion | 4 sliders/checkbox | `update_settings()` |
| Status markdown | query, online count, matches, queue, thresholds | `status_summary()` |
| Chat panel | text query, `stop`/`berhenti`, `status` commands | `set_query()`, `stop_query()` |
| Camera grid | up to N tiles (3 per row) | `get_tiles()` |
| Spotlight tab | one large camera view + verdict table | `spotlight()` |
| History tab | gallery of saved alerts + verdicts | `history_gallery()`, `latest_verdict_rows()` |
| Health tab | per-camera connection table | `health_rows()` |

**How updates reach the browser:** a hidden `gr.Timer(1.0)` fires `refresh()`
**once per second**. Instead of the server pushing, the UI **pulls** from the
service using an `event_cursor` (a `gr.State`). `refresh()`:

1. `get_events(cursor)` → new `SearchEvent`s since last tick; appends chat
   messages (alerts prefixed `[ALERT]`), advances cursor.
2. `get_tiles(include_all=show_all)` → frames + labels for each camera tile.
3. `spotlight()`, `history_gallery()`, `latest_verdict_rows()`, `health_rows()`
   → other tabs.
4. Returns all outputs; a non-blocking `refresh_lock` skips a tick if the
   previous one is still running.

---

## 4. `cctv_search.py` — camera configuration & capture

Traced because `app.py` imports `CameraConfigError, load_cameras, load_env_file`
and `core/service.py` imports `CameraCfg, CameraStream, Snapshot, pick_device`.

- **`load_env_file` / `expand_env_strict`** — read `.env`-style files and expand
  `${VAR}` in camera URLs; missing variables raise `CameraConfigError`.
- **`load_cameras(path, default_fps)`** — parse `cameras.json` (`defaults` +
  `cameras[]`), skip disabled cameras, return `list[CameraCfg]`.
- **`CameraCfg`** — frozen dataclass: `id`, `name`, `url`, `process_fps`.
- **`CameraStream(threading.Thread)`** — one daemon thread per camera. Opens the
  RTSP stream (TCP transport), reconnects on failure, keeps only the **latest**
  frame as a `Snapshot(seq, ts, frame)`. Exposes `online`, `reconnects`,
  `last_error`, `snapshot()`, and `set_process_fps()`. Video `.mp4` URLs are
  looped.
- **`Snapshot`** — the immutable hand-off object from capture thread to engine.
- **`pick_device(arg)`** — resolves `auto` → `cuda`/`cpu` for Ultralytics.

---

## 5. `core/query.py` — free text → structured query

Turns a sentence into a `Query(raw, target, attributes, generation)`.

- **`Query`** — target is a COCO class (`person`, `car`, …) from `COCO_IDS`;
  `attributes` are short English visual statements ("is wearing dark green
  clothing"). `describe()` produces the confirmation chat message.
- **`OllamaQueryInterpreter`** — sends a prompt to Ollama `/api/chat` using a
  **JSON schema** (`PARSE_SCHEMA`) so the model returns `{target, attributes}`.
  Validates target ∈ COCO set and 1–12 attributes; raises
  `QueryUnderstandingError` on any failure.
- **`FakeQueryInterpreter`** — deterministic keyword/color parser for demo mode
  (Indonesian colors → English, bags, laptops, etc.).
- **`ollama_chat(...)`** — thin `urllib` JSON POST helper shared with the
  verifier; sets `temperature=0`.

---

## 6. `core/verifier.py` — does the crop match the attributes?

- **`Verdict`** — one attribute → `true` / `false` / `unknown` (+ reason).
- **`decide(verdicts, threshold)`** — the matching rule:
  - `score = true_count / total` (unknown counts in the denominator),
  - **matched** only if `false_count == 0` **and** `score >= threshold`.
- **`OllamaVerifier`** — JPEG-encodes the crop, sends it + statements to Ollama
  with `VERIFY_SCHEMA`, parses per-attribute answers, then calls `decide`.
- **`FakeVerifier`** — returns all-`true` (or a chosen verdict) for demo/tests.

---

## 7. `core/service.py` — the engine (most of the work)

`SearchService` owns camera capture, detection/tracking, VLM verification,
rendering, event history, and disk storage. The UI never calls these threads
directly; it only enqueues commands and reads snapshots.

### 7.1 Key data structures

- **`ServiceSettings`** — thresholds, `cycle_hz`, crop/min-box, retries,
  `match_hold_seconds`, `queue_size`, `retention_days`. `validate()` guards ranges.
- **`TrackState`** — per `(camera_id, track_id)`: frame count, best-quality crop,
  attempts, `matched_until`, verdicts, `event_emitted`.
- **`SearchEvent`** — append-only UI event (`query_ready`, `match`,
  `query_error`, `verifier_error`, `storage_error`, …).
- **`CameraView`** — a snapshot of one camera tile for the UI.
- **`Detection`**, **`VerificationJob`** — inter-thread payloads.

### 7.2 Three background threads (+ N capture threads from `CameraStream`)

| Thread | Loop | Responsibility |
|--------|------|----------------|
| `query-interpreter` | `_query_loop` | Take latest queued query, call interpreter, publish `Query` or `query_error`, reset detector/tracks. |
| `search-engine` | `_engine_loop` | Per camera: read newest snapshot → `detector.track` → `_process_detections` → enqueue verification jobs → `_render` overlay → store frame. Throttled to `cycle_hz`. |
| `vlm-verifier` | `_verification_loop` | Take `VerificationJob`, call `verifier.verify`, apply result via `_apply_verification`, save files + emit `match`. |

A `_generation` counter is the **cancellation token**: a new query or stop bumps
it, so in-flight jobs/events from the old query are discarded.

### 7.3 Detection → verification → match pipeline

1. `_process_detections` filters boxes (`min_box_height`), crops with padding,
   scores crop quality (sharpness × area), and keeps the best crop per track.
2. It waits until a track has `min_track_frames` frames and respects
   `max_attempts` / `retry_gap_seconds`, then pushes a `VerificationJob` into the
   bounded `_jobs` queue (`queue_size`).
3. `_apply_verification` stores score/verdicts; on a first match it sets the
   `match_hold_seconds` window, writes annotated JPG + crop + `results.jsonl`
   (`_write_match_files`, `_append_result`), and emits a `match` event. Once
   emitted, later frames refresh the hold window **without duplicate alerts**.

### 7.4 Read side (what `app.py` calls)

- `get_events(after_id)` — events via cursor (chat/alerts).
- `get_tiles(include_all)` — RGB frames + status, **matched cameras sorted first**.
- `spotlight(id)`, `history_gallery()`, `latest_verdict_rows()`,
  `health_rows()`, `status_summary()`.
- `set_query` / `stop_query` / `update_settings` — command side.

### 7.5 Storage & housekeeping

- Alerts saved to `captures_vlm/YYYYMMDD/<camera_id>/*.jpg`; metadata appended to
  `captures_vlm/results.jsonl`.
- `_load_history()` reloads past matches on startup.
- `cleanup_retention()` deletes alert folders and history rows older than
  `retention_days` (default 14), run periodically from the engine loop.
- `_cleanup_tracks()` drops tracks unseen for `track_ttl_seconds`.

### 7.6 Demo vs production wiring

- `SearchService.demo(...)` swaps in `SyntheticCameraStream` + `FakeDetector`
  (moving colored rectangle) so the whole pipeline runs without devices.
- `UltralyticsByteTrackDetector` lazily loads one YOLO model **per camera** so
  ByteTrack IDs don't mix across cameras; only the `query.target` COCO class is
  tracked.

---

## 8. End-to-end flow diagram

```mermaid
flowchart TD
    subgraph Browser["Browser (operator)"]
        UI["Gradio dashboard<br/>camera grid · chat · spotlight · history · health"]
    end

    subgraph App["app.py — process lifecycle"]
        ARGS["parse_args"]
        ENV["_load_runtime_environment<br/>(load_env_file)"]
        AUTH["_auth<br/>(DASHBOARD_USER/PASSWORD)"]
        BUILD["build_service"]
        CREATE["create_app (UI wiring)"]
        LAUNCH["dashboard.launch()"]
    end

    subgraph Config["cctv_search.py + cameras.json + credentials.env"]
        LOADCAM["load_cameras<br/>${ENV} expansion"]
        CCFG["list[CameraCfg]"]
    end

    subgraph Service["core/service.py — SearchService (background)"]
        CMD["command queue"]
        QL["query-interpreter thread<br/>_query_loop"]
        EL["search-engine thread<br/>_engine_loop"]
        VL["vlm-verifier thread<br/>_verification_loop"]
        STATE["shared state<br/>_query · _tracks · _camera_state · _events"]
        STORE["captures_vlm/<br/>JPG + results.jsonl"]
        RET["cleanup_retention"]
    end

    subgraph Adapters["core/query.py + core/verifier.py + models"]
        QI["QueryInterpreter<br/>Ollama / Fake"]
        DET["UltralyticsByteTrackDetector<br/>or FakeDetector"]
        VER["Verifier<br/>Ollama / Fake"]
    end

    subgraph Cameras["CameraStream threads (1 per camera)"]
        CS["RTSP / synthetic / mp4<br/>latest Snapshot"]
    end

    OLLAMA[("Ollama<br/>/api/chat (VLM)")]

    ARGS --> ENV --> AUTH --> BUILD --> CREATE --> LAUNCH
    ENV --> LOADCAM
    BUILD -->|"--demo"| Service
    BUILD -->|"real"| LOADCAM --> CCFG --> Service
    LAUNCH --> UI
    UI -->|"send / stop / settings"| CMD
    CMD --> QL
    QL --> QI --> OLLAMA
    QL -->|"Query"| STATE
    CS -->|"Snapshot"| EL
    EL --> DET
    EL -->|"VerificationJob"| VL
    VL --> VER --> OLLAMA
    VL -->|"match"| STATE
    EL -->|"rendered frames"| STATE
    VL --> STORE
    EL --> RET
    STATE -->|"get_events / get_tiles / spotlight..."| UI
```

### Per-tick sequence (steady state)

```mermaid
sequenceDiagram
    participant B as Browser
    participant T as gr.Timer (1s)
    participant S as SearchService
    participant E as engine thread
    participant C as CameraStream
    participant V as verifier thread

    C->>E: latest Snapshot
    E->>E: detector.track (YOLO+ByteTrack)
    E->>V: VerificationJob (best crop)
    E->>S: render overlay -> camera_state.frame
    V->>S: verify -> match event / files
    T->>S: get_events(cursor) + get_tiles() + ...
    S-->>T: events, frames, verdicts, history, health
    T-->>B: update tiles, chat, tabs (no server push)
```

---

## 9. Reading order for a new contributor

1. `app.py` §3.1 startup, then `create_app`/`refresh` to see the UI contract.
2. `core/service.py` §7.2–7.3 — the three threads and the match rule.
3. `core/query.py` and `core/verifier.py` — the two Ollama adapters.
4. `cctv_search.py` — camera config + capture (and restore/migrate it, see §2).
5. Run `python app.py --demo --auth-user u --auth-password '<12+ chars>'` to see
   the whole pipeline without hardware.
