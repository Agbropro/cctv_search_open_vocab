# CCTV Chat Search architecture

`app.py` reads `config/config.yaml`, loads the optional private env file,
validates dashboard credentials, and starts one service shared by all browser
sessions. `src/delivery/bootstrap.py` selects the adapters. The Gradio dashboard
submits commands and polls snapshots and events.

| Path | Responsibility |
| --- | --- |
| `src/domain/` | Query, detection, camera and event models, COCO mapping, and the match decision |
| `src/ports/` | Interfaces for cameras, detectors, query interpreters, and verifiers |
| `src/adapter/camera_config.py` | Read private env files and expand camera URL placeholders |
| `src/adapter/camera.py` | RTSP capture and synthetic demo frames |
| `src/adapter/detector.py` | YOLO and per-camera ByteTrack state |
| `src/adapter/ollama_query.py`, `src/adapter/ollama_verifier.py` | Query interpretation and visual attribute verification |
| `src/service/search.py` | Worker lifecycle, tracking, verification queues, overlays, events, and history |
| `src/delivery/gradio/dashboard.py` | Chat, live camera grid, gallery, and camera health |

Each camera has a capture thread that keeps its latest frame. Three workers
interpret commands, process frames and track objects, and verify crops.
Replacement queries and stop commands advance a generation counter so
completed work from an earlier query cannot publish stale results. The
active query is shared across browser sessions.

The detector filters candidate objects by class and confidence. The verifier
checks requested attributes against a crop. Any false attribute rejects the
candidate. Unknown attributes remain in the denominator when the score is
compared with the configured threshold. Match events produce history entries
and captured images under the configured output directory.

For setup and configuration, see the [README](../README.md).
