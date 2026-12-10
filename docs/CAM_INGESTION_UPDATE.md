# Camera ingestion plan for a separate repository

This is a proposal for discussion and implementation in a new repo, such as
`cctv-camera-ingest`. Build the ingestion service there. Integrate it with
CCTV Chat Search after the relay works with one camera.

The first milestone is a smooth LAN preview that continues playing while
YOLO and Qwen are busy. Measure the load before deciding whether the relay
and inference should run on the same machine.

## Proposed architecture

```text
IP cameras ── RTSP ──► MediaMTX
                           ├── WebRTC ──► Browser live video
                           │
                           └── RTSP ──► OpenCV in CCTV Chat Search
                                          │
                                          ▼
                                  Latest frame per camera
                                          │
                                          ▼
                               YOLO + ByteTrack ──► Qwen verifies crops
                                          │
                                          ▼
                                  Match alert and snapshot
```

MediaMTX owns the upstream camera sessions. Each configured path pulls one
camera feed and makes it available to both consumers. The camera credentials
stay on the ingestion host. Python reads the relayed RTSP stream and still
decodes it for inference. The browser decodes the WebRTC video for display.
MediaMTX can relay a compatible encoded feed without re-encoding it.
[MediaMTX architecture](https://mediamtx.org/docs/features/architecture) ·
[RTSP camera sources](https://mediamtx.org/docs/publish/rtsp-cameras-and-servers)

In the current app, the dashboard pulls rendered snapshots about once per
second. Its engine processes cameras in one loop, and the Qwen verifier has
its own worker. The new preview can play independently of that engine.
YOLO and Qwen still use the inference machine's CPU/GPU. Avoid a queue of
decoded frames in the ingestion repo. The inference app already keeps the
latest frame per camera, so when inference falls behind, newer frames can
replace older ones. See the [capture adapter](../src/adapter/camera.py),
[inference loop](../src/service/search.py), and
[dashboard timer](../src/delivery/gradio/dashboard.py).

For v1, start with video only in the live player and keep bounding boxes on
alert snapshots. Live boxes can be added later as browser overlays. That
requires camera IDs, box coordinates, timestamps, and a way to align each
result with the video frame the browser is displaying. A box drawn from an
older inference result can be visibly off target.

## New repo deliverables

| Create or generate | Purpose |
| --- | --- |
| `README.md` | Explain local start, stop, logs, ports, camera setup, troubleshooting, and how to hand endpoints to the inference app. |
| `compose.yaml` | Run a pinned official MediaMTX image. Mount the private runtime config read-only and expose the listeners used by the pilot. |
| `mediamtx.example.yml` | Checked-in config with a single example path, safe placeholders, listener settings, and comments. Base it on the reference for the pinned release. |
| `mediamtx.local.yml` | Generated or copied from the example on the deployment host, then filled with the actual RTSP source and allowed readers. Keep it private and Git-ignored. |
| `.gitignore` | Exclude local configs, credentials, and any diagnostic capture files. |
| `docs/INTEGRATION.md` | Document stable camera IDs and paths, the RTSP and WebRTC address formats, and what each consumer needs to authenticate. Give the inference repo a source URL per camera. |
| `docs/PILOT_RESULTS.md` | Record codec, transport, placement, test results, baseline load, and any decisions before rollout. |

For one camera, copying the example to the private config and editing it is
enough. Add a small config generator only if maintaining the full camera
inventory by hand gets tedious. If needed, have it read a private inventory,
validate unique camera IDs, and emit the local YAML without printing source
URLs with credentials. Keep IDs stable so the dashboard and alerts can refer
to the same camera.

## Install and configure the pilot

1. Pick a host with network access to one camera and to your browser. Start
   on the same machine as CCTV Chat Search if that machine can reach both.
   This makes the first comparison easy. Use a separate host later if the
   measured relay traffic or CPU load warrants it.
2. Use the official MediaMTX Docker image and Docker Compose if Docker is
   already available. Otherwise, the official standalone Linux binary is
   enough for the pilot. Use one method, pin a tested release, and use the
   config reference from that release. Install FFmpeg tools for `ffprobe`
   if they are unavailable. Python, YOLO, and Ollama stay in the inference
   environment. [MediaMTX installation](https://mediamtx.org/docs/kickoff/install) ·
   [Configuration reference](https://mediamtx.org/docs/references/configuration-file)
3. Give one camera a stable path, for example `cam-lobby`. Put its actual
   RTSP URL in the private config. Start with its H.264 substream if it
   preserves enough detail for the target attributes. Verify codec,
   resolution, and frame rate on the relay using `ffprobe`. Check WebRTC in
   the actual browser. H.265 support varies, and H.264 B-frames can block
   playback. Prefer adjusting the camera encoder before adding a
   transcoder. Keep the pilot video-only if audio is unnecessary.
   [WebRTC codecs](https://mediamtx.org/docs/features/webrtc-specific-features#codec-support-in-browsers) ·
   [Re-encoding](https://mediamtx.org/docs/features/remuxing-reencoding-compression)
4. Start with a persistent upstream pull for the pilot. Consider
   `sourceOnDemand` after testing reconnection. It only saves camera traffic
   when all readers disconnect, including the inference worker, and it adds
   startup time for the first reader.
5. Run on the intended LAN. Restrict the inference RTSP listener to its
   consumer or network, and allow preview access only to intended operators.
   Keep management endpoints private. Gradio login does not automatically
   authenticate a browser directly connected to MediaMTX. Verify access
   before embedding the player, especially if the dashboard and player use
   different origins or HTTPS. [MediaMTX authentication](https://mediamtx.org/docs/features/authentication)

## Consumer contract

Example addresses for a relay host named `ingest-host` using the default ports:

| Consumer | Address |
| --- | --- |
| Inference adapter | `rtsp://ingest-host:8554/cam-lobby` |
| Standalone browser player or initial iframe | `http://ingest-host:8889/cam-lobby` |
| Custom browser WebRTC client | `http://ingest-host:8889/cam-lobby/whep` |

These examples show the address format. Use the actual reachable LAN hostname,
and the authentication or HTTPS setup chosen for the deployment. The browser
must be able to reach both WebRTC signaling and the media transport. On a
typical LAN setup, that means TCP `8889` and UDP `8189`. For Docker or hosts
with multiple interfaces, confirm that the browser can reach the advertised
address. Add the accessible LAN hostname or IP to
`webrtcAdditionalHosts` as needed. The inference app can read RTSP over TCP,
which simplifies a bridged Docker setup.
[Browser playback](https://mediamtx.org/docs/read/web-browsers) ·
[WebRTC connectivity](https://mediamtx.org/docs/features/webrtc-specific-features)

The initial app integration is a local camera config pointing one existing
camera ID to the MediaMTX RTSP URL. Keep a copy of the direct camera config
for comparison and rollback. No new Python decoder or MediaMTX API client
is needed to test inference. Use the standalone WebRTC player first.
For dashboard integration, keep alerts, health, and history in Gradio, and
replace periodic image responses for live tiles with WebRTC players. Also
stop generating preview-only rendered frames for those tiles before measuring
the final load savings. Keep match snapshots for alerts and history.

## Verify before expanding

| Check | What to verify |
| --- | --- |
| Relay health | MediaMTX logs show the path is ready. A probe or RTSP player can read several seconds of frames with the expected codec. |
| Browser preview | An operator's browser on the intended network can play the WebRTC URL. Shared viewing does not open extra upstream camera sessions for the same path. |
| Inference | The existing app reads the relay URL, runs a search, and produces a boxed alert snapshot for a known test target. |
| Preview independence | Compare playback while idle and while an active query loads YOLO and Qwen. The preview should avoid the old once-per-second snapshot behavior and stay smooth enough under the target workload. |
| Recovery | Interrupt the test camera or relay and restore it. Check that the preview and inference paths recover, and record whether the player needs explicit reconnect handling. |
| Resource use | Compare CPU, GPU/VRAM, network traffic, inference FPS, preview delay, alert delay, and frame freshness against the current app. Record camera count, browser count, and codec for each run. |

Measure preview delay with a visible clock or a physical event in the scene.
Measure alert delay separately. Compare one camera first, then add cameras
in groups until all seven are active. Set acceptance targets with the
operator after the one-camera baseline. If inference is the bottleneck,
inspect decode cost, image size, camera count, and detector cadence before
adding more relay infrastructure.

## Decisions to discuss before implementation

- Which machine will run MediaMTX, and which network will the browsers use?
- Can the camera substreams use WebRTC-compatible H.264 and still show enough
  detail for inference? If one feed cannot serve both needs, test a separate
  camera profile and account for the additional upstream session.
- Is a smooth live player plus boxed alert snapshots enough for v1?
- How many simultaneous viewers are expected? Each WebRTC viewer consumes
  downstream bandwidth and decode resources, even when the upstream pull is
  shared.
- What preview delay, alert delay, and machine load are acceptable with
  all seven cameras running?
