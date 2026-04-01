# Fast Scenario Detection Monorepo

Bootstrap repository for Tesla driving video + embedded SEI scenario detection and retrieval.

## Milestone status
- Upload -> job -> SEI extraction -> YOLO26 object detection -> review timeline/filmstrip is implemented.
- The app now detects easy SEI events, SEI-based lane and speed-limit events, and heuristic YOLO26+SEI moderate object-safety events.
- Gemini is intentionally not implemented.
- Feature flag defaults: `ENABLE_GEMINI_ENRICHMENT=false`, `ENABLE_MAP_SPEED_LIMITS=true`.

## Detectable scenarios now
The worker can currently emit these scenario/event types.

### Easy SEI events
- `harsh_brake`
- `harsh_accel`
- `harsh_turn`
- `aggressive_driving`

### SEI lane and speed-limit events
- `lane_departure`
- `signaled_lane_departure`
- `speeding`
- `severe_speeding`

### YOLO26 + SEI moderate object-safety events
- `following_distance`
- `tailgating`
- `fcw_warning`
- `collision_warning`
- `near_collision`
- `near_pedestrian_collision`
- `object_in_lane`
- `vru_at_risk`

Note:
- The object-safety events are heuristic, using YOLO26 detections, SEI telemetry, an ego-lane ROI, estimated distance from bounding-box bottom `y`, and short-horizon box association.
- No extra deep learning model beyond YOLO26 is used for these moderate events.

## Prerequisites
- Node.js 22+
- Docker Desktop (Compose v2)
- Python launcher (`py`) with Python 3.10+

## Tooling setup
```powershell
corepack prepare pnpm@latest --activate
py -m pip install --user uv
```

If `pnpm` or `uv` is not on PATH, use:
```powershell
corepack pnpm -v
py -m uv --version
```

## Install dependencies
```powershell
corepack pnpm install
py -m uv sync --project apps/api
py -m uv sync --project apps/worker
```

## Start local infrastructure
```powershell
docker compose up -d
```

Services:
- PostgreSQL + pgvector: `localhost:5432`
- Redis: `localhost:6379`
- MinIO API: `localhost:9000`
- MinIO Console: `localhost:9001`

## Run apps
```powershell
# API
powershell -ExecutionPolicy Bypass -File ./scripts/dev/api.ps1

# Worker
powershell -ExecutionPolicy Bypass -File ./scripts/dev/worker.ps1

# Web
powershell -ExecutionPolicy Bypass -File ./scripts/dev/web.ps1
```

## Current processing flow
1. Open `http://localhost:3000/upload`.
2. Upload a Tesla `.mp4` file with embedded SEI telemetry.
3. The API creates a processing job and dispatches `worker.process_video`.
4. Worker extracts SEI, samples frames for YOLO26 object detection, synchronizes SEI to frames, detects scenarios, and persists:
   - easy SEI events: `harsh_brake`, `harsh_accel`, `harsh_turn`, `aggressive_driving`,
   - lane events: `lane_departure`, `signaled_lane_departure`,
   - speed-limit events: `speeding`, `severe_speeding`,
   - object-safety events: `following_distance`, `tailgating`, `fcw_warning`, `collision_warning`, `near_collision`, `near_pedestrian_collision`, `object_in_lane`, `vru_at_risk`,
   - video record,
   - job status,
   - SEI frames,
   - event records.
5. Open `http://localhost:3000/review/<video_id>` to view:
   - video playback,
   - timeline event spans,
   - filmstrip-style event cards,
   - current ego speed and current speed limit,
   - start/end frame, confidence, severity, and evidence.

`services/sei_extraction/sei_runtime` is used as the SEI extraction runtime source.

Note: on Windows, the worker runs with Celery `--pool=solo --concurrency=1` to avoid `billiard` spawn/permission issues.

## Run tests
```powershell
# JavaScript (web + shared TS packages)
corepack pnpm -r lint
corepack pnpm -r typecheck
corepack pnpm -r test

# Python API tests
py -m uv sync --project apps/api
py -m uv run --project apps/api pytest apps/api/tests

# Python worker tests (includes easy-event pipeline persistence test)
py -m uv sync --project apps/worker
py -m uv run --project apps/worker pytest apps/worker/tests packages/ml-core/python/tests
```

## Health check
`GET http://localhost:8000/api/health`

## Monorepo layout
Canonical app entrypoints:
- `apps/web` (Next.js)
- `apps/api` (FastAPI)
- `apps/worker` (Celery worker)

Shared contracts and config:
- `packages/schemas`
- `packages/config`

## Why we run three apps
You run three apps because the system is split by responsibility.

### `apps/web` (Next.js UI)
- What users see: upload page, review page, search page.
- Talks to API over HTTP.
- No heavy processing inside this app.

### `apps/api` (FastAPI control plane)
- Public backend endpoints (`/api/health`, jobs, videos, events, search stubs).
- Validates requests, coordinates workflow, reads/writes metadata.
- Enqueues background work to the worker.

### `apps/worker` (Celery background processing)
- Runs long/async tasks (ingestion, SEI extraction, detection, indexing in later milestones).
- Keeps heavy jobs out of API so API stays responsive.
- Uses Redis queue and can scale independently.

Why this split:
- Better reliability and scaling (UI/API stay fast while workers do heavy compute).
- Matches production architecture and milestone plan.

## Detection logic summary
This section summarizes how each event is currently detected in code.

Primary code paths:
- easy SEI events: `packages/ml-core/python/ml_core/easy_events.py`
- lane and speed-limit events: `packages/ml-core/python/ml_core/sei_safety_events.py`
- YOLO26 + SEI object-safety events: `packages/ml-core/python/ml_core/object_safety_events.py`

### Easy SEI events
- `harsh_brake`: sustained negative longitudinal acceleration or brake-applied state while the vehicle is moving.
- `harsh_accel`: sustained positive longitudinal acceleration while the vehicle is moving.
- `harsh_turn`: sustained lateral acceleration or large steering-wheel angle while the vehicle is moving.
- `aggressive_driving`: synthesized when multiple easy events cluster inside a short time window.

### Lane and speed-limit events
- `lane_departure`: un-signaled lateral motion inferred from heading change, steering, and lateral acceleration while neither blinker is active.
- `signaled_lane_departure`: directional lane-change motion inferred from heading change while the corresponding turn signal is active.
- `speeding`: ego speed stays above the OSM-derived speed limit by roughly `3 mph` for the minimum event duration.
- `severe_speeding`: ego speed stays above the OSM-derived speed limit by roughly `10 mph` for the minimum event duration.

### YOLO26 + SEI object-safety events
- `following_distance`: nearest lead vehicle inside the steering-adjusted ego-lane ROI is within `35 m` and estimated headway is below `1.8 s`.
- `tailgating`: same lead-vehicle logic as following distance, but tightened to within `20 m` and below `1.0 s` headway.
- `fcw_warning`: lead vehicle in the ego lane is within `20 m` and either estimated TTC is below `2.7 s` or headway is below `1.5 s`.
- `collision_warning`: lead `car` in the ego lane is within `8 m` while ego speed is above `20 km/h`.
- `near_collision`: in-lane object is within `6 m` or estimated TTC is below `1.2 s`.
- `near_pedestrian_collision`: pedestrian in the ego-path risk corridor is within `6 m` or estimated TTC is below `1.5 s`.
- `object_in_lane`: non-car, non-person, non-truck object is detected inside the ego lane within `18 m`.
- `vru_at_risk`: `person`, `bicycle`, or `motorcycle` is near the ego path within `12 m` or estimated TTC is below `3.0 s`.

Object-safety implementation notes:
- object distance is estimated heuristically from the bottom `y` position of the YOLO26 bounding box, not from calibrated depth
- ego-lane occupancy is approximated with a steering-adjusted trapezoid ROI
- TTC is estimated from short-horizon frame-to-frame distance reduction using simple box association, not a tracker or extra deep model
