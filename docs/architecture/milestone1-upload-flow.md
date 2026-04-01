# Milestone 1 Architecture: Upload to Easy Tags

## Flow
1. `POST /api/videos/upload` stores the uploaded `.mp4` in local object storage (`OBJECT_STORAGE_ROOT_DIR`).
2. API creates `videos` + `jobs` records and dispatches Celery task `worker.process_video`.
3. Worker loads SEI extraction runtime from `services/sei_extraction/sei_runtime`.
4. Worker extracts SEI rows, normalizes/synchronizes frame timing, enriches frames with OSM `maxspeed` lookups (when enabled) using SEI turn boundaries (one lookup at start, then after each detected turn), and runs deterministic SEI-event detection.
5. Worker persists:
   - `sei_frames`
   - `events`
   - updated `videos` and `jobs` status fields
6. Review page fetches:
   - `GET /api/videos/{video_id}`
   - `GET /api/videos/{video_id}/timeline`
   - `GET /api/videos/{video_id}/events`
   - `GET /api/videos/{video_id}/sei-frames`
   - `GET /api/videos/{video_id}/asset`

## Data ownership
- Shared DB ORM models: `packages/db/python/shared_db/models.py`
- Shared API/web contracts: `packages/schemas`
- SEI/event logic: `packages/ml-core/python/ml_core`

## Runtime artifacts
Worker writes debug artifacts to `PROCESSING_ARTIFACTS_DIR/<video_id>/`:
- `sei_frames.csv`
- `events.json`
