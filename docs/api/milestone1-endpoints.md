# Milestone 1 API Endpoints

## Upload and jobs
- `POST /api/videos/upload`
  - multipart form with `file`
  - returns `{ video_id, job_id, status, message }`
- `GET /api/jobs/{job_id}`
  - returns current job status and message

## Review data
- `GET /api/videos/{video_id}`
  - video metadata and status
- `GET /api/videos/{video_id}/asset`
  - raw uploaded video stream (`video/mp4`)
- `GET /api/videos/{video_id}/events`
  - event list with frame/time boundaries, confidence, severity, evidence
- `GET /api/videos/{video_id}/timeline`
  - timeline payload with frame count and event spans
- `GET /api/videos/{video_id}/sei-frames`
  - frame-aligned telemetry including `vehicle_speed_mps` and `speed_limit_mps`
- `GET /api/events/{event_id}`
  - event detail

## Ops
- `GET /api/health`
- `GET /api/metrics`
- `POST /api/reprocess/{video_id}`
