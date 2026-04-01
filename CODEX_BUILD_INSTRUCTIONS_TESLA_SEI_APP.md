# Build Instructions for Codex: Tesla Video + Embedded SEI Scenario Detection and Retrieval App

## 1. Purpose

This document is the **single source of truth** for Codex to build a production-oriented web application that:

1. accepts a Tesla driving video with **embedded SEI telemetry**,
2. extracts and aligns telemetry to video frames,
3. detects Wayve-style safety scenarios,
4. displays detected scenarios on a **video frame slider / filmstrip** with start and end frame boundaries,
5. stores tags, summaries, metadata, and embeddings,
6. supports **Retrieve Similar Videos** from a processed video or event,
7. supports direct search by **natural language text** or **exact tags**,
8. scales toward **continuous processing of ~50 hours of video per day**.

This app must be built so that the **default production path is self-hosted**, while **Gemini support is optional and feature-flagged** for semantic enrichment, query rewriting, reranking, and richer summaries.

---

## 2. Product Summary

### 2.1 Core user workflows

#### Workflow A — Upload, detect, review, retrieve similar videos
1. User uploads a Tesla driving video with embedded SEI telemetry.
2. Backend creates a processing job.
3. Backend extracts SEI, synchronizes it with frames, and runs scenario detection.
4. UI displays:
   - uploaded video,
   - frame slider / filmstrip,
   - detected event spans,
   - event list,
   - start frame and end frame,
   - confidence,
   - severity,
   - short explanation,
   - event overlays where applicable.
5. User clicks **Retrieve Similar Videos** on the video or a selected event.
6. Backend performs hybrid retrieval over stored tags, metadata, summaries, and embeddings.
7. UI shows ranked similar videos / clips.

#### Workflow B — Search by text or tags
1. User enters natural language query, such as:
   - `tailgating near pedestrians`
   - `rolling stop at intersection`
   - `unsafe unprotected left turn`
2. Or selects exact tags, such as:
   - `tailgating`
   - `harsh_brake`
   - `vru_at_risk`
3. Backend runs hybrid retrieval.
4. UI shows matching videos and event clips.
5. User opens a result in the same review interface.

---

## 3. Non-Negotiable Requirements

### 3.1 Functional requirements
- Upload Tesla video with embedded SEI telemetry.
- Support asynchronous processing jobs.
- Detect and store all supported scenario tags.
- Show results on a video review page with timeline / filmstrip.
- Show event start frame and end frame.
- Show confidence and severity.
- Provide **Retrieve Similar Videos** button.
- Provide search by natural language and tags.
- Store all processed outputs in a structured database + vector database.

### 3.2 Performance requirements
- Target: **~20 seconds processing time per 1-minute video** for the main production path.
- Must be designed to scale toward **~50 hours/day** using queue workers and GPU inference.
- Must separate **fast deterministic detection** from **optional semantic enrichment**.

### 3.3 Reliability requirements
- Event timing must be deterministic and reproducible.
- The event engine must produce structured evidence.
- All thresholds must be configurable.
- Rare and hard events must support lower-confidence policies and staged rollout.

---

## 4. Product Scope by Milestones

Codex must implement the product in the following order.

### Milestone 1 — Upload video and get easy tags
Build:
- upload UI,
- backend ingestion job,
- embedded SEI extraction,
- frame synchronization,
- easy event detection,
- event timeline UI.

Easy events:
- harsh brake,
- harsh accel,
- harsh turn,
- aggressive driving.

### Milestone 2 — Upload video and get easy + moderate tags
Add perception and fusion for moderate events.

Moderate events:
- following distance,
- tailgating,
- near collision,
- near pedestrian collision,
- FCW / collision warning,
- lane departure,
- object in lane,
- VRU at risk.

### Milestone 3 — Upload video and get all tags
Add hard and context-heavy events.

Hard events:
- ran red light,
- rolling stop,
- did not yield,
- late response,
- unsafe U-turn,
- unsafe unprotected turn,
- unsafe reversing,
- unsafe roadside parking,
- crash,
- speeding,
- severe speeding.

### Milestone 4 — Build the indexing and storage layer
Add:
- video-level records,
- event-level records,
- structured summaries,
- embeddings,
- vector database integration,
- metadata indexing.

### Milestone 5 — Video retrieval by tags and natural language
Add:
- search page,
- text query handling,
- tag filtering,
- hybrid retrieval,
- Retrieve Similar Videos from the review page.

### Milestone 6 — Continuous processing at scale
Add:
- multiple queue workers,
- GPU worker pool,
- batch ingestion,
- monitoring,
- retries,
- throughput controls,
- metrics dashboards.

### Milestone 7 — Optional Gemini semantic layer
Add under feature flag:
- event caption refinement,
- video summaries,
- semantic tag enrichment,
- JSON metadata enrichment,
- natural-language query rewriting,
- reranking,
- retrieval explanations.

---

## 5. Recommended Architecture

## 5.1 High-level architecture

```text
Frontend (Next.js / React)
    -> API Gateway (FastAPI)
    -> Job Queue (Redis + RQ/Celery)
    -> Processing Workers
         - SEI extraction worker
         - detection worker
         - event fusion worker
         - indexing worker
         - optional Gemini enrichment worker
    -> PostgreSQL (metadata)
    -> Object Storage (uploaded videos, thumbnails, clips)
    -> Vector DB (pgvector or Qdrant)
```

## 5.2 Default mode
Default mode is **self-hosted, deterministic, no Gemini required**.

## 5.3 Optional mode
Optional mode enables Gemini after local detection completes.

Use environment flag:

```env
ENABLE_GEMINI_ENRICHMENT=false
```

When enabled, Gemini is used only for:
- richer summaries,
- semantic retrieval artifacts,
- query rewriting,
- reranking,
- retrieval explanations.

It must **not** replace the local event detector.

---

## 6. Recommended Tech Stack

## 6.1 Frontend
- Next.js
- TypeScript
- Tailwind CSS
- Zustand or Redux Toolkit for state management
- React Query / TanStack Query for API interactions
- HTML5 video player with custom timeline / filmstrip component

## 6.2 Backend API
- FastAPI
- Pydantic
- SQLAlchemy
- Alembic
- Uvicorn / Gunicorn

## 6.3 Workers and async jobs
- Redis
- Celery or RQ
- dedicated GPU worker containers

## 6.4 Databases
- PostgreSQL for metadata and structured event records
- pgvector or Qdrant for vector retrieval
- S3-compatible object storage (local MinIO in development)

## 6.5 Inference stack
- PyTorch
- ONNX Runtime and/or TensorRT for optimized inference
- YOLO family detector (e.g. YOLO26n/s) for objects
- ByteTrack or BoT-SORT for tracking
- lane / drivable area model
- traffic-light / stop-sign detection head
- optional monocular depth or geometric distance estimation helper

## 6.6 Optional Gemini layer
- only invoked after local detection
- used via backend integration service
- outputs stored as semantic artifacts, not as the primary source of truth

---

## 7. Repository Structure

Codex must create the repository with this structure:

```text
repo/
  AGENTS.md
  README.md
  .env.example
  docker-compose.yml
  Makefile

  apps/
    web/
      package.json
      next.config.js
      src/
        app/
        components/
        features/
        lib/
        hooks/
        types/

    api/
      pyproject.toml
      app/
        main.py
        config.py
        api/
          routes/
        db/
        models/
        schemas/
        services/
        workers/
        core/
        utils/

  services/
    ingestion/
    sei_extraction/
    perception/
      detectors/
      trackers/
      lanes/
      traffic_controls/
      geometry/
    event_engine/
    indexing/
    retrieval/
    gemini_enrichment/

  shared/
    taxonomy/
      events.yaml
    prompts/
    contracts/
    constants/

  infra/
    docker/
    migrations/
    monitoring/

  tests/
    unit/
    integration/
    e2e/
    fixtures/
      videos/
      sei/
      expected_outputs/

  scripts/
    dev/
    seed/
    benchmark/
    eval/
```

---

## 8. Required Data Models

## 8.1 Video record

```json
{
  "video_id": "uuid",
  "source_filename": "string",
  "duration_sec": 60.0,
  "fps": 36.0,
  "status": "uploaded|processing|completed|failed",
  "created_at": "timestamp",
  "has_embedded_sei": true,
  "video_summary": "string",
  "video_embedding": [0.1, 0.2],
  "all_tags": ["tailgating", "harsh_brake"],
  "metadata": {
    "road_type": "urban",
    "time_of_day": "day",
    "autopilot_state": "off"
  }
}
```

## 8.2 Event record

```json
{
  "event_id": "uuid",
  "video_id": "uuid",
  "event_type": "tailgating",
  "start_frame": 842,
  "end_frame": 910,
  "start_time_sec": 23.4,
  "end_time_sec": 25.3,
  "confidence": 0.91,
  "severity": "medium",
  "tags": ["following_distance", "tailgating", "urban"],
  "summary": "Unsafe short headway behind lead vehicle in urban traffic.",
  "embedding": [0.1, 0.2],
  "numeric_evidence": {
    "min_headway_sec": 0.8,
    "ego_speed_mps": 13.4,
    "lead_track_id": 12
  }
}
```

## 8.3 SEI frame record
- frame_seq_no
- timestamp_sec or inferred frame time
- vehicle_speed_mps
- steering_wheel_angle
- linear_acceleration_mps2_x
- linear_acceleration_mps2_y
- linear_acceleration_mps2_z
- brake_applied
- accelerator_pedal_position
- blinker_on_left
- blinker_on_right
- gear_state
- heading_deg
- autopilot_state
- latitude_deg
- longitude_deg

---

## 9. Core Scenario Taxonomy

Codex must define the full taxonomy in `shared/taxonomy/events.yaml`.

### 9.1 Easy events
- harsh_brake
- harsh_accel
- harsh_turn
- aggressive_driving

### 9.2 Moderate events
- following_distance
- tailgating
- near_collision
- near_pedestrian_collision
- fcw_warning
- collision_warning
- lane_departure
- object_in_lane
- vru_at_risk

### 9.3 Hard events
- ran_red_light
- rolling_stop
- did_not_yield
- late_response
- unsafe_u_turn
- unsafe_unprotected_turn
- unsafe_reversing
- unsafe_roadside_parking
- crash
- speeding
- severe_speeding

---

## 10. Detection Modules and How They Detect Scenarios

## 10.1 Embedded SEI extraction module
Responsibilities:
- extract embedded telemetry from uploaded Tesla video,
- align telemetry to frame indices,
- normalize nulls / missing values,
- smooth noisy signals,
- compute rolling features.

Derived features:
- jerk,
- heading delta,
- steering rate,
- braking windows,
- stop windows,
- turn windows,
- response latency windows,
- speed bands.

## 10.2 Object detection module
Detect:
- vehicles,
- pedestrians,
- cyclists,
- traffic lights,
- stop signs,
- cones / obstacles / debris.

Expected output:
- boxes,
- class labels,
- per-frame confidence,
- per-frame object candidates.

## 10.3 Tracking module
Use:
- ByteTrack first,
- optional BoT-SORT later,
- Kalman prediction with data association.

Expected output:
- stable track IDs,
- trajectories,
- short history,
- relative motion cues.

## 10.4 Lane / road-geometry module
Predict:
- ego lane boundaries,
- adjacent lane boundaries,
- drivable area,
- road edge,
- stop line,
- crosswalk,
- ego-lane polygon.

## 10.5 Traffic-control module
Detect and classify:
- traffic light state,
- stop sign presence,
- control device associated with ego path.

## 10.6 Geometry / risk module
Compute:
- distance to tracked lead object,
- headway,
- TTC,
- lane offset,
- path overlap,
- conflict zones,
- relative closing rate.

## 10.7 Event engine
Combine SEI and perception into event outputs.

---

## 11. Scenario-by-Scenario Detection Logic

This logic must be coded in a configurable rules layer. Every threshold must live in config, not hard-coded.

## 11.1 Vehicle dynamics

### Harsh brake
Trigger from sustained longitudinal deceleration over threshold.
Use:
- `linear_acceleration_mps2_x`
- `vehicle_speed_mps`
- `brake_applied`

Output:
- start frame,
- end frame,
- max deceleration,
- severity.

### Harsh accel
Trigger from sustained positive longitudinal acceleration.
Use:
- `linear_acceleration_mps2_x`
- `accelerator_pedal_position`

### Harsh turn
Trigger from lateral acceleration + steering / heading-rate change.
Gate by speed to avoid low-speed maneuvers.

### Aggressive driving
Windowed aggregation of:
- harsh brake,
- harsh accel,
- harsh turn,
- short headway,
- rapid maneuver pattern.

## 11.2 Speed compliance

### Speeding
Need speed limit source:
- preferred: map-based speed limit from GPS,
- fallback: sign perception,
- fallback: road-type prior.

Trigger when ego speed exceeds limit by sustained margin.

### Severe speeding
Same as speeding with larger exceedance threshold.

## 11.3 Following / spacing

### Following distance
Use tracked lead vehicle in ego lane.
Compute distance and time headway.
Trigger when headway below safe threshold for sustained duration.

### Tailgating
More severe following-distance event with lower threshold and/or longer persistence.

## 11.4 Collision and near-miss

### Crash
Primary candidate from SEI spike:
- large acceleration / jerk magnitude.
Corroborate visually if possible with:
- abrupt scene disruption,
- object proximity,
- contact-like transition.

### Near collision
Trigger from critical TTC to vehicle or obstacle in ego path plus evasive response.

### Near pedestrian collision
Use pedestrian track + predicted path overlap + TTC to conflict zone.

### FCW / collision warning
Emit warning-level tags before near-collision threshold.

## 11.5 Lane keeping

### Lane departure
Trigger when ego path crosses lane boundary without blinker-supported lane change intent.
Need:
- lane boundary estimation,
- ego path,
- blinker state,
- steering behavior.

## 11.6 Traffic controls and priority

### Ran red light
Need:
- traffic light state,
- stop line,
- intersection entry,
- ego motion through stop line.
Trigger when ego enters intersection while signal is red.

### Rolling stop
Need:
- stop line,
- stop-sign or stop-required context,
- minimum speed near stop line,
- dwell time near zero.
Trigger when ego passes required stop point without full stop.

### Did not yield
Need:
- conflict zone,
- right-of-way context,
- other agent response,
- critical TTC or forced braking.

### Late response
Need:
- hazard onset timestamp,
- ego braking / steering response timestamp.
Trigger when response delay exceeds threshold and the scene becomes critical.

## 11.7 Turning / reversing

### Unsafe U-turn
Need:
- heading accumulation,
- turn phase,
- road geometry,
- oncoming traffic conflict.

### Unsafe unprotected turn
Need:
- turn intent,
- intersection geometry,
- opposing traffic tracks,
- accepted gap estimation.

### Unsafe reversing
Need reverse state from SEI.
If only front camera is available, mark lower confidence unless additional views exist.

## 11.8 Road hazards / parking

### Object in lane
Need obstacle detection + ego-lane association.
Trigger when object occupies ego lane within relevant distance.

### Unsafe roadside parking
Need:
- prolonged standstill or low speed,
- shoulder / lane geometry,
- live-lane occupancy,
- proximity to traffic,
- intersection context.

## 11.9 VRU-at-risk

### Vulnerable road user at risk
Need:
- pedestrian / cyclist tracking,
- path overlap,
- close pass distance,
- conflict zone,
- TTC and lateral spacing.

---

## 12. Search and Retrieval Design

## 12.1 What must be stored
Store at both levels:

### Video level
- video metadata,
- all tags,
- summary,
- embedding,
- route/context metadata.

### Event level
- event type,
- start/end frame,
- timestamps,
- confidence,
- severity,
- summary,
- embedding,
- numeric evidence,
- thumbnail / preview clip.

## 12.2 Retrieval by tags
Steps:
1. parse tag filters,
2. query metadata DB for exact matches,
3. optionally boost by confidence/severity,
4. optionally combine with embedding similarity,
5. return ranked results.

## 12.3 Retrieval by natural language
Steps:
1. convert query to embedding,
2. search event-level and video-level embeddings,
3. apply inferred metadata filters if present,
4. combine semantic similarity with exact tag matches,
5. rerank,
6. return top results.

## 12.4 Retrieve Similar Videos button
When user clicks button on selected video / event:
1. use event tags,
2. use summary,
3. use metadata,
4. use embedding,
5. search vector DB,
6. optionally rerank,
7. return similar clips/videos.

---

## 13. Text Generation and Embedding Strategy

## 13.1 Without Gemini
Generate:
- deterministic event summaries,
- deterministic video summaries,
- normalized tag sentences.

Example:

`Tailgating event from frame 842 to 910. Ego vehicle followed a lead vehicle at unsafe short headway in urban traffic.`

## 13.2 With Gemini
Use Gemini only after local detection to produce:
- richer event summaries,
- richer video summaries,
- semantic tag enrichment,
- query rewriting,
- reranking,
- retrieval explanations.

## 13.3 Embeddings
Default v1:
- embed text, not raw video.

Embed:
- event summaries,
- video summaries,
- tag sentences,
- optional Gemini-enriched summaries.

---

## 14. API Contracts

Codex must implement these initial endpoints.

## 14.1 Upload and jobs
- `POST /api/videos/upload`
- `GET /api/jobs/{job_id}`
- `GET /api/videos/{video_id}`
- `GET /api/videos/{video_id}/events`

## 14.2 Review artifacts
- `GET /api/videos/{video_id}/timeline`
- `GET /api/events/{event_id}`
- `GET /api/events/{event_id}/thumbnail`
- `GET /api/events/{event_id}/clip`

## 14.3 Retrieval
- `POST /api/search`
- `POST /api/videos/{video_id}/retrieve-similar`
- `POST /api/events/{event_id}/retrieve-similar`

## 14.4 Admin / ops
- `GET /api/health`
- `GET /api/metrics`
- `POST /api/reprocess/{video_id}`

---

## 15. Frontend Requirements

## 15.1 Upload page
Must include:
- drag and drop upload,
- progress indicator,
- processing status,
- recent uploads list.

## 15.2 Review page
Must include:
- video player,
- timeline / filmstrip,
- color-coded event spans,
- start/end frame markers,
- event list,
- confidence,
- severity,
- summary,
- evidence panel,
- **Retrieve Similar Videos** button.

## 15.3 Search page
Must include:
- natural language search box,
- tag chips,
- metadata filters,
- ranked result cards,
- quick open into review page.

---

## 16. Processing Pipeline

Codex must implement the pipeline in this order.

### Step 1
User upload saved to object storage.

### Step 2
Create processing job in DB.

### Step 3
Extract embedded SEI from video.

### Step 4
Synchronize SEI with frames.

### Step 5
Run easy-event SEI engine.

### Step 6
Run object detection + tracking.

### Step 7
Run lane / traffic-control / geometry modules.

### Step 8
Run fusion engine and emit event records.

### Step 9
Generate summaries + embeddings.

### Step 10
Write video and event records to DB + vector DB.

### Step 11
Materialize thumbnails / preview clips.

### Step 12
Mark job completed and show results in UI.

---

## 17. Configuration and Feature Flags

Codex must implement feature flags for controlled rollout.

```env
ENABLE_GEMINI_ENRICHMENT=false
ENABLE_EVENT_HARD_CLASSES=false
ENABLE_VIDEO_CLIP_EXPORT=true
ENABLE_TRAFFIC_CONTROL_DETECTION=true
ENABLE_MAP_SPEED_LIMITS=false
VECTOR_DB_PROVIDER=pgvector
OBJECT_DETECTOR=yolo
TRACKER=bytetrack
```

---

## 18. Performance and Scaling Plan

## 18.1 Performance rules
- decode video once,
- run SEI logic at full telemetry rate,
- run detector at reduced FPS (e.g. 6–10 FPS),
- interpolate tracks between frames,
- run expensive modules only around candidate windows when possible.

## 18.2 Scaling rules
- separate API from workers,
- allow multiple GPU workers,
- use queue-based retries,
- make indexing asynchronous after event detection if needed,
- keep retrieval online and fast.

## 18.3 Processing goal
System should be designed to approach:
- ~20 s per 1-minute clip,
- ~50 hours/day with horizontal worker scaling.

---

## 19. Validation and QA Requirements

## 19.1 Unit tests
Must cover:
- SEI parsing,
- time/frame alignment,
- event thresholds,
- event start/end frame calculations,
- retrieval ranking logic.

## 19.2 Integration tests
Must cover:
- upload to completed job,
- timeline rendering,
- search by tags,
- search by natural language,
- Retrieve Similar Videos flow.

## 19.3 Golden fixtures
Create test fixtures for:
- easy-event clip,
- following-distance clip,
- lane-departure clip,
- red-light / stop-line clip,
- no-event clip.

## 19.4 Rare-event policy
Some hard events are rare and difficult to validate. Codex must implement:
- confidence tiers,
- per-class enable/disable config,
- event evidence logging,
- manual review support.

---

## 20. Rare Events and Validation Challenges

Codex must build the system acknowledging that some events are rare and difficult to validate, especially:
- crash,
- unsafe roadside parking,
- unsafe reversing,
- did not yield,
- unsafe unprotected turn,
- late response.

Implementation implications:
- do not overfit architecture to these rare events first,
- keep thresholds configurable,
- add `validation_status` and `policy_tier` fields per event class,
- allow these classes to launch as `experimental`.

Recommended enum:

```python
class ValidationStatus(str, Enum):
    experimental = "experimental"
    calibrated = "calibrated"
    production = "production"
```

---

## 21. Definition of Done by Milestone

## Milestone 1 DoD
- user can upload video,
- backend extracts SEI,
- easy tags appear,
- review page shows timeline,
- event start/end frames visible.

## Milestone 2 DoD
- detection of moderate events,
- object tracks visualized,
- event overlays available,
- event evidence logged.

## Milestone 3 DoD
- hard events implemented behind config flags,
- lower-confidence classes marked clearly,
- traffic-control logic working,
- stop-line and red-light reasoning integrated.

## Milestone 4 DoD
- video-level and event-level records stored,
- embeddings stored,
- retrieval index built.

## Milestone 5 DoD
- search by tags works,
- search by natural language works,
- Retrieve Similar Videos works.

## Milestone 6 DoD
- background workers scale horizontally,
- monitoring and retries implemented,
- throughput benchmark documented.

## Milestone 7 DoD
- Gemini feature flag works,
- enriched summaries available,
- query rewriting and reranking optional and traceable.

---

## 22. Exact Instructions for Codex

Codex must follow these operating rules.

1. Build the system incrementally.
2. Do not implement all event classes at once.
3. Finish Milestone 1 completely before starting Milestone 2.
4. Keep every module behind a clean interface.
5. Write tests with each module.
6. Do not hard-code thresholds; put them in config.
7. Prefer clear code over clever code.
8. Use typed schemas.
9. Use deterministic event outputs.
10. Keep Gemini optional and isolated.
11. Produce migration files for schema changes.
12. Write docs as code evolves.

---

## 23. AGENTS.md Template for Codex

Codex must create this file at repo root.

```md
# AGENTS.md

## Mission
Build a production-oriented web application for Tesla driving video ingestion, embedded SEI extraction, safety-event detection, timeline review, and hybrid video retrieval.

## Build strategy
- Implement milestone by milestone.
- Prefer deterministic local detection.
- Keep Gemini optional behind a feature flag.
- Do not skip tests.
- Do not change API contracts without updating shared schemas.

## Engineering rules
- Use typed interfaces.
- Put thresholds in config files.
- Write docstrings for all public services.
- Keep modules small and composable.
- Add unit and integration tests for every major feature.
- Do not add placeholder UI without wiring it to real API contracts.
- Prefer production-grade code, not demo code.

## Milestone order
1. Upload + embedded SEI extraction + easy events
2. Moderate events
3. Hard events
4. Storage and indexing
5. Retrieval
6. Scale-out
7. Optional Gemini enrichment
```

---

## 24. Prompt Pack to Use with Codex

Use the following sequence with Codex. Do not paste all prompts at once.

### Prompt 1 — scaffold repository
`Create the monorepo structure described in BUILD instructions, with Next.js frontend, FastAPI backend, shared schemas, Docker Compose, Makefile, Alembic, Redis, PostgreSQL, and pgvector. Add AGENTS.md and a clean README. Do not implement business logic yet.`

### Prompt 2 — implement upload + job system
`Implement video upload, object storage integration, processing jobs, job status endpoint, and frontend upload page with progress and polling.`

### Prompt 3 — implement embedded SEI extraction
`Implement embedded SEI extraction service, synchronization to frames, normalized SEI schema, and tests using fixture inputs. Add API contracts to expose derived SEI metadata.`

### Prompt 4 — implement easy event engine
`Implement easy event detection (harsh brake, harsh accel, harsh turn, aggressive driving) using configurable thresholds and write unit tests for event windows and severity.`

### Prompt 5 — implement review page
`Implement the video review page with player, frame slider or filmstrip, event spans, event list, start/end frame markers, and evidence panel.`

### Prompt 6 — implement perception stack interfaces
`Add detector, tracker, lane, traffic-control, and geometry service interfaces. Stub them cleanly with typed outputs and integration points. Then wire them into the processing pipeline.`

### Prompt 7 — implement moderate events
`Implement following distance, tailgating, near collision, near pedestrian collision, lane departure, object in lane, FCW, collision warning, and VRU at risk using perception + SEI fusion.`

### Prompt 8 — implement storage and indexing
`Implement video-level and event-level storage, summaries, embeddings, pgvector integration, and indexing jobs.`

### Prompt 9 — implement search
`Implement search page, POST /api/search, exact tag filtering, vector similarity search, result ranking, and Retrieve Similar Videos on the review page.`

### Prompt 10 — implement hard events behind flags
`Implement hard events (rolling stop, ran red light, did not yield, late response, unsafe U-turn, unsafe unprotected turn, unsafe reversing, unsafe roadside parking, crash, speeding, severe speeding) behind feature flags and mark them with validation tiers.`

### Prompt 11 — optional Gemini layer
`Add optional Gemini enrichment service behind feature flag. It should accept local detection outputs and produce enriched summaries, query rewrites, reranking, and retrieval explanations. Do not make it the source of truth for event timing.`

### Prompt 12 — hardening
`Add monitoring, retries, throughput benchmark scripts, Docker production configuration, health endpoints, and final docs.`

---

## 25. Final Instruction to Codex

Build this as a **real production-grade app**, not a prototype notebook. The default system must work fully **without Gemini**. Gemini, if enabled, must act only as a semantic enhancement layer on top of deterministic local detection and retrieval.
