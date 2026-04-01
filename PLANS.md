# PLANS.md

This file defines how to write and maintain execution plans for this repository. It also contains the initial master plan for building the Tesla Video + Embedded SEI Scenario Detection and Retrieval App.

An execution plan in this repository is called an **ExecPlan**.

---

# Part I — How to use ExecPlans

## What an ExecPlan is
An ExecPlan is a living design-and-implementation plan for any complex task. It must be detailed enough that a new engineer or agent can continue the work using only the current repository and the ExecPlan.

Use an ExecPlan when a task:
- spans multiple apps or packages,
- changes architecture,
- adds a milestone feature,
- changes APIs or schemas,
- introduces migrations,
- adds a new detector or retrieval behavior,
- is large enough that planning first will reduce mistakes.

## ExecPlan requirements
Every ExecPlan must include:
1. Goal
2. Scope
3. Non-goals
4. Dependencies
5. Files likely to change
6. Design overview
7. Step-by-step implementation plan
8. Validation plan
9. Risks and fallback plan
10. Status log
11. Open questions

## ExecPlan workflow
When starting a complex task:
1. Read `AGENTS.md` and this file.
2. Identify the relevant product milestone.
3. Create or update the matching ExecPlan section.
4. Implement in small testable increments.
5. Update the status log after every meaningful chunk.
6. If assumptions change, update the ExecPlan before continuing.

## ExecPlan template

```md
## ExecPlan: <short name>

### Goal
<what must be delivered>

### Scope
<what is included>

### Non-goals
<what is explicitly excluded>

### Dependencies
<packages, services, prior milestones>

### Files likely to change
- path/a
- path/b

### Design overview
<architecture and interfaces>

### Implementation plan
1. ...
2. ...
3. ...

### Validation plan
- unit tests
- integration tests
- manual checks

### Risks / fallback
- risk
- fallback

### Status log
- [ ] not started
- [ ] in progress
- [ ] blocked
- [ ] complete

### Open questions
- ...
```

---

# Part II — Master product plan

## Product goal
Build a production-oriented web application that ingests Tesla driving videos with embedded SEI telemetry, detects safety scenarios, displays frame-aligned event results, stores structured tags and embeddings, and supports retrieval by tags, natural language, and similarity.

## Architecture principles
1. Self-hosted deterministic detection is the default path.
2. Gemini is optional and only used for semantic enrichment.
3. The product is retrieval-first: every processed asset must become searchable.
4. Milestones must produce a usable product increment.
5. Exact event timing and evidence must remain local and reproducible.

## Top-level architecture
- `apps/web`: product UI
- `apps/api`: control plane, auth stubs, upload/session/job APIs
- `apps/worker`: ingestion, SEI extraction, detection, fusion, indexing
- `packages/ml-core`: signal logic and event rules
- `packages/vision`: detector, tracker, lane and traffic modules
- `packages/retrieval`: summaries, embeddings, hybrid ranking
- `packages/db`: migrations and ORM
- `packages/schemas`: shared contracts

---

## ExecPlan: Repository bootstrap and local development environment

### Goal
Create the initial monorepo, local infrastructure, shared config, and starter apps so milestone 1 can be built cleanly.

### Scope
- monorepo scaffolding
- package manager and workspace config
- Docker Compose for Postgres, Redis, MinIO
- placeholder Next.js app
- placeholder FastAPI app
- placeholder worker app
- shared config and schemas packages
- CI skeleton and local dev scripts

### Non-goals
- production deployment
- full auth
- real ML models

### Dependencies
None.

### Files likely to change
- root workspace files
- `apps/web/*`
- `apps/api/*`
- `apps/worker/*`
- `packages/config/*`
- `packages/schemas/*`
- `infra/compose/*`
- `scripts/dev/*`

### Design overview
Use a monorepo with shared packages for config and schemas. Local development should start with a single command that brings up Postgres, Redis, and MinIO, then runs the web app, API, and worker in watch mode.

### Implementation plan
1. Create the monorepo folder structure.
2. Add workspace configuration and code formatters.
3. Add `apps/web` as a basic Next.js app.
4. Add `apps/api` as a basic FastAPI app.
5. Add `apps/worker` as a background worker with a health command.
6. Add Docker Compose for Postgres, Redis, and MinIO.
7. Add shared env/config loader.
8. Add shared schema package with initial Job, Video, Event, and Search models.
9. Add README and dev scripts.

### Validation plan
- boot all local services,
- load the web app,
- hit API health check,
- enqueue and execute a no-op worker job.

### Risks / fallback
- If monorepo tooling becomes a distraction, keep the workspace simple and avoid over-abstracting.

### Status log
- [x] in progress (2026-03-22): scaffolding and tooling bootstrap started.
- [x] complete (2026-03-22): monorepo skeleton, local Docker stack, shared config/schemas, starter apps, and CI scaffold added.

### Open questions
- workspace manager chosen: pnpm.
- queue chosen: Celery + Redis.

---

## ExecPlan: Milestone 1 — Upload video and get easy tags

### Goal
Deliver the first end-to-end usable version: upload a Tesla video with embedded SEI, process it, detect easy events, and show them on the review page.

### Scope
- upload UI and API,
- job creation and progress tracking,
- embedded SEI extraction,
- frame synchronization,
- easy event detection,
- event timeline / filmstrip,
- event detail panel with start/end frame, confidence, severity, evidence.

### Easy events
- harsh brake
- harsh accel
- harsh turn
- aggressive driving

### Non-goals
- moderate/hard events,
- retrieval,
- embeddings,
- Gemini.

### Dependencies
Repository bootstrap complete.

### Files likely to change
- `apps/web/pages` or app routes for upload and review
- `apps/api/routes/jobs*`, `routes/videos*`
- `apps/worker/jobs/ingest*`
- `packages/ml-core/sei/*`
- `packages/ml-core/events/easy/*`
- `packages/schemas/*`
- DB models and migrations

### Design overview
This milestone is SEI-first. The backend extracts telemetry from the uploaded video, aligns it to frames, computes rolling features, and emits easy events. The frontend shows a player, event list, and a frame-based event timeline.

### Implementation plan
1. Build upload API and object-storage save path.
2. Build processing job model and status updates.
3. Implement embedded SEI extraction interface and placeholder adapter.
4. Implement synchronized frame/telemetry record format.
5. Implement easy-event rules in `packages/ml-core`.
6. Persist event outputs and evidence.
7. Build review page with timeline and event spans.
8. Add sample fixture video/SEI path for local validation.

### Validation plan
- upload a sample video,
- verify job completes,
- verify SEI records are stored,
- verify easy events appear on timeline with frames,
- verify event detail panel shows confidence, severity, evidence.

### Risks / fallback
- If embedded SEI parsing is blocked, use a temporary sidecar CSV interface while keeping the same internal schema.

### Status log
- [x] in progress (2026-03-23): implemented upload API, job lifecycle, worker processing pipeline, and review UI timeline.
- [x] complete (2026-03-23): Milestone 1 upload-to-easy-tags flow delivered with persistence, tests, and run docs.

### Open questions
- extraction uses `services/sei_extraction/sei_runtime/mp4_sei.py` with generated `dashcam_pb2.py` from `dashcam.proto`.
- frame timestamps are derived from `frame_seq_no / SEI_SOURCE_FPS` (default `36.0`), configurable via env.

---

## ExecPlan: SEI-only expansion for lane departure + map speed limits

### Goal
Add two additional SEI-first detections without introducing vision dependencies:
- `lane_departure` from signal usage + motion evidence in SEI telemetry.
- `speeding` and `severe_speeding` from ego speed matched to OSM map speed limits.

### Scope
- add deterministic SEI detection rules for lane departure and speeding classes,
- add OSM speed-limit enrichment in worker preprocessing,
- persist per-frame `speed_limit_mps`,
- expose frame telemetry endpoint for review page,
- display current ego speed and current speed limit on review UI.

### Non-goals
- vision-based moderate-event stack,
- cloud map vendor dependencies,
- hard-event traffic control classes.

### Dependencies
Milestone 1 complete.

### Files likely to change
- `apps/worker/worker_app/tasks.py`
- `apps/worker/worker_app/speed_limits.py`
- `packages/ml-core/python/ml_core/*`
- `packages/db/python/shared_db/models.py`
- `packages/schemas/*`
- `apps/api/app/api/routes/videos.py`
- `apps/web/src/app/review/[videoId]/page.tsx`
- worker/api/web tests

### Design overview
The worker enriches synchronized SEI frames with `speed_limit_mps` from OSM maxspeed lookups keyed by rounded GPS coordinates and cached per job. Detection then runs in three SEI-only passes: easy events, lane departure, and speeding severity tiers. The review UI consumes frame telemetry and always renders current ego speed + speed limit.

### Implementation plan
1. Add new SEI event detectors (`lane_departure`, `speeding`, `severe_speeding`) in `ml-core`.
2. Add OSM maxspeed lookup utility with robust parsing and per-job cache.
3. Enrich normalized SEI frames before event detection.
4. Add `speed_limit_mps` to DB model + migration and shared API/web schemas.
5. Add `/api/videos/{video_id}/sei-frames` endpoint and serializer.
6. Update review page to show current speed and speed limit.
7. Add/update unit + integration tests for detection, worker pipeline, API, and review page.

### Validation plan
- worker test with deterministic speed-limit enrichment and expected event set,
- ml-core tests for speeding and lane-departure rules,
- API integration test for `/sei-frames`,
- web test verifying telemetry readouts render.

### Risks / fallback
- OSM availability can be intermittent. Detection remains deterministic for available lookups and gracefully skips speeding classes when speed limits are unavailable.

### Status log
- [x] in progress (2026-03-25): implemented schema/model updates, OSM enrichment path, detector logic, API route, and review telemetry binding.
- [x] complete (2026-03-25): shipped SEI-only lane departure + speed-limit based speeding/severe-speeding with tests.
- [x] complete (2026-03-25): added `signaled_lane_departure` as a separate SEI event tag using turn-signal direction plus directional heading-change validation.
- [x] complete (2026-03-26): added stage-based processing progress (`0-10`, `10-80`, `80-100`) and per-step timing breakdown persisted in video metadata for optimization visibility.
- [x] complete (2026-03-26): added Overpass retry/backoff and multi-endpoint fallback for speed-limit lookups to reduce `N/A` caused by transient `429/5xx` failures.
- [x] complete (2026-03-26): isolated Celery routing to a dedicated queue (`CELERY_TASK_QUEUE`) and bound worker startup to that queue with unique node names to prevent cross-repo worker contention and missed jobs.

---
## ExecPlan: Milestone 2 — Add moderate events

### Goal
Extend the pipeline to detect moderate events using local vision and fusion.

### Scope
- object detection,
- multi-object tracking,
- lane/drivable-area perception,
- traffic-light/stop-line cues where needed for moderate events,
- geometry metrics such as headway and TTC,
- fusion rules for moderate events.

### Moderate events
- following distance
- tailgating
- near collision
- near pedestrian collision
- FCW / collision warning
- lane departure
- object in lane
- VRU at risk

### Non-goals
- hard event coverage,
- retrieval,
- Gemini.

### Dependencies
Milestone 1 complete.

### Files likely to change
- `packages/vision/*`
- `packages/ml-core/fusion/*`
- worker inference jobs
- review UI overlays
- DB schema additions for tracks, geometry, and evidence

### Design overview
Run perception at lower FPS than raw video, then interpolate temporally. Fuse tracked objects, lane geometry, and SEI-derived motion to produce moderate event tags.

### Implementation plan
1. Add detector abstraction and default model adapter.
2. Add tracker abstraction and default implementation.
3. Add lane/drivable-area interface and stub implementation.
4. Add TTC/headway/path-overlap computation.
5. Add moderate-event fusion rules.
6. Persist extra evidence for review and retrieval.
7. Add UI overlays for tracks and selected event evidence.

### Validation plan
- synthetic and fixture-based tests for headway/TTC,
- end-to-end processing on sample clips,
- manual review pages for event correctness.

### Risks / fallback
- If lane model quality is weak initially, keep lane-dependent events behind a feature flag until calibrated.

### Status log
- [x] in progress (2026-03-30): added a YOLO26 + SEI heuristic fusion pass that estimates distance from bounding-box bottom-y, uses a steering-adjusted ego-lane ROI, and computes warning-level geometry without extra deep learning models.
- [x] complete (2026-03-30): shipped following_distance, tailgating, near_collision, near_pedestrian_collision, fcw_warning, collision_warning, object_in_lane, and vru_at_risk from persisted YOLO26 detections, with worker integration, review-page support, and focused tests.

### Open questions
- threshold calibration against a larger fixture set remains useful,
- a dedicated tracker/lane model can still replace the current heuristic association path later if needed.

---

## ExecPlan: Milestone 3 — Add hard events and full taxonomy coverage

### Goal
Add hard and context-heavy events while preserving clear confidence and observability policies.

### Scope
- red-light and rolling-stop logic,
- did-not-yield and late-response logic,
- unsafe turn logic,
- unsafe reversing policy,
- unsafe roadside parking,
- speeding and severe speeding,
- crash logic,
- hard-event confidence tiers.

### Hard events
- ran red light
- rolling stop
- did not yield
- late response
- unsafe U-turn
- unsafe unprotected turn
- unsafe reversing
- unsafe roadside parking
- crash
- speeding
- severe speeding

### Non-goals
- advanced cloud deployment,
- Gemini mandatory path.

### Dependencies
Milestone 2 complete.

### Design overview
Hard events require explicit conflict-zone reasoning, control-state reasoning, and confidence policies for limited observability. Some classes must be annotated as lower-confidence or validation-limited.

### Implementation plan
1. Add traffic-control reasoning package.
2. Add stop-line and intersection crossing logic.
3. Add priority/conflict reasoning for yield-related events.
4. Add turn-phase detector and gap-acceptance logic.
5. Add crash and speeding logic.
6. Add confidence-tier and observability metadata.
7. Add review UI support for hard-event evidence.

### Validation plan
- focused edge-case fixtures,
- configuration tests for thresholds,
- review tooling for manual validation of rare events.

### Risks / fallback
- Rare events may lack enough positives for robust validation; keep feature gating and validation-readiness states.

### Status log
- [ ] not started

### Open questions
- availability of map speed limits,
- availability of additional camera views for reversing.

---

## ExecPlan: Milestone 4 — Indexing and storage

### Goal
Store the outputs needed for retrieval at video and event granularity.

### Scope
- video-level records,
- event-level records,
- summaries,
- embeddings,
- vector index,
- storage versioning.

### Dependencies
Milestones 1–3 sufficient to provide event outputs.

### Design overview
Every processed video becomes both a review artifact and a retrieval artifact. Store structured metadata and embeddings for videos and event windows.

### Implementation plan
1. Add video and event persistence schema.
2. Add deterministic template summaries.
3. Add embedding generation abstraction.
4. Add pgvector tables and search helpers.
5. Add indexing worker stage.
6. Add retrieval-oriented metadata views.

### Validation plan
- insert and retrieve embeddings,
- verify event-level and video-level records,
- verify migrations and backfills.

### Risks / fallback
- If vector schema changes frequently, version the embedding pipeline and keep prior vectors readable.

### Status log
- [ ] not started

### Open questions
- final embedding model choice for self-hosted path.

---

## ExecPlan: Milestone 5 — Retrieval by tags and natural language

### Goal
Enable retrieval from both explicit search and the `Retrieve Similar Videos` button.

### Scope
- search page,
- hybrid search API,
- tag filters,
- semantic retrieval,
- result ranking,
- review-page retrieval action.

### Dependencies
Milestone 4 complete.

### Design overview
Use hybrid retrieval: exact tag filters + metadata filters + embedding similarity. Return videos and event clips with timestamps, tags, confidence, and summaries.

### Implementation plan
1. Add search API contracts.
2. Implement exact-tag filtering.
3. Implement vector similarity search.
4. Add rank fusion and result formatting.
5. Add search UI and filters.
6. Add `Retrieve Similar Videos` action on review page.
7. Add query logging for future relevance tuning.

### Validation plan
- golden retrieval tests for tags,
- semantic retrieval smoke tests,
- UI tests for search and similar-video flows.

### Risks / fallback
- If semantic search is noisy initially, increase weight on exact filters and structured metadata.

### Status log
- [ ] not started

### Open questions
- desired default ranking weights.

---

## ExecPlan: Milestone 6 — Continuous processing at scale

### Goal
Scale the product to continuous processing of roughly 50 hours per day.

### Scope
- worker concurrency,
- GPU worker pool,
- queue prioritization,
- retries and dead-letter handling,
- metrics and dashboards,
- throughput controls,
- batch ingestion.

### Dependencies
Milestones 1–5 complete.

### Design overview
Decompose the pipeline into resumable stages and scale workers independently. Optimize the deterministic path before enabling optional semantic enrichment at volume.

### Implementation plan
1. Split pipeline stages into separate jobs.
2. Add worker autoscaling assumptions and configuration.
3. Add structured metrics and dashboards.
4. Add retries and dead-letter queues.
5. Add backpressure controls and throughput monitoring.
6. Profile runtime and optimize hot paths.

### Validation plan
- batch throughput tests,
- failure injection for retries,
- end-to-end load test on representative samples.

### Risks / fallback
- If the full pipeline exceeds latency targets, defer non-essential enrichment and reduce perception FPS while keeping event fidelity acceptable.

### Status log
- [ ] not started

### Open questions
- target production hardware and deployment substrate.

---

## ExecPlan: Milestone 7 — Optional Gemini semantic enrichment

### Goal
Add optional Gemini-based semantic enrichment without changing the deterministic detection path.

### Scope
- event caption refinement,
- video summary generation,
- semantic tag enrichment,
- structured JSON enrichment,
- query rewriting,
- reranking,
- retrieval explanations.

### Dependencies
Milestones 4–5 complete. Must remain optional.

### Design overview
Gemini consumes selected local outputs: keyframes, event clips, tags, numeric evidence, and local summaries. The outputs are stored separately and versioned. The system must work fully with Gemini disabled.

### Implementation plan
1. Add feature flag and provider abstraction.
2. Add enrichment job stage after indexing.
3. Add schema for Gemini artifacts and provenance.
4. Add query-rewrite and rerank integration.
5. Add UI indicators showing whether enrichment was used.
6. Add cost and latency metrics.

### Validation plan
- verify parity of core features with Gemini off,
- verify enriched retrieval quality with Gemini on,
- verify provenance fields and fallbacks.

### Risks / fallback
- If Gemini cost or latency is unacceptable, disable it by default and keep only offline enrichment for selected assets.

### Status log
- [ ] not started

### Open questions
- exact Gemini model choice and deployment mode.

---

## ExecPlan: YOLO26 batched object detection overlay

### Goal
Add a production-oriented local object-detection pass that uses the fastest YOLO26 variant on GPU, samples video at 2 FPS, runs batched FP16 inference on resized 640x480 frames, persists detections, and visualizes detections above 0.3 confidence on the review page.

### Scope
- add a Python `vision` package with detector + video-sampling utilities,
- sample frames using the decoded input-video FPS and rounded frame interval for ~2 FPS,
- resize sampled frames to `640x480`,
- run YOLO26n detection on CUDA in FP16 and batch all sampled frames in a single inference request,
- persist sampled-frame object detections and video-level detector metadata,
- expose object-detection review data through the API,
- render review-page overlays for detections above `0.3` confidence.

### Non-goals
- tracking,
- lane / traffic-control models,
- moderate-event fusion,
- TensorRT export or engine compilation.

### Dependencies
- Milestone 1 complete.
- Worker can access uploaded video bytes locally.
- GPU runtime with CUDA-enabled PyTorch and Ultralytics YOLO26 weights.

### Files likely to change
- `PLANS.md`
- `docs/architecture/*`
- `apps/worker/pyproject.toml`
- `apps/worker/worker_app/tasks.py`
- `apps/worker/tests/test_process_video.py`
- `apps/api/alembic/versions/*`
- `apps/api/app/api/routes/videos.py`
- `apps/api/app/services/serializers.py`
- `apps/api/tests/test_upload_flow.py`
- `packages/config/python/shared_config/settings.py`
- `packages/db/python/shared_db/models.py`
- `packages/db/python/shared_db/__init__.py`
- `packages/schemas/python/shared_schemas/*`
- `packages/schemas/src/index.ts`
- `packages/vision/python/*`
- `apps/web/src/lib/api-client.ts`
- `apps/web/src/app/review/[videoId]/page.tsx`
- `apps/web/src/__tests__/review.test.tsx`

### Design overview
Decode the uploaded video with OpenCV, read the decoded input FPS, and compute the sampling stride as `round(input_fps / 2.0)` with a minimum of `1`. Grab frames sequentially, only retrieve sampled frames, resize each sampled frame to `640x480`, and submit the full sampled-frame list as one YOLO26n batch with CUDA + FP16 enabled. Persist detections above the configured confidence threshold in a dedicated `object_detections` table and write detector metadata into `videos.metadata_json`. The review page fetches grouped detection frames and renders the nearest sampled-frame overlay over the HTML5 video player.

### Implementation plan
1. Add shared config defaults for YOLO26 model name, 2 FPS sampling, 640x480 resize, 0.3 confidence threshold, and GPU FP16 inference.
2. Add shared API/web schemas and DB models for persisted object detections plus an Alembic migration.
3. Create the `vision` Python package with sampling utilities, detector config, GPU validation, and Ultralytics YOLO26n adapter.
4. Wire the worker to run detection during processing, persist detections, write debug artifacts, and record detector metadata on the video.
5. Add an API route that returns grouped detections and associated detector metadata for a video.
6. Update the review page to fetch detections and draw boxes for the nearest sampled frame over the playing video.
7. Install/update worker dependencies and add tests for sampling, worker persistence, API output, and review overlay rendering.

### Validation plan
- unit tests for frame-stride calculation and detection-frame grouping,
- worker test with mocked video sampling + detector results,
- API integration test covering the new detections endpoint,
- review-page test validating overlay rendering and current-frame lookup,
- targeted typecheck/lint/test runs for touched Python and TS workspaces.

### Risks / fallback
- A single full-video batch may exceed GPU memory on long videos. For now, honor the requested single-batch behavior and fail fast with a clear error instead of silently chunking.
- YOLO26 weights may download on first run. Persist the model name in config and rely on the Ultralytics cache to avoid repeat downloads.

### Status log
- [x] in progress (2026-03-29): planned YOLO26n GPU batch-detection path and started wiring shared contracts, worker integration, and review overlays.
- [x] complete (2026-03-29): shipped GPU-only YOLO26n FP16 batched inference at 2 FPS sampling with persisted detections, API exposure, review overlays, installed worker dependencies, and focused validation.

### Open questions
- None at implementation start. The fastest variant is `YOLO26n` per Ultralytics' published model table.

---

## Immediate next task for Codex
If starting from only planning documents, the first coding task should be:
1. execute `Repository bootstrap and local development environment`,
2. then execute `Milestone 1 — Upload video and get easy tags`.

Do not start with Gemini integration.


