# AGENTS.md

This repository contains the source code for a web-based Tesla driving video scenario detection and retrieval platform.

Codex reads this file before doing any work. Follow these instructions for every task in this repository.

## Project Mission
Build a production-oriented application that:
1. accepts a Tesla driving video with embedded SEI telemetry,
2. extracts and aligns telemetry to video frames,
3. detects Wayve-style safety scenarios,
4. displays detected scenarios on a frame slider / filmstrip with start and end frame boundaries,
5. stores tags, summaries, metadata, and embeddings,
6. supports `Retrieve Similar Videos` from a processed video or event,
7. supports direct search by natural language or exact tags,
8. scales toward continuous processing of roughly 50 hours of video per day.

## Source of Truth
Always read these files before changing architecture or core behavior:
- `CODEX_BUILD_INSTRUCTIONS_TESLA_SEI_APP.md`
- `PLANS.md`
- `AGENTS.md`

If product or architecture guidance conflicts with implementation details elsewhere, prefer the order above.

## Default Product Policy
- Default implementation must be self-hosted and deterministic.
- Gemini support is optional and must be behind a feature flag.
- Exact event timing must never depend on Gemini or any external multimodal LLM.
- Retrieval must support both exact tags and natural-language search.

## Milestone Order
Implement work in this order unless the user explicitly asks to deviate:
1. Upload video and get easy tags.
2. Upload video and get easy + moderate tags.
3. Upload video and get all tags.
4. Build indexing and storage.
5. Build retrieval by tags and natural language.
6. Build continuous processing at scale.
7. Add optional Gemini semantic enrichment.

Do not skip ahead to late-stage infrastructure if an earlier milestone is incomplete.

## Planning Rule (ExecPlans)
When writing complex features or significant refactors, use an ExecPlan from `PLANS.md` from design through implementation.

Use an ExecPlan whenever any of the following are true:
- the change spans more than one top-level app or package,
- the change introduces a new API surface,
- the change modifies event schemas or database schemas,
- the change adds a new detector or event family,
- the change requires migrations,
- the change affects retrieval, embeddings, or indexing,
- the task is ambiguous or likely to take more than one focused coding session.

For these tasks:
1. read `PLANS.md`,
2. create or update the relevant ExecPlan section,
3. implement in small verifiable steps,
4. update plan status as work progresses,
5. leave the plan in a state another engineer or agent can resume.

## Required Repository Shape
Use a monorepo with this layout unless the user instructs otherwise:

```text
repo-root/
  AGENTS.md
  PLANS.md
  CODEX_BUILD_INSTRUCTIONS_TESLA_SEI_APP.md
  apps/
    web/                 # Next.js frontend
    api/                 # FastAPI control plane
    worker/              # background workers and pipelines
  packages/
    config/              # shared config, feature flags, env loading
    db/                  # SQLAlchemy models, migrations helpers, seed tools
    schemas/             # shared JSON / Pydantic / TS schemas
    ui/                  # shared React UI components
    ml-core/             # event logic, signal processing, metrics
    vision/              # detection, tracking, lane and traffic-control modules
    retrieval/           # embeddings, indexing, vector search, reranking
    common/              # shared utilities
  infra/
    docker/
    compose/
    k8s/                 # optional, not required in first milestone
  scripts/
    dev/
    eval/
    data/
  tests/
    integration/
    e2e/
    fixtures/
  docs/
    architecture/
    api/
    runbooks/
```

## Directory Guidance
- `apps/web`: user flows, upload UI, review UI, timeline / filmstrip, search UI.
- `apps/api`: REST API, job orchestration, auth stubs, request validation.
- `apps/worker`: async jobs, ingestion, extraction, detection, fusion, indexing, optional Gemini enrichment.
- `packages/ml-core`: SEI processing, thresholds, event state machines, confidence and severity logic.
- `packages/vision`: detection/tracking/lane/traffic modules, model adapters, inference wrappers.
- `packages/retrieval`: summary generation, embeddings, vector DB access, hybrid ranking.
- `packages/schemas`: canonical event, job, retrieval, and metadata contracts used by backend and frontend.

## Technology Defaults
Unless the user asks otherwise, use:
- Frontend: Next.js, TypeScript, Tailwind, TanStack Query.
- Backend API: FastAPI, Pydantic, SQLAlchemy, Alembic.
- Async jobs: Celery or RQ with Redis.
- Metadata DB: PostgreSQL.
- Vector search: pgvector first; Qdrant only if a clear need appears.
- Object storage: MinIO locally, S3-compatible API in production.
- ML runtime: PyTorch + ONNX/TensorRT adapters behind interfaces.
- Detection default: YOLO-family detector + ByteTrack or BoT-SORT style tracker.

## Product Constraints
- Videos contain embedded SEI telemetry; extraction is part of ingestion.
- Review UI must show event spans on a timeline / filmstrip and expose start and end frame.
- Retrieval UI must support both:
  - `Retrieve Similar Videos` from a processed video or selected event,
  - direct search by text or tags.
- Event outputs must be stored at both video level and event level.
- Every event record must include timestamps or frames, confidence, severity, and evidence.
- Rare events must support lower-confidence policies and explicit validation caveats.

## Event Detection Policy
- Easy events should be primarily SEI-based.
- Moderate events should fuse SEI with detection, tracking, and geometry.
- Hard events should use multi-stage logic and must be clearly marked if confidence is limited by observability.
- Avoid hiding uncertainty. Prefer explicit confidence tiers and evidence fields.
- Keep thresholds configurable and centralized.

## Gemini Policy
- Gemini is optional and behind a feature flag such as `ENABLE_GEMINI_ENRICHMENT`.
- Gemini may be used for summaries, semantic enrichment, query rewriting, reranking, and explanations.
- Gemini must not be the primary source of exact frame-level event boundaries.
- The self-hosted path must remain fully functional when Gemini is disabled.

## API and Schema Rules
- Define schemas in one canonical place and reuse them across services.
- Do not change public request/response shapes without updating both backend and frontend contracts.
- Do not change event schema or retrieval schema without adding a migration or compatibility layer.
- Prefer additive schema changes over breaking changes.

## Database Rules
- Every schema change requires an Alembic migration.
- Store both video-level and event-level records.
- Keep vector-index metadata denormalized enough for fast hybrid search.
- Include `feature_flags` or `processing_version` fields where outputs may differ across pipeline revisions.

## Frontend Rules
- Keep the web app usable from milestone 1 onward.
- The review page must work even when only easy events are enabled.
- Prefer incremental UI evolution over speculative UI complexity.
- Use components that degrade gracefully when optional metadata is unavailable.

## Worker Rules
- Jobs must be resumable or retryable where practical.
- Preserve intermediate artifacts that are useful for debugging: extracted SEI, event JSON, thumbnails, summaries.
- Long jobs must log progress in structured form.
- Separate ingestion, detection, fusion, and indexing into composable stages.

## Testing and Quality Gates
Before marking work done:
- run unit tests for touched packages,
- run type checks for touched TS and Python code,
- run lints where configured,
- add or update tests for new API endpoints, schema changes, and event logic,
- add at least one integration test when a new milestone feature is introduced.

At minimum, maintain:
- unit tests for signal logic,
- unit tests for event fusion rules,
- integration tests for upload and job completion,
- integration tests for retrieval,
- frontend tests for the timeline / filmstrip and search flows.

## Documentation Rules
After implementing any non-trivial feature:
- update `PLANS.md` status,
- update architecture docs if behavior changed,
- update API examples if endpoints changed,
- update `AGENTS.md` if the task exposed a recurring rule or repeated mistake.

## Communication Style for Codex
When working on a task:
- first summarize the task and identify the milestone,
- state assumptions briefly,
- propose a small plan before making major changes,
- implement in verifiable steps,
- report what changed, what remains, and how it was tested.

## What Not to Do
- Do not invent event definitions without wiring them to explicit evidence.
- Do not make Gemini mandatory for the core product.
- Do not hardcode thresholds in random files.
- Do not create duplicate schemas in frontend and backend.
- Do not skip migrations.
- Do not over-optimize for the hard events before milestone 1 and 2 are complete.
- Do not silently downgrade confidence when observability is weak; expose it.

## First-Time Bootstrap Rule
If the repository is empty or only contains planning docs, bootstrap in this order:
1. create monorepo skeleton,
2. create shared schemas and config package,
3. create web, api, and worker apps,
4. create local Docker Compose for Postgres, Redis, MinIO,
5. implement milestone 1 upload-to-easy-tags path end-to-end,
6. only then expand to later milestones.
