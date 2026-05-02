# Event Vector Retrieval Architecture

## Purpose
Event vector retrieval compares short driving events instead of treating a whole video as one point. The system keeps the original full-video summary embedding, then adds event-window vectors from two model families:

- Chronos time-series vectors from SEI telemetry.
- Cosmos Embed1 video vectors from sampled frames.

The retrieval surface supports single-vector search for either model and joint multi-vector search when both vectors are available.

## Event Window Definition
Each detected event is represented by a fixed 8 second window centered on the event. If the source video is shorter than 8 seconds, the full video duration is used.

The event window metadata is persisted with:

- `event_id`
- `event_type`
- `start_time_sec`
- `end_time_sec`
- event confidence, severity, and summary
- `video_id`, `source_filename`, and optional `session_id`

These times are surfaced in Review and Visualization retrieval results so a user can locate the matched segment.

## Vector Sources
Chronos uses SEI telemetry from the event window. The current implementation builds a multivariate time series from speed, accelerator, steering, blinkers, brake, and acceleration channels. Chronos embeddings use mean pooling across variates and tokens, then L2 normalization.

Cosmos Embed1 uses 8 sampled RGB frames from the same event window. Decord is used first for batch frame reads. If Decord seek/decode fails for a video, the builder falls back to OpenCV for that video's remaining windows.

The cache format lives at:

```text
data/artifacts/<video_id>/event_model_embeddings.json
```

## Completeness Rule
Event-level indexing intentionally keeps only events that have both vectors:

- `chronos_vector`
- `cosmos_vector`

Cosmos-only or Chronos-only windows are discarded from the event vector database and from event-level visualization tabs. They are not padded with fallback vectors. This keeps single-vector and joint retrieval aligned to the same event set.

The builder still records unavailable reasons in the per-video cache so failed windows can be retried later.

## Zvec Persistent Database
After per-video caches are built, the worker materializes a persistent Zvec database:

```text
data/artifacts/.zvec_event_vectors/
data/artifacts/.zvec_event_vectors_manifest.json
```

There is one Zvec collection:

```text
events
```

The collection has two vector fields:

- `chronos_dense`
- `cosmos_dense`

Single-vector and multi-vector search use the same collection. The API changes only the query:

- Time-series search queries `chronos_dense`.
- Video-window search queries `cosmos_dense`.
- Joint search sends both vector queries and uses `RrfReRanker`.

Zvec `MetricType.COSINE` returns cosine distance, so single-vector scores are converted to cosine similarity before returning to the UI. RRF scores are rank-fusion scores and are displayed as `RRF score`, not as cosine similarity.

## API Surface
Full-video retrieval:

```text
GET /api/retrieval/videos/{video_id}/neighbors
```

Event-window retrieval:

```text
GET /api/retrieval/event-neighbors?video_id=<uuid>&event_id=<event_id>&point_type=<mode>
```

Supported `point_type` values:

- `time_series`: Chronos single-vector search.
- `event`: Cosmos single-vector search.
- `multi_vector`: Chronos + Cosmos joint search with RRF.

## UI Behavior
Review Video keeps the original `Full Video` retrieval mode and adds:

- `Time Series`
- `Video Window`
- `Joint`

Event-level modes use the event under the current playhead. If the playhead is outside all events, the nearest event is used as the query anchor.

Visualization keeps separate tabs for Chronos, Cosmos, and full-video summary points. When an event-level point is selected, the nearest-neighbor panel can switch between:

- `Single`
- `Joint`

The switch changes only the nearest-neighbor query. It does not change the current scatter plot projection.
