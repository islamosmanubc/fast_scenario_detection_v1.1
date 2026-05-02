# Event Vector Database Runbook

## Prerequisites
Install the normal monorepo dependencies first:

```bash
corepack pnpm install
uv sync --project apps/api
uv sync --project apps/worker
```

The worker environment includes the event embedding dependencies:

- `chronos-forecasting`
- `transformers`
- `decord`
- `einops`
- `torch`
- `torchvision`
- `zvec`

## Configuration
The web-triggered builder reads these environment variables:

```bash
EVENT_EMBEDDING_CHRONOS_BATCH_SIZE=64
EVENT_EMBEDDING_COSMOS_BATCH_SIZE=4
```

Lower `EVENT_EMBEDDING_COSMOS_BATCH_SIZE` to `2` or `1` if GPU memory is tight.

If CUDA is not available, set the worker and object detector to CPU mode:

```bash
OBJECT_DETECTOR_DEVICE=cpu
OBJECT_DETECTOR_USE_FP16=false
```

## Build From The Web UI
1. Start the local stack:

   ```bash
   pnpm run up
   pnpm run api
   pnpm run worker
   pnpm run web
   ```

2. Open `http://localhost:3000/visualization`.
3. Click `Build` in the Event Vector Database panel.
4. Wait until the status says the vector database is complete.

The worker builds:

- per-video caches at `data/artifacts/<video_id>/event_model_embeddings.json`
- one persistent Zvec collection at `data/artifacts/.zvec_event_vectors/events`
- the manifest at `data/artifacts/.zvec_event_vectors_manifest.json`

Only event windows with both Chronos and Cosmos vectors are indexed.

## Build From The CLI
Build all missing event vectors:

```bash
uv run --project apps/worker python scripts/retrieval/build_event_model_embeddings.py --artifacts-dir data/artifacts --cosmos-batch-size 4 --skip-existing
```

Build one video first:

```bash
uv run --project apps/worker python scripts/retrieval/build_event_model_embeddings.py --artifacts-dir data/artifacts --video-id <video_id> --cosmos-batch-size 4
```

Retry unavailable windows:

```bash
uv run --project apps/worker python scripts/retrieval/build_event_model_embeddings.py --artifacts-dir data/artifacts --retry-unavailable --cosmos-batch-size 2
```

The web worker automatically rebuilds the Zvec database after cache builds. If you run the script directly and need to refresh Zvec only, use the shared retrieval helper:

```bash
uv run --project apps/worker --no-sync python -c "from pathlib import Path; from shared_retrieval import build_zvec_event_vector_database; print(build_zvec_event_vector_database(Path('data/artifacts')))"
```

## Retrieval Modes
Review Video supports four retrieval modes:

- `Full Video`: original full-video summary embedding.
- `Time Series`: Chronos single-vector event search.
- `Video Window`: Cosmos single-vector event search.
- `Joint`: Chronos + Cosmos multi-vector search with RRF.

Visualization event points support `Single` and `Joint` nearest-neighbor modes. `Joint` returns an RRF score, not cosine similarity.

## Troubleshooting
`CUDA is not available`

Set `OBJECT_DETECTOR_DEVICE=cpu`, or run the worker on a GPU host. For event embeddings, also lower the Cosmos batch size if CUDA memory is exhausted.

`Decord seek failed`

The builder falls back to OpenCV for the remaining windows in that video. These warnings are expected for some files with fragile frame indices.

`Event vector database is complete for available windows; N windows are unavailable`

Unavailable windows are missing usable source data, SEI samples, or decodable video frames. Use `Retry Unavailable` in the UI or `--retry-unavailable` from the CLI after fixing the source issue.

`Cosmos available is larger than indexed documents`

This means some windows had Cosmos vectors but no Chronos vectors. Those windows are intentionally discarded from event-level retrieval so the single-vector and joint searches use the same complete event set.

`Visualization still shows old data`

The API caches the visualization response. Rebuild the event vector database from the UI, or restart API/web if you need to clear all in-memory caches during local development.
