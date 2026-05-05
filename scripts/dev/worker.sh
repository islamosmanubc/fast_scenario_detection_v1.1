#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)

DETECTOR="${OBJECT_DETECTOR:-}"
if [ -z "$DETECTOR" ] || [ "$(printf '%s' "$DETECTOR" | tr '[:upper:]' '[:lower:]')" = "yolo" ]; then
  export OBJECT_DETECTOR="yolo26"
fi

WORKER_QUEUE="${CELERY_TASK_QUEUE:-fast_scenario_v1}"
HOST_NAME="${HOSTNAME:-$(hostname 2>/dev/null || printf 'localhost')}"
HOST_NAME=$(printf '%s' "$HOST_NAME" | tr '[:upper:]' '[:lower:]')
WORKER_NODE="fast-scenario-v1-$$@$HOST_NAME"

FORCE_SOLO="${CELERY_WORKER_FORCE_SOLO:-true}"
FORCE_SOLO=$(printf '%s' "$FORCE_SOLO" | tr '[:upper:]' '[:lower:]')
WORKER_CONCURRENCY="${CELERY_WORKER_CONCURRENCY:-}"

set -- \
  run \
  --project "$REPO_ROOT/apps/worker" \
  celery \
  -A worker_app.celery_app.celery_app \
  worker \
  --loglevel=info \
  --hostname "$WORKER_NODE" \
  --queues "$WORKER_QUEUE" \
  --prefetch-multiplier 1

if [ "$FORCE_SOLO" = "1" ] || [ "$FORCE_SOLO" = "true" ] || [ "$FORCE_SOLO" = "yes" ] || [ "$FORCE_SOLO" = "on" ]; then
  set -- "$@" --pool solo --concurrency 1
elif [ -n "$WORKER_CONCURRENCY" ]; then
  set -- "$@" --concurrency "$WORKER_CONCURRENCY"
fi

cd "$REPO_ROOT/apps/worker"
exec uv "$@"
