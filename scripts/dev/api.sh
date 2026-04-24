#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
API_PORT="${API_PORT:-8000}"

cd "$REPO_ROOT/apps/api"
exec uv run --project "$REPO_ROOT/apps/api" uvicorn app.main:app --reload --host 0.0.0.0 --port "$API_PORT"
