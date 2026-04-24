#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
WEB_PORT="${WEB_PORT:-3000}"

cd "$REPO_ROOT"
exec corepack pnpm --filter @fast-scenario/web dev -- --hostname 0.0.0.0 --port "$WEB_PORT"
