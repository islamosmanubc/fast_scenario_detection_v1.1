#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)

cd "$REPO_ROOT"
if [ -n "${COMPOSE_PROFILES:-}" ]; then
  exec docker compose up -d --build
fi

exec docker compose up -d
