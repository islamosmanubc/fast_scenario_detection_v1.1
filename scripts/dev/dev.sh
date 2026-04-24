#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)

cd "$REPO_ROOT"
printf '%s\n' "Starting infrastructure..."
if [ -n "${COMPOSE_PROFILES:-}" ]; then
  docker compose up -d --build
  printf '%s\n' "Docker profiles enabled via COMPOSE_PROFILES=${COMPOSE_PROFILES}"
else
  docker compose up -d
fi
printf '%s\n' "Start API, worker, and web in separate terminals using:"
printf '%s\n' "  pnpm run api"
printf '%s\n' "  pnpm run worker"
printf '%s\n' "  pnpm run web"
