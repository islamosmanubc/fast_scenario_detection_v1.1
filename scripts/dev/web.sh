#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
WEB_PORT="${WEB_PORT:-3000}"

case " ${NODE_OPTIONS:-} " in
  *" --no-experimental-webstorage "*) ;;
  *)
    if command -v node >/dev/null 2>&1 && node --no-experimental-webstorage -e "" >/dev/null 2>&1; then
      NODE_OPTIONS="${NODE_OPTIONS:+$NODE_OPTIONS }--no-experimental-webstorage"
      export NODE_OPTIONS
    fi
    ;;
esac

cd "$REPO_ROOT/apps/web"
exec corepack pnpm exec next dev --hostname 0.0.0.0 --port "$WEB_PORT"
