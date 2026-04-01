# Milestone 1 Local Runbook

## Prerequisites
- Docker Desktop running
- Node.js 22+
- Python 3.10+ via `py`

## Steps
1. `corepack pnpm install`
2. `py -m uv sync --project apps/api`
3. `py -m uv sync --project apps/worker`
4. `docker compose up -d`
5. Start API: `powershell -ExecutionPolicy Bypass -File ./scripts/dev/api.ps1`
6. Start worker: `powershell -ExecutionPolicy Bypass -File ./scripts/dev/worker.ps1`
7. Start web: `powershell -ExecutionPolicy Bypass -File ./scripts/dev/web.ps1`
8. Open `http://localhost:3000/upload`

## Verification
- `GET http://localhost:8000/api/health` returns `status=ok`.
- Upload a Tesla SEI `.mp4`.
- Polling reaches `completed`.
- Review page shows event timeline + evidence.
