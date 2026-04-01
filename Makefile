SHELL := /bin/sh

.PHONY: up down logs web api worker dev test lint typecheck

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

web:
	corepack pnpm --filter @fast-scenario/web dev

api:
	cd apps/api && py -m uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

worker:
	cd apps/worker && py -m uv run celery -A worker_app.celery_app.celery_app worker --loglevel=info

dev:
	@echo "Run terminals separately: make web, make api, make worker"

test:
	corepack pnpm test

lint:
	corepack pnpm lint

typecheck:
	corepack pnpm typecheck
