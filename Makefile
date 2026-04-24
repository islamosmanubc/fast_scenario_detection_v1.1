SHELL := /bin/sh

.PHONY: up down logs web api worker dev test lint typecheck

up:
	sh ./scripts/dev/up.sh

down:
	sh ./scripts/dev/down.sh

logs:
	sh ./scripts/dev/logs.sh

web:
	sh ./scripts/dev/web.sh

api:
	sh ./scripts/dev/api.sh

worker:
	sh ./scripts/dev/worker.sh

dev:
	sh ./scripts/dev/dev.sh

test:
	corepack pnpm test

lint:
	corepack pnpm lint

typecheck:
	corepack pnpm typecheck
