FROM node:22-bookworm-slim

ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api

ENV NODE_ENV=production \
    NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}

WORKDIR /app

RUN corepack enable

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY apps/web/package.json apps/web/package.json
COPY packages/config/package.json packages/config/package.json
COPY packages/schemas/package.json packages/schemas/package.json

RUN pnpm install --frozen-lockfile

COPY apps/web apps/web
COPY packages/config packages/config
COPY packages/schemas packages/schemas

RUN pnpm --filter @fast-scenario/web build

EXPOSE 3000

CMD ["pnpm", "--filter", "@fast-scenario/web", "start", "--", "--hostname", "0.0.0.0", "--port", "3000"]
