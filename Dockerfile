# syntax=docker/dockerfile:1
# Stage 1: Frontend build (Vite -> web/dist with .gz / .br assets)
FROM node:22-alpine AS web-builder
WORKDIR /build/web
RUN corepack enable && corepack prepare pnpm@latest --activate
COPY web/package.json web/pnpm-lock.yaml* ./
RUN if [ -f pnpm-lock.yaml ]; then pnpm install --frozen-lockfile; else pnpm install; fi
COPY web/ ./
RUN pnpm run build

# Stage 2: Python 3.12 runtime (single-process Quart + Hypercorn + ONNX Runtime INT8)
# Compliance (§9): data/external and academic weights are NEVER baked into the image;
# mount ./data at runtime via docker-compose.yml.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

COPY pyproject.toml README.md LICENSE ./
COPY cento/ ./cento/
COPY scripts/ ./scripts/
COPY config/ ./config/
RUN uv pip install --no-cache .

COPY --from=web-builder /build/web/dist ./web/dist

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

CMD ["python", "-m", "cento.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
