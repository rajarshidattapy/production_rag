# syntax=docker/dockerfile:1

# ── Stage 1: dependency installer ──────────────────────────────────────────
FROM docker.io/library/python:3.12-slim AS deps
ARG INSTALL_SQL=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /install

ARG INSTALL_CELERY=false
COPY requirements.txt requirements-celery.txt ./
RUN set -e; \
    set -- -r requirements.txt; \
    if [ "$INSTALL_CELERY" = "true" ]; then set -- "$@" -r requirements-celery.txt; fi; \
    if [ "$INSTALL_SQL" = "true" ]; then \
        apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libpq-dev; \
        set -- "$@" "sqlglot>=26,<28" "psycopg[c]>=3.2,<4"; \
        rm -rf /var/lib/apt/lists/*; \
    fi; \
    pip install --no-cache-dir --prefix=/install/pkg "$@"

# ── Stage 2: model cache ────────────────────────────────────────────────────
FROM docker.io/library/python:3.12-slim AS model-cache

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/model-cache

COPY --from=deps /install/pkg /usr/local

COPY scripts/cache_models.py ./scripts/cache_models.py

RUN python scripts/cache_models.py

# ── Stage 3: production runtime ─────────────────────────────────────────────
FROM docker.io/library/python:3.12-slim AS runtime
ARG INSTALL_SQL=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache

WORKDIR /app

# Copy installed packages from deps stage
COPY --from=deps /install/pkg /usr/local

# Copy pre-downloaded model cache
COPY --from=model-cache /model-cache /app/.cache

# Copy application source only (no dev tools, no test files)
COPY src ./src
COPY scripts ./scripts
COPY setup.py index.html docs.html ./
# Rendered by docs.html
COPY docs ./docs
# Read by `scripts.evaluate --create-sample-dataset`
COPY data/golden_dataset/dataset.jsonl ./data/golden_dataset/

# Apply Debian security updates and install runtime libraries. Package installation
# happens in the deps stage, so remove pip and its bootstrap bundle from runtime.
RUN set -e; \
    set -- curl; \
    if [ "$INSTALL_SQL" = "true" ]; then set -- "$@" libpq5; fi; \
    apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends "$@" \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall --yes pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip

# Run as a non-root user
RUN groupadd --gid 1001 app \
    && useradd --create-home --shell /bin/bash --uid 1001 --gid 1001 app \
    && chown -R app:app /app
USER app

# Persisted data (vector store, eval results, golden dataset) lives here
VOLUME ["/app/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=30s \
    CMD curl -sf http://localhost:8000/healthz || exit 1

ENTRYPOINT ["python"]
CMD ["-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
