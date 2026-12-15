# Backend: FastAPI + guarded RAG workflow.
#   docker build -t advanced-rag-backend .
# The vector store is NOT baked in: it is mounted (docker compose) or restored
# from S3 at startup with SYNC_VECTOR_STORE=true (deployment).

# ---------- build: resolve and install dependencies with uv
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# serving dependencies only (--no-default-groups skips the eval + dev groups:
# mlflow, deepeval, databricks-sdk, pytest and everything they pull in)
# dependencies first: this layer is cached until pyproject.toml / uv.lock change
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
COPY utils ./utils
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups \
 && find /app/.venv -type d -name "__pycache__" -prune -exec rm -rf {} + \
 && find /app/.venv -type d \( -name "tests" -o -name "test" \) -path "*/site-packages/*/*" -prune -exec rm -rf {} +

# ---------- runtime: only the venv + code, run as a non-root user
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
COPY --chown=app:app params.yaml ./
RUN mkdir -p /app/Embedding /app/data && chown app:app /app/Embedding /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES
USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
