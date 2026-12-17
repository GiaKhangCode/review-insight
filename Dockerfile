# syntax=docker/dockerfile:1
# Production image of the API (T21), following uv's multi-stage guide
# (docs.astral.sh/uv/guides/integration/docker).
#
#   docker build -t review-insight .
#   docker run --rm -p 127.0.0.1:8000:8000 --env-file .env review-insight
#
# The image holds code and runtime files only. Secrets come from the environment, and the
# few-shot pool from the database at startup: no review text and no key is ever built in.

# --- Build: resolve and install the locked dependencies into /app/.venv ----------------------
# Same Python image in both stages: the virtual environment refers to the interpreter's
# path, so it only runs on the interpreter it was built with.
FROM python:3.11-slim-trixie AS builder

# Pinned, not :latest: the same sources always build the same image.
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /uvx /bin/

# Bytecode compiled at build time (faster start); copy instead of hard links (the cache is a
# separate mount); no dev tools; the image's Python, never a downloaded one.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies first, from the lockfile only: this layer is reused until uv.lock changes,
# so editing the code does not reinstall numpy, langchain and the rest.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable

# Then the project itself, installed as a package (not editable): the final stage needs the
# virtual environment only, not the source tree.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable

# --- Runtime -------------------------------------------------------------------------------
FROM python:3.11-slim-trixie

# A fixed, unprivileged user. Files stay owned by root: the app can read its code, not change it.
RUN groupadd --system --gid 999 app \
    && useradd --system --gid 999 --uid 999 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
# Read at runtime through paths relative to /app: the local prompt fallback, the prices, and
# the migrations (run as a step before a rollout, T23).
COPY prompts ./prompts
COPY config ./config
COPY alembic.ini ./
COPY migrations ./migrations

# The venv first on PATH: `uvicorn` and `alembic` are its scripts. Unbuffered output, so the
# last log lines of a crash are not lost.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

USER app
EXPOSE 8000

# /healthz answers once the app is up. start-period leaves time for the few-shot pool to load
# before the first failure counts (~105 s from Supabase in Sydney, T13b). The slim image has
# no curl: Python's standard library makes the request.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"]

# One worker per container: batch jobs and rate-limit buckets live in the process (SPEC §5),
# so scale out with more containers, not more workers.
CMD ["uvicorn", "review_insight.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
