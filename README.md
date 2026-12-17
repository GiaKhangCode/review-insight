# ReviewInsight

> 🚧 **Work in progress.** Building in public, task by task. See [tasks/todo.md](tasks/todo.md) for status.

LLM-powered service that turns raw **Vietnamese e-commerce reviews** into structured, validated insight:
aspect-based sentiment with evidence spans, urgency, and routing to the right team. Every design
choice is backed by an offline evaluation against a supervised baseline.

## Why

Online retailers receive thousands of reviews a week. Nobody reads them all, so recurring defects
surface late and urgent complaints wait in the same queue as five-star praise.
Full problem statement and requirements: [docs/SPEC.md](docs/SPEC.md).

## Planned stack

FastAPI · LangChain · Gemini (Flash-Lite, `gemini-embedding-2`) · Langfuse · Supabase Postgres ·
Docker · GitHub Actions · Azure Container Apps

## Quickstart (development)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync                      # create .venv and install dev tools
uv run pre-commit install    # enable git hooks (lint, format, secret scan)
docker compose up -d --wait db   # local Postgres 17 on 127.0.0.1:5433
uv run alembic upgrade head      # create the tables
uv run pytest                    # unit + integration tests
```

Integration tests (`tests/integration/`) run against their own `review_insight_test`
database on the same container and are skipped when Postgres is not running. In CI they
always run, against a Postgres service container.

## Run with Docker

The production image builds from the [Dockerfile](Dockerfile) and runs with the database in
compose. Keys are read from `.env` if it exists (copy `.env.example`); without them the API
starts and `POST /v1/analyze` answers 503.

```bash
docker compose up -d --build                        # Postgres + the API on 127.0.0.1:8000
docker compose run --rm api alembic upgrade head    # create the tables, from inside the image
curl http://127.0.0.1:8000/healthz                  # {"status":"ok","version":...}
```

The image is a multi-stage uv build on `python:3.11-slim-trixie`. It runs as a non-root user
with a `HEALTHCHECK` on `/healthz`, and its build context is an allowlist
([.dockerignore](.dockerignore)). It contains no dataset, secrets or eval cache: the few-shot
pool is loaded from the database at startup.

**Image size (2026-12-17, v0.3.0):**

| | Size |
|---|---|
| Uncompressed | 550 MB |
| Compressed (gzip, close to a registry pull) | 113 MB |

The uncompressed size breaks down as:
- about 120 MB for the Python base image;
- 277 MB for the virtual environment. Runtime dependencies only: numpy 73 MB (dynamic
  few-shot), SQLAlchemy, zstandard, the Google SDK, cryptography, uvloop. No dev tools.
- the rest is compiled bytecode.

## Data

Evaluation uses the **UIT-ViSFD** dataset (Phan et al., 2021). It is downloaded by a script and is
not redistributed in this repository. Citation and terms will be added in `docs/DATA_CARD.md`.

## License

Code: [MIT](LICENSE). The dataset is subject to its authors' terms.
