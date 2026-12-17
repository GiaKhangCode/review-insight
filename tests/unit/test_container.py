"""The production image and the compose file, checked without building anything (T21).

`docker build` itself is checked by hand and in CI (T22). These tests guard the rules that
must never regress: what goes into the image, who runs it, and how it reports health.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")


def _instructions(keyword: str) -> list[str]:
    """Every `KEYWORD ...` instruction (continuation lines joined)."""
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE)
    return [
        line.strip()[len(keyword) :].strip()
        for line in joined.splitlines()
        if line.strip().upper().startswith(keyword + " ")
    ]


def _final_stage() -> str:
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE)
    return joined[joined.rfind("\nFROM ") :]


# --- Build ---------------------------------------------------------------------------------


def test_the_build_has_a_builder_and_a_runtime_stage() -> None:
    stages = _instructions("FROM")
    assert len(stages) >= 2
    assert any(" AS builder" in stage for stage in stages)


def test_both_stages_use_the_same_python_image() -> None:
    # The virtual environment points at the interpreter's path: it must be the same
    # interpreter in both stages, or the copied .venv does not run.
    images = {stage.split()[0] for stage in _instructions("FROM")}
    assert len(images) == 1
    [image] = images
    assert re.fullmatch(r"python:3\.11-slim-\w+", image), image


def test_uv_is_pinned_to_a_version() -> None:
    [uv] = [line for line in _instructions("COPY") if "astral-sh/uv" in line]
    assert ":latest" not in uv
    assert re.search(r"astral-sh/uv:\d+\.\d+\.\d+", uv), uv


def test_dependencies_come_from_the_lockfile_without_dev_tools() -> None:
    syncs = [line for line in _instructions("RUN") if "uv sync" in line]
    assert syncs, "no uv sync"
    assert all("--locked" in line or "--frozen" in line for line in syncs)
    assert "UV_NO_DEV=1" in DOCKERFILE  # pytest, mypy, ruff stay out of the image


def test_only_the_virtual_environment_and_runtime_files_reach_the_final_stage() -> None:
    final = _final_stage()
    copies = [line for line in final.splitlines() if line.startswith("COPY")]
    assert any("--from=builder" in line and ".venv" in line for line in copies)
    for path in ("prompts", "config", "migrations", "alembic.ini"):
        assert any(path in line for line in copies), path
    # Never the dataset, the secrets or the eval cache.
    for forbidden in ("data", ".env", "evals", "tests"):
        assert not any(re.search(rf"\b{re.escape(forbidden)}\b", line) for line in copies)


# --- Run -----------------------------------------------------------------------------------


def test_the_container_runs_as_a_non_root_user() -> None:
    users = _instructions("USER")
    assert users, "no USER: the app would run as root"
    assert users[-1] not in {"root", "0"}
    assert _final_stage().rfind("USER") > _final_stage().rfind("RUN ")  # nothing runs as root after


def test_the_healthcheck_calls_healthz() -> None:
    [check] = _instructions("HEALTHCHECK")
    assert "/healthz" in check
    assert "--start-period" in check  # the few-shot pool loads before the app listens


def test_the_app_starts_with_one_uvicorn_worker() -> None:
    [cmd] = _instructions("CMD")
    assert "review_insight.main:create_app" in cmd and "--factory" in cmd
    assert '"0.0.0.0"' in cmd  # reachable from outside the container
    # Batch jobs and rate-limit buckets live in the process: one worker per container.
    assert "--workers" not in cmd


def test_python_output_is_unbuffered() -> None:
    # A crash still writes its last log lines before the container stops.
    assert "PYTHONUNBUFFERED=1" in DOCKERFILE


# --- .dockerignore -------------------------------------------------------------------------


def test_the_build_context_is_an_allowlist() -> None:
    # Ignore everything, then let in only what the build needs: a new file (a dataset copy,
    # a secret) stays out unless someone lets it in on purpose.
    rules = [
        line.strip()
        for line in DOCKERIGNORE.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert rules[0] == "*"
    allowed = {rule[1:].rstrip("/") for rule in rules if rule.startswith("!")}
    assert {"src", "pyproject.toml", "uv.lock", "prompts", "config", "migrations"} <= allowed
    for forbidden in ("data", ".env", "evals", ".venv", "tests", ".git"):
        assert forbidden not in allowed


# --- docker-compose ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return data


def test_compose_runs_the_api_image_with_postgres(compose: dict[str, Any]) -> None:
    api = compose["services"]["api"]
    assert api["build"] in (".", {"context": "."})
    assert api["depends_on"]["db"]["condition"] == "service_healthy"
    # Inside the compose network the database is the `db` service, not 127.0.0.1.
    assert "@db:5432/" in api["environment"]["DATABASE_URL"]


def test_compose_publishes_the_api_on_localhost_only(compose: dict[str, Any]) -> None:
    assert compose["services"]["api"]["ports"] == ["127.0.0.1:8000:8000"]


def test_compose_reads_secrets_from_env_but_does_not_require_it(compose: dict[str, Any]) -> None:
    [env_file] = compose["services"]["api"]["env_file"]
    assert env_file == {"path": ".env", "required": False}
