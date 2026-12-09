"""OpenAPI contract (SPEC §5, T17): the schema the frontend generates its types from.

`openapi.snapshot.json` is the committed contract. Any change to a route, parameter, model
or error makes this test fail until the snapshot is updated on purpose:

    UPDATE_OPENAPI_SNAPSHOT=1 uv run pytest tests/contract

and the snapshot diff is reviewed in the PR like any other API change.
"""

import difflib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from review_insight.config import Settings
from review_insight.main import create_app

SNAPSHOT = Path(__file__).with_name("openapi.snapshot.json")
UPDATE_ENV = "UPDATE_OPENAPI_SNAPSHOT"
MAX_DIFF_LINES = 80


def _schema() -> dict[str, Any]:
    # Fixed settings: the schema must not depend on a developer's .env.
    return create_app(Settings(_env_file=None, app_env="ci")).openapi()


def _render(schema: dict[str, Any]) -> str:
    # Sorted keys and fixed indentation: the same schema is always the same text, so the
    # PR diff shows only real changes.
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_the_openapi_schema_matches_the_committed_snapshot() -> None:
    current = _render(_schema())

    if os.environ.get(UPDATE_ENV) == "1":
        SNAPSHOT.write_text(current, encoding="utf-8", newline="\n")
        return

    if not SNAPSHOT.exists():
        pytest.fail(f"no snapshot yet: run `{UPDATE_ENV}=1 uv run pytest tests/contract`")
    committed = SNAPSHOT.read_text(encoding="utf-8")
    if current != committed:
        diff = list(
            difflib.unified_diff(
                committed.splitlines(),
                current.splitlines(),
                fromfile="openapi.snapshot.json (committed)",
                tofile="openapi (current app)",
                lineterm="",
            )
        )
        shown = "\n".join(diff[:MAX_DIFF_LINES])
        more = (
            f"\n... {len(diff) - MAX_DIFF_LINES} more diff lines"
            if len(diff) > MAX_DIFF_LINES
            else ""
        )
        pytest.fail(
            "The API contract changed. If this is intended, update the snapshot with "
            f"`{UPDATE_ENV}=1 uv run pytest tests/contract` and review its diff.\n\n"
            f"{shown}{more}",
            pytrace=False,
        )


def test_the_schema_is_deterministic() -> None:
    # Two builds of the app give the same document: a flaky snapshot would teach everyone
    # to update it without reading.
    assert _render(_schema()) == _render(_schema())


def test_the_snapshot_covers_every_public_route() -> None:
    paths = set(json.loads(SNAPSHOT.read_text(encoding="utf-8"))["paths"])

    assert paths == {
        "/healthz",
        "/readyz",
        "/v1/analyze",
        "/v1/batch",
        "/v1/batch/{job_id}",
        "/v1/batch/{job_id}/results",
        "/v1/insights",
    }


def test_every_v1_operation_documents_auth_rate_limit_and_errors() -> None:
    schema = _schema()

    for path, operations in schema["paths"].items():
        if not path.startswith("/v1/"):
            continue
        for method, operation in operations.items():
            where = f"{method.upper()} {path}"
            assert {"401", "429"} <= set(operation["responses"]), where
            assert operation.get("security") == [{"APIKeyHeader": []}], where
