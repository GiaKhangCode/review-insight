"""Batch endpoints end to end (SPEC §5, T15): HTTP -> BatchService -> real Postgres, fake model.

Jobs run in the app's event loop (the TestClient portal); tests wait for them with
`BatchService.join()` instead of polling.
"""

import asyncio
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import ScriptedAnalyze, distinct_texts

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.db import repositories as repo
from review_insight.db.models import BatchJob, JobStatus
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable
from review_insight.main import create_app
from review_insight.services.analysis_service import AnalysisService

pytestmark = pytest.mark.integration

API_KEY = "test-key-batch-" + "x" * 22
AUTH = {"X-API-Key": API_KEY}


def _settings(database_url: str) -> Settings:
    return Settings(
        app_env="ci",
        log_level="WARNING",
        database_url=database_url,
        api_keys=API_KEY,
        batch_concurrency=4,
    )


def _client(database_url: str, analyze: ScriptedAnalyze) -> TestClient:
    service = AnalysisService(
        analyze=analyze,
        prompt_name="analyze_review",
        prompt_version=3,
        fewshot="none",
        cache_model="gemini-3.1-flash-lite",
    )
    return TestClient(create_app(_settings(database_url), analysis_service=service))


TEXTS = distinct_texts(20)


@pytest.fixture
def analyze() -> ScriptedAnalyze:
    return ScriptedAnalyze(
        {
            TEXTS[3]: LLMUnavailable("both models are down"),
            TEXTS[11]: InvalidLLMOutput("schema", "duplicate aspect(s): BATTERY"),
        }
    )


@pytest.fixture
def client(
    database_url: str,
    session_factory: async_sessionmaker[AsyncSession],  # empties the tables first
    analyze: ScriptedAnalyze,
) -> Iterator[TestClient]:
    with _client(database_url, analyze) as test_client:
        yield test_client


def _wait_for_jobs(client: TestClient) -> None:
    assert client.portal is not None
    client.portal.call(client.app.state.batch_service.join)  # type: ignore[attr-defined]


def _submit(client: TestClient, texts: list[str]) -> str:
    response = client.post(
        "/v1/batch", json={"items": [{"text": text} for text in texts]}, headers=AUTH
    )
    assert response.status_code == 202, response.text
    return str(response.json()["job_id"])


async def _jobs(factory: async_sessionmaker[AsyncSession]) -> int:
    async with factory() as session:
        return int(await session.scalar(select(func.count()).select_from(BatchJob)) or 0)


def _code(response_json: object) -> str:
    return ErrorEnvelope.model_validate(response_json).error.code


# --- POST /v1/batch ----------------------------------------------------------------------


def test_a_batch_is_accepted_at_once_with_its_job_url(client: TestClient) -> None:
    response = client.post(
        "/v1/batch",
        json={"items": [{"text": TEXTS[0], "source": "shopee", "product_id": "ip15-128"}]},
        headers=AUTH,
    )

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert set(response.json()) == {"job_id"}
    uuid.UUID(job_id)
    assert response.headers["Location"] == f"/v1/batch/{job_id}"


async def test_an_invalid_item_rejects_the_whole_batch(
    client: TestClient, analyze: ScriptedAnalyze, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    # One bad item: 422 for all, nothing stored, no model call. The client fixes and resends.
    items: list[dict[str, Any]] = [{"text": TEXTS[0]}, {"text": "   "}, {"text": TEXTS[1]}]

    response = client.post("/v1/batch", json={"items": items}, headers=AUTH)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"
    assert "items.1.text" in response.json()["error"]["message"]  # which item, which field
    assert await _jobs(session_factory) == 0
    assert analyze.started == 0


@pytest.mark.parametrize(
    "body",
    [
        {"items": []},  # at least one review
        {"items": [{"text": "ok"}] * 1001},  # at most 1,000 (SPEC §2)
        {"items": [{"text": "ok", "rating": 5}]},  # unknown field in an item
        {"items": [{"text": "ok"}], "callback_url": "https://example.com"},  # unknown field
        {"items": [{"text": "x" * 2001}]},  # each item has the /v1/analyze limits
        {"reviews": [{"text": "ok"}]},
    ],
    ids=["empty", "too-many", "item-extra-field", "extra-field", "text-too-long", "no-items"],
)
async def test_invalid_batches_are_422(
    client: TestClient, session_factory: async_sessionmaker[AsyncSession], body: dict[str, Any]
) -> None:
    response = client.post("/v1/batch", json=body, headers=AUTH)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"
    assert await _jobs(session_factory) == 0


def test_1000_items_are_accepted(client: TestClient) -> None:
    response = client.post("/v1/batch", json={"items": [{"text": "ok"}] * 1000}, headers=AUTH)

    # Only the limit is tested: the job is not awaited (closing the client cancels it).
    assert response.status_code == 202


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/batch"),
        ("GET", "/v1/batch/00000000-0000-0000-0000-000000000000"),
        ("GET", "/v1/batch/00000000-0000-0000-0000-000000000000/results"),
    ],
)
def test_batch_endpoints_need_an_api_key(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, json={"items": [{"text": "ok"}]})

    assert response.status_code == 401
    assert _code(response.json()) == "unauthorized"


def test_without_a_model_a_batch_is_503(
    database_url: str, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    # No GOOGLE_API_KEY (local dev): like /v1/analyze, refused instead of failing every item.
    with TestClient(create_app(_settings(database_url))) as client:
        response = client.post("/v1/batch", json={"items": [{"text": "ok"}]}, headers=AUTH)

    assert response.status_code == 503
    assert _code(response.json()) == "llm_unavailable"


# --- GET /v1/batch/{job_id} --------------------------------------------------------------


def test_a_finished_job_reports_its_counts_and_results_url(client: TestClient) -> None:
    job_id = _submit(client, TEXTS)
    _wait_for_jobs(client)

    response = client.get(f"/v1/batch/{job_id}", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "job_id", "status", "total", "succeeded", "failed", "created_at", "finished_at",
        "results_url",
    }  # fmt: skip
    assert (body["job_id"], body["status"]) == (job_id, "completed")
    assert (body["total"], body["succeeded"], body["failed"]) == (20, 18, 2)
    assert body["finished_at"] is not None
    assert body["results_url"] == f"/v1/batch/{job_id}/results"


def test_a_running_job_has_no_results_url_yet(
    database_url: str, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    gate = asyncio.Event()  # the model answers only once it is set
    with _client(database_url, ScriptedAnalyze(gate=gate)) as client:
        assert client.portal is not None
        job_id = _submit(client, TEXTS[:2])

        body = client.get(f"/v1/batch/{job_id}", headers=AUTH).json()

        assert body["status"] in {"pending", "running"}
        assert (body["succeeded"], body["failed"], body["finished_at"]) == (0, 0, None)
        assert body["results_url"] is None
        client.portal.call(gate.set)  # in the app's loop: asyncio objects are not thread-safe
        _wait_for_jobs(client)


def test_an_unknown_job_is_404(client: TestClient) -> None:
    response = client.get(f"/v1/batch/{uuid.uuid4()}", headers=AUTH)

    assert response.status_code == 404
    assert _code(response.json()) == "not_found"


def test_a_malformed_job_id_is_422(client: TestClient) -> None:
    response = client.get("/v1/batch/not-a-uuid", headers=AUTH)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"


# --- GET /v1/batch/{job_id}/results ------------------------------------------------------


def test_results_come_in_request_order_with_failures_in_place(client: TestClient) -> None:
    job_id = _submit(client, TEXTS)
    _wait_for_jobs(client)

    response = client.get(f"/v1/batch/{job_id}/results", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert (body["job_id"], body["total"], body["offset"], body["limit"]) == (job_id, 20, 0, 100)
    assert body["next_offset"] is None
    items = body["items"]
    assert [item["position"] for item in items] == list(range(20))

    ok = items[0]
    assert (ok["status"], ok["error_code"]) == ("succeeded", None)
    assert set(ok["result"]) == {
        "review_id", "aspects", "urgency", "route_to", "model", "prompt_version",
    }  # fmt: skip
    assert ok["result"]["aspects"][0] == {
        "aspect": "DESIGN",
        "sentiment": "positive",
        "evidence": "Máy đẹp",
    }
    assert (ok["result"]["model"], ok["result"]["prompt_version"]) == ("gemini-3.1-flash-lite", 3)

    assert (items[3]["status"], items[3]["result"], items[3]["error_code"]) == (
        "failed",
        None,
        "llm_unavailable",
    )
    assert (items[11]["status"], items[11]["error_code"]) == ("failed", "llm_invalid_output")


def test_results_are_paged(client: TestClient) -> None:
    job_id = _submit(client, TEXTS)
    _wait_for_jobs(client)

    first = client.get(f"/v1/batch/{job_id}/results?limit=8", headers=AUTH).json()
    second = client.get(f"/v1/batch/{job_id}/results?offset=16&limit=8", headers=AUTH).json()

    assert [item["position"] for item in first["items"]] == list(range(8))
    assert first["next_offset"] == 8
    assert [item["position"] for item in second["items"]] == [16, 17, 18, 19]
    assert second["next_offset"] is None


@pytest.mark.parametrize("query", ["limit=0", "limit=1001", "offset=-1"])
def test_out_of_range_paging_is_422(client: TestClient, query: str) -> None:
    job_id = _submit(client, TEXTS[:1])
    _wait_for_jobs(client)

    response = client.get(f"/v1/batch/{job_id}/results?{query}", headers=AUTH)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"


def test_results_of_an_unknown_job_are_404(client: TestClient) -> None:
    response = client.get(f"/v1/batch/{uuid.uuid4()}/results", headers=AUTH)

    assert response.status_code == 404
    assert _code(response.json()) == "not_found"


# --- Lifespan ----------------------------------------------------------------------------


async def test_startup_fails_the_jobs_of_the_previous_process(
    database_url: str, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    async with session_factory() as session:
        lost = await repo.create_batch_job(session, total=2)
        await repo.start_batch_job(session, lost.id)
        await session.commit()
        lost_id = lost.id

    with _client(database_url, ScriptedAnalyze()):
        pass

    async with session_factory() as session:
        job = await repo.get_batch_job(session, lost_id)
        assert job is not None
        assert job.status == JobStatus.FAILED


def test_the_endpoints_are_documented(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert "202" in paths["/v1/batch"]["post"]["responses"]
    assert "404" in paths["/v1/batch/{job_id}"]["get"]["responses"]
    assert "404" in paths["/v1/batch/{job_id}/results"]["get"]["responses"]
