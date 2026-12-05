"""POST /v1/analyze end to end (SPEC §5): HTTP -> service -> real Postgres, fake model."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import TEXT, FakeAnalyze, make_analysis

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.db.models import Analysis as AnalysisRow
from review_insight.db.models import AnalysisAspect, Review
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable
from review_insight.main import create_app
from review_insight.services.analysis_service import AnalysisService

pytestmark = pytest.mark.integration

API_KEY = "test-key-analyze-" + "x" * 20
AUTH = {"X-API-Key": API_KEY}


def _client(database_url: str, analyze: FakeAnalyze) -> TestClient:
    settings = Settings(
        app_env="ci", log_level="WARNING", database_url=database_url, api_keys=API_KEY
    )
    service = AnalysisService(
        analyze=analyze,
        prompt_name="analyze_review",
        prompt_version=2,
        fewshot="none",
        cache_model="gemini-3.1-flash-lite",
    )
    return TestClient(create_app(settings, analysis_service=service))


@pytest.fixture
def analyze() -> FakeAnalyze:
    return FakeAnalyze(make_analysis())


@pytest.fixture
def client(
    database_url: str,
    session_factory: async_sessionmaker[AsyncSession],  # empties the tables first
    analyze: FakeAnalyze,
) -> Iterator[TestClient]:
    with _client(database_url, analyze) as test_client:
        yield test_client


async def _count(factory: async_sessionmaker[AsyncSession], model: type[object]) -> int:
    async with factory() as session:
        return int(await session.scalar(select(func.count()).select_from(model)) or 0)


def _code(response_json: object) -> str:
    return ErrorEnvelope.model_validate(response_json).error.code


# --- Success -----------------------------------------------------------------------------


async def test_a_review_is_analyzed_stored_and_answered_as_the_spec_says(
    client: TestClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    response = client.post(
        "/v1/analyze",
        json={"text": TEXT, "source": "shopee", "product_id": "ip15-128"},
        headers=AUTH,
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"review_id", "aspects", "urgency", "route_to", "meta"}
    assert body["aspects"] == [
        {"aspect": "DESIGN", "sentiment": "positive", "evidence": "Máy đẹp"},
        {"aspect": "SER&ACC", "sentiment": "negative", "evidence": "shop giao chậm"},
    ]
    assert (body["urgency"], body["route_to"]) == ("medium", "customer_service")
    assert body["meta"] == {
        "model": "gemini-3.1-flash-lite",
        "prompt_version": 2,
        "cached": False,
        "latency_ms": 840,
    }
    assert response.headers["X-Trace-ID"] == "trace-1"
    assert response.headers["X-Request-ID"]

    async with session_factory() as session:
        review = await session.scalar(select(Review))
        assert review is not None and str(review.id) == body["review_id"]
        assert (review.source, review.product_id) == ("shopee", "ip15-128")
    assert await _count(session_factory, AnalysisRow) == 1
    assert await _count(session_factory, AnalysisAspect) == 2


@pytest.mark.parametrize("analyze", [FakeAnalyze(make_analysis(), trace_id=None)])
def test_without_tracing_there_is_no_trace_header(client: TestClient) -> None:
    response = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    assert response.status_code == 200
    assert "X-Trace-ID" not in response.headers


async def test_source_defaults_to_api_and_product_id_is_optional(
    client: TestClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    async with session_factory() as session:
        review = await session.scalar(select(Review))
        assert review is not None and (review.source, review.product_id) == ("api", None)


def test_the_text_is_trimmed_before_analysis(client: TestClient, analyze: FakeAnalyze) -> None:
    # SPEC: 1-2,000 characters after trimming; evidence is then checked against this text.
    client.post("/v1/analyze", json={"text": f"  \n{TEXT}\t "}, headers=AUTH)

    assert analyze.texts == [TEXT]


def test_2000_characters_are_accepted(client: TestClient) -> None:
    response = client.post("/v1/analyze", json={"text": "a" * 2000}, headers=AUTH)

    assert response.status_code == 200


# --- Refused before any model call -------------------------------------------------------


def test_a_request_without_an_api_key_is_refused_before_the_model_is_called(
    client: TestClient, analyze: FakeAnalyze
) -> None:
    response = client.post("/v1/analyze", json={"text": TEXT})

    assert response.status_code == 401
    assert _code(response.json()) == "unauthorized"
    assert analyze.texts == []  # no quota spent on unauthenticated traffic


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   \n\t "},  # empty after trimming
        {"text": "a" * 2001},
        {},  # text missing
        {"text": 123},
        {"text": TEXT, "source": ""},
        {"text": TEXT, "source": "s" * 51},
        {"text": TEXT, "product_id": "p" * 101},
        {"text": TEXT, "unexpected": "field"},  # typos fail loudly
    ],
)
def test_invalid_input_is_422_and_never_reaches_the_model(
    client: TestClient, analyze: FakeAnalyze, payload: dict[str, object]
) -> None:
    response = client.post("/v1/analyze", json=payload, headers=AUTH)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"
    assert analyze.texts == []


# --- Model failures ----------------------------------------------------------------------


@pytest.mark.parametrize("analyze", [FakeAnalyze(make_analysis(result=None))])
async def test_a_rejected_answer_is_502_and_stores_nothing(
    client: TestClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    response = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    assert response.status_code == 502
    assert _code(response.json()) == "llm_invalid_output"
    assert await _count(session_factory, Review) == 0


@pytest.mark.parametrize("analyze", [FakeAnalyze(LLMUnavailable("both models timed out"))])
async def test_no_model_answer_is_503_with_retry_after_and_stores_nothing(
    client: TestClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    response = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    assert response.status_code == 503
    assert _code(response.json()) == "llm_unavailable"
    assert response.headers["Retry-After"]
    assert await _count(session_factory, Review) == 0


@pytest.mark.parametrize(
    "analyze", [FakeAnalyze(InvalidLLMOutput("ungrounded", "evidence not found"))]
)
def test_an_invalid_output_raised_by_the_analyzer_is_502(client: TestClient) -> None:
    response = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    assert response.status_code == 502


# --- Contract ----------------------------------------------------------------------------


def test_the_endpoint_is_documented_with_its_schemas_and_auth(client: TestClient) -> None:
    # The frontend generates its types from this (SPEC section 3).
    operation = client.get("/openapi.json").json()["paths"]["/v1/analyze"]["post"]

    assert operation["security"]  # X-API-Key
    assert "requestBody" in operation
    assert "200" in operation["responses"]
