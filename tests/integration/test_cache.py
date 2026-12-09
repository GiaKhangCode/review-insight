"""Exact-match cache (T14): a stored answer is returned without calling the model."""

import dataclasses
import statistics
import time
import unicodedata
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import RESULT, TEXT, FakeAnalyze, make_analysis

from review_insight.config import Settings
from review_insight.db.models import Analysis as AnalysisRow
from review_insight.llm.errors import LLMUnavailable
from review_insight.main import create_app
from review_insight.services.analysis_service import AnalysisService

pytestmark = pytest.mark.integration

PRIMARY = "gemini-3.1-flash-lite"
FALLBACK = "gemini-3.5-flash-lite"


def _service(
    analyze: FakeAnalyze, *, prompt_version: int = 2, fewshot: str = "none"
) -> AnalysisService:
    return AnalysisService(
        analyze=analyze,
        prompt_name="analyze_review",
        prompt_version=prompt_version,
        fewshot=fewshot,
        cache_model=PRIMARY,
    )


async def _rows(factory: async_sessionmaker[AsyncSession]) -> int:
    async with factory() as session:
        return int(await session.scalar(select(func.count()).select_from(AnalysisRow)) or 0)


# --- Service -----------------------------------------------------------------------------


async def test_a_repeated_review_is_answered_from_storage_without_a_model_call(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(make_analysis())
    service = _service(analyze)

    async with session_factory() as session:
        first = await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        second = await service.analyze(session, text=TEXT, source="api")

    assert len(analyze.texts) == 1  # the model was called once
    assert (first.cached, second.cached) == (False, True)
    assert second.review_id == first.review_id
    assert second.analysis_id == first.analysis_id  # the stored row, not a new one
    assert second.result == RESULT
    assert (second.model, second.prompt_version) == (PRIMARY, 2)
    # This request made no model call: no model time, and no trace to point at.
    assert (second.latency_ms, second.trace_id) == (0, None)


async def test_the_key_uses_the_normalized_text(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Same review typed with other whitespace or another Unicode form: same hash.
    analyze = FakeAnalyze(make_analysis())
    service = _service(analyze)

    async with session_factory() as session:
        await service.analyze(session, text=TEXT, source="api")
    for variant in (f"  {TEXT}  ", TEXT.replace(" ", "  "), unicodedata.normalize("NFD", TEXT)):
        async with session_factory() as session:
            outcome = await service.analyze(session, text=variant, source="api")
        assert outcome.cached, variant

    assert len(analyze.texts) == 1


@pytest.mark.parametrize("change", [{"prompt_version": 3}, {"fewshot": "static"}])
async def test_another_prompt_version_or_strategy_is_a_miss(
    session_factory: async_sessionmaker[AsyncSession], change: dict[str, object]
) -> None:
    # Each analysis carries the strategy its service really used, as the analyzer does.
    strategy = change.get("fewshot")
    zero_shot = FakeAnalyze(make_analysis())
    other = FakeAnalyze(dataclasses.replace(make_analysis(), fewshot=strategy))

    async with session_factory() as session:
        await _service(zero_shot).analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        outcome = await _service(other, **change).analyze(  # type: ignore[arg-type]
            session, text=TEXT, source="api"
        )

    assert outcome.cached is False
    assert (len(zero_shot.texts), len(other.texts)) == (1, 1)
    assert await _rows(session_factory) == 2  # one row per key


async def test_an_answer_from_the_fallback_model_is_not_served_from_the_cache(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # The fallback answered while the primary was down. The next identical request tries
    # the primary again instead of serving the degraded answer forever; the primary's
    # answer is then the one that gets reused.
    analyze = FakeAnalyze(make_analysis(model=FALLBACK), make_analysis(model=PRIMARY))
    service = _service(analyze)

    async with session_factory() as session:
        first = await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        second = await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        third = await service.analyze(session, text=TEXT, source="api")

    assert (first.model, first.cached) == (FALLBACK, False)
    assert (second.model, second.cached) == (PRIMARY, False)
    assert (third.model, third.cached) == (PRIMARY, True)
    assert len(analyze.texts) == 2


async def test_a_failed_analysis_is_not_cached(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(LLMUnavailable("both models down"), make_analysis())
    service = _service(analyze)

    async with session_factory() as session:
        with pytest.raises(LLMUnavailable):
            await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        outcome = await service.analyze(session, text=TEXT, source="api")

    assert outcome.cached is False  # the second request reached the model
    assert len(analyze.texts) == 2


async def _stored_fewshot(factory: async_sessionmaker[AsyncSession]) -> list[str]:
    async with factory() as session:
        return list((await session.scalars(select(AnalysisRow.fewshot))).all())


async def test_the_strategy_actually_used_is_stored(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Configured dynamic, but this answer was made with static examples (the query
    # embedding failed). It is stored as static, so it says how it was produced...
    degraded = dataclasses.replace(make_analysis(), fewshot="static")
    analyze = FakeAnalyze(degraded, dataclasses.replace(make_analysis(), fewshot="dynamic"))
    service = _service(analyze, fewshot="dynamic")

    async with session_factory() as session:
        first = await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        second = await service.analyze(session, text=TEXT, source="api")
    async with session_factory() as session:
        third = await service.analyze(session, text=TEXT, source="api")

    # ...and, like a fallback model's answer, it is not reused for dynamic lookups.
    assert (first.cached, second.cached, third.cached) == (False, False, True)
    assert len(analyze.texts) == 2
    assert sorted(await _stored_fewshot(session_factory)) == ["dynamic", "static"]


async def test_a_zero_shot_answer_is_stored_as_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(make_analysis())  # fewshot None: a zero-shot prompt

    async with session_factory() as session:
        await _service(analyze).analyze(session, text=TEXT, source="api")

    assert await _stored_fewshot(session_factory) == ["none"]


# --- API ---------------------------------------------------------------------------------

API_KEY = "test-key-cache-" + "x" * 22
AUTH = {"X-API-Key": API_KEY}


@pytest.fixture
def analyze() -> FakeAnalyze:
    return FakeAnalyze(make_analysis())


@pytest.fixture
def client(
    database_url: str,
    session_factory: async_sessionmaker[AsyncSession],  # empties the tables first
    analyze: FakeAnalyze,
) -> Iterator[TestClient]:
    settings = Settings(
        app_env="ci", log_level="WARNING", database_url=database_url, api_keys=API_KEY
    )
    app = create_app(settings, analysis_service=_service(analyze))
    with TestClient(app) as test_client:
        yield test_client


async def test_the_second_identical_request_says_cached_and_has_no_trace(
    client: TestClient, analyze: FakeAnalyze, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    first = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)
    second = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    assert first.json()["meta"]["cached"] is False
    assert second.status_code == 200
    assert second.json()["meta"] == {
        "model": PRIMARY,
        "prompt_version": 2,
        "cached": True,
        "latency_ms": 0,
    }
    assert second.json()["review_id"] == first.json()["review_id"]
    assert second.json()["aspects"] == first.json()["aspects"]
    assert "X-Trace-ID" not in second.headers
    assert len(analyze.texts) == 1
    assert await _rows(session_factory) == 1


def test_a_cache_hit_is_answered_in_under_100_ms(client: TestClient) -> None:
    # SPEC/T14: server-side latency of a hit, measured around the whole HTTP call (an
    # upper bound of the server time). Median of several hits, after one warm-up.
    client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)
    client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)

    timings = []
    for _ in range(7):
        started = time.perf_counter()
        response = client.post("/v1/analyze", json={"text": TEXT}, headers=AUTH)
        timings.append((time.perf_counter() - started) * 1000)
        assert response.json()["meta"]["cached"] is True

    assert statistics.median(timings) < 100, timings
