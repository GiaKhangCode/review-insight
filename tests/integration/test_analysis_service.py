"""AnalysisService against a real Postgres: analyze, then persist in one transaction."""

import asyncio
import dataclasses
import uuid
from decimal import Decimal

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import RESULT, TEXT, FakeAnalyze, make_analysis

from review_insight.db.models import Analysis as AnalysisRow
from review_insight.db.models import AnalysisAspect, Review
from review_insight.domain.enums import Route, Urgency
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import Analysis
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable
from review_insight.services.analysis_service import AnalysisService, AnalyzeFn, AnalyzeOutcome

pytestmark = pytest.mark.integration


def _service(analyze: AnalyzeFn) -> AnalysisService:
    return AnalysisService(
        analyze=analyze,
        prompt_name="analyze_review",
        prompt_version=2,
        fewshot="none",
        cache_model="gemini-3.1-flash-lite",
    )


async def _count(session: AsyncSession, model: type[object]) -> int:
    return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def test_an_accepted_analysis_is_returned_and_stored(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(make_analysis())

    async with session_factory() as session:
        outcome = await _service(analyze).analyze(
            session, text=TEXT, source="shopee", product_id="ip15-128"
        )

    assert analyze.texts == [TEXT]
    assert isinstance(outcome.review_id, uuid.UUID)
    assert outcome.result == RESULT
    assert (outcome.model, outcome.prompt_version, outcome.cached) == (
        "gemini-3.1-flash-lite",
        2,
        False,
    )
    assert outcome.latency_ms == 840
    assert outcome.trace_id == "trace-1"

    # Committed: another session (another request) sees every row.
    async with session_factory() as other:
        review = await other.scalar(select(Review))
        row = await other.scalar(select(AnalysisRow))
        assert review is not None and row is not None
        assert row.id == outcome.analysis_id  # a batch item points at this row (T15)
        assert (review.id, review.text, review.source, review.product_id) == (
            outcome.review_id,
            TEXT,
            "shopee",
            "ip15-128",
        )
        assert (row.prompt_name, row.prompt_version, row.fewshot) == ("analyze_review", 2, "none")
        assert (row.input_tokens, row.output_tokens) == (812, 95)
        assert row.cost_usd == Decimal("0.00034500")
        assert row.langfuse_trace_id == "trace-1"
        assert await _count(other, AnalysisAspect) == 2


async def test_the_model_that_served_is_stored_not_the_one_asked_for(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # After a fallback, the answer came from the fallback model: that is what was billed
    # and what the cache key must say.
    analyze = FakeAnalyze(make_analysis(model="gemini-3.5-flash-lite"))

    async with session_factory() as session:
        outcome = await _service(analyze).analyze(session, text=TEXT, source="api")

    assert outcome.model == "gemini-3.5-flash-lite"
    async with session_factory() as other:
        row = await other.scalar(select(AnalysisRow))
        assert row is not None and row.model == "gemini-3.5-flash-lite"


async def test_without_tracing_the_trace_id_is_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(make_analysis(), trace_id=None)

    async with session_factory() as session:
        outcome = await _service(analyze).analyze(session, text=TEXT, source="api")

    assert outcome.trace_id is None


async def test_a_rejected_answer_raises_and_stores_nothing(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(make_analysis(result=None))

    async with session_factory() as session:
        with pytest.raises(InvalidLLMOutput):
            await _service(analyze).analyze(session, text=TEXT, source="api")

    async with session_factory() as other:
        assert await _count(other, Review) == 0
        assert await _count(other, AnalysisRow) == 0


async def test_no_model_answer_raises_and_stores_nothing(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    analyze = FakeAnalyze(LLMUnavailable("both models timed out"))

    async with session_factory() as session:
        with pytest.raises(LLMUnavailable):
            await _service(analyze).analyze(session, text=TEXT, source="api")

    async with session_factory() as other:
        assert await _count(other, Review) == 0


class GatedAnalyze:
    """Answers only once both concurrent requests are in the model call, so both have
    already missed the cache: the race the storage layer must survive."""

    def __init__(self, first: Analysis, second: Analysis) -> None:
        self.answers = {1: (first, "trace-first"), 2: (second, "trace-second")}
        self.calls = 0
        self.both_in = asyncio.Event()

    async def __call__(self, text: str) -> tuple[Analysis, str | None]:
        self.calls += 1
        call = self.calls
        if self.calls == 2:
            self.both_in.set()
        await asyncio.wait_for(self.both_in.wait(), timeout=5)
        if call == 2:
            await asyncio.sleep(0.2)  # the second request saves after the first
        return self.answers[call]


async def _concurrently(
    service: AnalysisService, factory: async_sessionmaker[AsyncSession]
) -> list[AnalyzeOutcome]:
    async def one() -> AnalyzeOutcome:
        async with factory() as session:
            return await service.analyze(session, text=TEXT, source="api")

    return list(await asyncio.gather(one(), one()))


async def test_concurrent_misses_keep_one_review_and_the_first_answer(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Two identical requests that both missed the cache: storage stays idempotent and both
    # callers get the stored answer.
    other_answer = AnalysisResult(aspects=[], urgency=Urgency.LOW, route_to=Route.NONE)
    analyze = GatedAnalyze(make_analysis(), make_analysis(other_answer))

    first, second = await _concurrently(_service(analyze), session_factory)

    assert analyze.calls == 2  # both reached the model
    assert second.review_id == first.review_id
    assert second.analysis_id == first.analysis_id  # both point at the stored row
    assert second.result == first.result == RESULT
    async with session_factory() as other:
        assert await _count(other, Review) == 1
        assert await _count(other, AnalysisRow) == 1


async def test_trace_and_latency_describe_this_request_not_the_stored_one(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # The answer comes from storage, but X-Trace-ID must lead to the trace of the call that
    # just happened, and latency is what this caller waited.
    slower = dataclasses.replace(make_analysis(), latency_ms=2500.0)
    analyze = GatedAnalyze(make_analysis(), slower)

    _, second = await _concurrently(_service(analyze), session_factory)

    assert (second.trace_id, second.latency_ms) == ("trace-second", 2500)
