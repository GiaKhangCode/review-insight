"""Repositories against a real Postgres: round trips, idempotency, concurrency, constraints."""

import asyncio
import hashlib
import unicodedata
import uuid
from decimal import Decimal

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight.db import repositories as repo
from review_insight.db.models import Analysis, AnalysisAspect, BatchJob, JobStatus, Review
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult, AspectSentiment
from review_insight.llm.pricing import TokenUsage

pytestmark = pytest.mark.integration

TEXT = "Máy đẹp, pin trâu nhưng shop giao chậm"
RESULT = AnalysisResult(
    aspects=[
        AspectSentiment(aspect=Aspect.DESIGN, sentiment=Sentiment.POSITIVE, evidence="Máy đẹp"),
        AspectSentiment(aspect=Aspect.BATTERY, sentiment=Sentiment.POSITIVE, evidence="pin trâu"),
        AspectSentiment(
            aspect=Aspect.SER_ACC, sentiment=Sentiment.NEGATIVE, evidence="shop giao chậm"
        ),
    ],
    urgency=Urgency.MEDIUM,
    route_to=Route.CUSTOMER_SERVICE,
)
KEY = {"model": "gemini-3.1-flash-lite", "prompt_version": 3, "fewshot": "dynamic"}


async def _count(session: AsyncSession, model: type[object]) -> int:
    return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def _save(session: AsyncSession, review: Review, **overrides: object) -> Analysis:
    fields: dict[str, object] = {
        "review_id": review.id,
        "result": RESULT,
        "prompt_name": "analyze_review",
        "usage": TokenUsage(input_tokens=812, output_tokens=95),
        "cost_usd": 0.000345,
        "latency_ms": 840.6,
        "langfuse_trace_id": "trace-1",
        **KEY,
        **overrides,
    }
    return await repo.save_analysis(session, **fields)  # type: ignore[arg-type]


# --- Reviews -----------------------------------------------------------------------------


def test_the_text_hash_is_sha256_of_the_normalized_text() -> None:
    # The T14 cache key: whitespace and Unicode form differences are the same review.
    expected = hashlib.sha256("pin trâu".encode()).hexdigest()

    assert repo.text_hash("pin trâu") == expected
    assert repo.text_hash("  pin \n trâu ") == expected
    assert repo.text_hash(unicodedata.normalize("NFD", "pin trâu")) == expected
    assert repo.text_hash("Pin trâu") != expected  # case is kept: it can carry meaning


async def test_a_new_review_is_stored_with_a_db_timestamp(session: AsyncSession) -> None:
    review = await repo.get_or_create_review(
        session, text=TEXT, source="shopee", product_id="ip15-128"
    )
    await session.commit()

    assert isinstance(review.id, uuid.UUID)
    assert (review.text, review.source, review.product_id) == (TEXT, "shopee", "ip15-128")
    assert review.text_hash == repo.text_hash(TEXT)
    assert review.created_at.tzinfo is not None  # timestamptz, set by the database


async def test_the_same_text_is_stored_once(session: AsyncSession) -> None:
    first = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    # Same review after normalization, sent again from another channel.
    again = await repo.get_or_create_review(session, text=f"  {TEXT}\n", source="api")
    await session.commit()

    assert again.id == first.id
    assert again.source == "shopee"  # the first writer's metadata is kept
    assert await _count(session, Review) == 1


async def test_concurrent_requests_for_one_text_create_one_review(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Two API requests with the same text at the same moment, each in its own session:
    # a check-then-insert would race; INSERT ... ON CONFLICT DO NOTHING cannot.
    async def create() -> uuid.UUID:
        async with session_factory() as session:
            review = await repo.get_or_create_review(session, text=TEXT, source="api")
            await session.commit()
            return review.id

    ids = await asyncio.gather(*(create() for _ in range(5)))

    assert len(set(ids)) == 1
    async with session_factory() as session:
        assert await _count(session, Review) == 1


# --- Analyses ----------------------------------------------------------------------------


async def test_an_analysis_round_trips_with_its_aspects(session: AsyncSession) -> None:
    review = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    await _save(session, review)
    await session.commit()

    found = await repo.find_analysis(session, text_hash=repo.text_hash(TEXT), **KEY)

    assert found is not None
    assert AnalysisResult.model_validate(found.result) == RESULT  # jsonb keeps the evidence
    assert (found.urgency, found.route_to) == ("medium", "customer_service")
    assert {(a.aspect, a.sentiment) for a in found.aspects} == {
        ("DESIGN", "positive"),
        ("BATTERY", "positive"),
        ("SER&ACC", "negative"),
    }
    assert (found.input_tokens, found.output_tokens, found.latency_ms) == (812, 95, 841)
    assert found.cost_usd == Decimal("0.00034500")  # exact decimal, 8 places
    assert found.langfuse_trace_id == "trace-1"


@pytest.mark.parametrize(
    "other",
    [
        {"model": "gemini-3.5-flash-lite"},
        {"prompt_version": 2},
        {"fewshot": "static"},
    ],
)
async def test_a_different_model_prompt_or_strategy_is_a_miss(
    session: AsyncSession, other: dict[str, object]
) -> None:
    review = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    await _save(session, review)
    await session.commit()

    key = KEY | other
    assert await repo.find_analysis(session, text_hash=repo.text_hash(TEXT), **key) is None  # type: ignore[arg-type]


async def test_an_unknown_text_is_a_miss(session: AsyncSession) -> None:
    assert await repo.find_analysis(session, text_hash=repo.text_hash("never seen"), **KEY) is None


async def test_saving_the_same_analysis_twice_keeps_the_first(session: AsyncSession) -> None:
    # Two identical requests that both missed the cache: the second save must not fail,
    # duplicate the aspects, or overwrite the first answer.
    review = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    first = await _save(session, review)
    other = AnalysisResult(aspects=[], urgency=Urgency.LOW, route_to=Route.NONE)
    second = await _save(session, review, result=other, langfuse_trace_id="trace-2")
    await session.commit()

    assert second.id == first.id
    assert second.langfuse_trace_id == "trace-1"
    assert await _count(session, Analysis) == 1
    assert await _count(session, AnalysisAspect) == 3


async def test_an_analysis_without_aspects_has_no_aspect_rows(session: AsyncSession) -> None:
    review = await repo.get_or_create_review(session, text="đặt hàng hôm qua", source="api")
    empty = AnalysisResult(aspects=[], urgency=Urgency.LOW, route_to=Route.NONE)
    await _save(session, review, result=empty)
    await session.commit()

    found = await repo.find_analysis(session, text_hash=repo.text_hash("đặt hàng hôm qua"), **KEY)
    assert found is not None and found.aspects == []
    assert await _count(session, AnalysisAspect) == 0


async def test_deleting_a_review_deletes_its_analyses_and_aspects(session: AsyncSession) -> None:
    review = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    await _save(session, review)
    await session.commit()

    await session.delete(review)
    await session.commit()

    assert await _count(session, Analysis) == 0
    assert await _count(session, AnalysisAspect) == 0


# --- The database enforces the contract too ----------------------------------------------


async def test_the_database_rejects_a_label_outside_the_contract(session: AsyncSession) -> None:
    # Defense in depth: code that bypasses Pydantic still cannot store an unknown label.
    review = await repo.get_or_create_review(session, text=TEXT, source="shopee")
    session.add(
        Analysis(
            review_id=review.id, model="m", prompt_name="p", prompt_version=1, fewshot="none",
            result={}, urgency="urgent", route_to="none", input_tokens=0, output_tokens=0,
            cost_usd=Decimal(0), latency_ms=0,
        )
    )  # fmt: skip

    with pytest.raises(IntegrityError, match="ck_analyses_urgency"):
        await session.commit()


async def test_the_database_rejects_a_malformed_text_hash(session: AsyncSession) -> None:
    session.add(Review(text="x", text_hash="not-a-sha256", source="api"))

    with pytest.raises(IntegrityError, match="ck_reviews_text_hash"):
        await session.commit()


# --- Batch jobs --------------------------------------------------------------------------


async def test_a_new_batch_job_is_pending_with_zero_counts(session: AsyncSession) -> None:
    job = await repo.create_batch_job(session, total=20)
    await session.commit()

    found = await repo.get_batch_job(session, job.id)
    assert found is not None
    assert (found.status, found.total, found.succeeded, found.failed) == ("pending", 20, 0, 0)
    assert found.finished_at is None


async def test_an_unknown_batch_job_is_none(session: AsyncSession) -> None:
    assert await repo.get_batch_job(session, uuid.uuid4()) is None


async def test_concurrent_item_results_are_all_counted(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Workers finish items at the same time. A read-modify-write in Python would lose
    # updates; UPDATE ... SET succeeded = succeeded + 1 is atomic in the database.
    async with session_factory() as session:
        job = await repo.create_batch_job(session, total=20)
        await repo.start_batch_job(session, job.id)
        await session.commit()

    async def record(ok: bool) -> None:
        async with session_factory() as session:
            await repo.record_batch_item(session, job.id, ok=ok)
            await session.commit()

    await asyncio.gather(*(record(ok=i % 10 != 0) for i in range(20)))

    async with session_factory() as session:
        found = await repo.get_batch_job(session, job.id)
        assert found is not None
        assert (found.status, found.succeeded, found.failed) == ("running", 18, 2)


async def test_finishing_a_job_marks_it_completed(session: AsyncSession) -> None:
    job = await repo.create_batch_job(session, total=1)
    await repo.start_batch_job(session, job.id)
    await repo.record_batch_item(session, job.id, ok=False)
    await repo.finish_batch_job(session, job.id)
    await session.commit()

    found = await repo.get_batch_job(session, job.id)
    assert found is not None
    # Completed even though its only item failed: the job ran to the end.
    assert (found.status, found.failed) == (JobStatus.COMPLETED, 1)
    assert found.finished_at is not None


async def test_counts_cannot_exceed_the_total(session: AsyncSession) -> None:
    job = await repo.create_batch_job(session, total=1)
    await repo.record_batch_item(session, job.id, ok=True)

    with pytest.raises(IntegrityError, match="ck_batch_jobs_counts"):
        await repo.record_batch_item(session, job.id, ok=True)


async def test_jobs_interrupted_by_a_restart_are_marked_failed(session: AsyncSession) -> None:
    # SPEC §5: jobs run in-process, so a restart loses them; at startup they are failed.
    pending = await repo.create_batch_job(session, total=3)
    running = await repo.create_batch_job(session, total=3)
    done = await repo.create_batch_job(session, total=3)
    await repo.start_batch_job(session, running.id)
    await repo.finish_batch_job(session, done.id)
    await session.commit()

    count = await repo.fail_interrupted_batch_jobs(session)
    await session.commit()

    assert count == 2
    statuses = dict((await session.execute(select(BatchJob.id, BatchJob.status))).all())
    assert statuses == {pending.id: "failed", running.id: "failed", done.id: "completed"}
