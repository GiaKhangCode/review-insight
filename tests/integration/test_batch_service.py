"""BatchService against a real Postgres: jobs run in the background, items are bounded by one
semaphore shared by every job, and an item's failure is recorded, never fatal (SPEC §5)."""

import asyncio
import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import RESULT, TEXT, ScriptedAnalyze, distinct_texts

from review_insight.db import repositories as repo
from review_insight.db.models import BatchItem, BatchJob, JobStatus
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable
from review_insight.services.analysis_service import AnalysisService
from review_insight.services.batch_service import BatchInput, BatchService

pytestmark = pytest.mark.integration


def _inputs(texts: list[str]) -> list[BatchInput]:
    return [BatchInput(text=text, source="batch") for text in texts]


def _service(
    analyze: ScriptedAnalyze,
    factory: async_sessionmaker[AsyncSession],
    *,
    concurrency: int = 5,
) -> BatchService:
    analysis = AnalysisService(
        analyze=analyze,
        prompt_name="analyze_review",
        prompt_version=3,
        fewshot="none",
        cache_model="gemini-3.1-flash-lite",
    )
    return BatchService(analysis=analysis, session_factory=factory, concurrency=concurrency)


async def _job(factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID) -> BatchJob:
    async with factory() as session:
        job = await repo.get_batch_job(session, job_id)
        assert job is not None
        return job


async def _error_codes(
    factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID
) -> dict[int, str | None]:
    async with factory() as session:
        rows = await session.execute(
            select(BatchItem.position, BatchItem.error_code).where(BatchItem.job_id == job_id)
        )
        return {position: code for position, code in rows}


async def test_a_job_of_20_with_2_failures_completes_with_both_counted(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    texts = distinct_texts(20)
    analyze = ScriptedAnalyze(
        {
            texts[3]: LLMUnavailable("both models are down"),
            texts[11]: InvalidLLMOutput("schema", "duplicate aspect(s): BATTERY"),
        }
    )
    service = _service(analyze, session_factory)

    job_id = await service.submit(_inputs(texts))
    await service.join()

    job = await _job(session_factory, job_id)
    # Completed: the job ran to the end. Item failures are counted, not fatal.
    assert (job.status, job.total, job.succeeded, job.failed) == ("completed", 20, 18, 2)
    assert job.finished_at is not None
    codes = await _error_codes(session_factory, job_id)
    assert {p: c for p, c in codes.items() if c} == {3: "llm_unavailable", 11: "llm_invalid_output"}

    async with session_factory() as session:
        page = await repo.list_batch_results(session, job_id, offset=0, limit=20)
    assert [item.position for item in page] == list(range(20))
    assert page[0].analysis is not None
    assert AnalysisResult.model_validate(page[0].analysis.result) == RESULT


async def test_an_unexpected_error_fails_only_its_item(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    texts = distinct_texts(3)
    analyze = ScriptedAnalyze({texts[1]: RuntimeError("a bug")})
    service = _service(analyze, session_factory)

    job_id = await service.submit(_inputs(texts))
    await service.join()

    job = await _job(session_factory, job_id)
    assert (job.status, job.succeeded, job.failed) == ("completed", 2, 1)
    assert (await _error_codes(session_factory, job_id))[1] == "internal_error"


async def test_submit_returns_before_the_items_are_analysed(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # POST /v1/batch answers 202 at once; the work happens in the background.
    gate = asyncio.Event()
    service = _service(ScriptedAnalyze(gate=gate), session_factory)

    job_id = await service.submit(_inputs(distinct_texts(3)))

    job = await _job(session_factory, job_id)  # committed: another request can read it
    assert job.status in {"pending", "running"}
    assert (job.total, job.succeeded, job.failed) == (3, 0, 0)

    gate.set()
    await service.join()
    assert (await _job(session_factory, job_id)).succeeded == 3


async def test_concurrency_is_bounded_across_all_jobs(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # One semaphore for the whole app: two jobs together never exceed the limit. The model
    # holds every call until the gate opens, so the limit is reached and held, not timed.
    gate = asyncio.Event()
    analyze = ScriptedAnalyze(gate=gate)
    service = _service(analyze, session_factory, concurrency=3)
    texts = distinct_texts(16)

    first = await service.submit(_inputs(texts[:8]))
    second = await service.submit(_inputs(texts[8:]))
    for _ in range(3):
        await asyncio.wait_for(analyze.calls.get(), timeout=5)
    await asyncio.sleep(0.2)  # time for a 4th call to start, if the limit leaked
    assert (analyze.started, analyze.in_flight) == (3, 3)

    gate.set()
    await service.join()

    assert analyze.started == 16
    assert analyze.max_in_flight == 3
    for job_id in (first, second):
        assert (await _job(session_factory, job_id)).succeeded == 8


async def test_duplicate_texts_in_one_batch_all_succeed(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # The same review twice: both items end up pointing at one stored analysis.
    service = _service(ScriptedAnalyze(), session_factory)

    job_id = await service.submit(_inputs([TEXT, TEXT]))
    await service.join()

    async with session_factory() as session:
        first, second = await repo.list_batch_results(session, job_id, offset=0, limit=2)
    assert first.analysis is not None and second.analysis is not None
    assert first.analysis.id == second.analysis.id
    assert (await _job(session_factory, job_id)).succeeded == 2


async def test_recover_fails_the_jobs_of_a_previous_process(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # SPEC §5 known limitation: jobs run in-process, so a restart loses them.
    async with session_factory() as session:
        lost = await repo.create_batch_job(session, total=2)
        await repo.start_batch_job(session, lost.id)
        await session.commit()
        lost_id = lost.id

    service = _service(ScriptedAnalyze(), session_factory)
    assert await service.recover() == 1

    assert (await _job(session_factory, lost_id)).status == JobStatus.FAILED


async def test_shutdown_cancels_the_jobs_in_progress(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    gate = asyncio.Event()  # never set: the model never answers
    analyze = ScriptedAnalyze(gate=gate)
    service = _service(analyze, session_factory, concurrency=2)

    job_id = await service.submit(_inputs(distinct_texts(4)))
    for _ in range(2):  # both slots taken
        await asyncio.wait_for(analyze.calls.get(), timeout=5)

    await asyncio.wait_for(service.shutdown(), timeout=5)

    assert analyze.in_flight == 0  # the waiting calls were cancelled, not left running
    job = await _job(session_factory, job_id)
    # Not completed: the next startup's recover() marks it failed.
    assert (job.status, job.succeeded, job.failed) == ("running", 0, 0)


async def test_a_job_with_no_items_is_refused(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    service = _service(ScriptedAnalyze(), session_factory)

    with pytest.raises(ValueError, match="at least one"):
        await service.submit([])
