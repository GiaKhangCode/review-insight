"""Batch jobs (SPEC §5, T15): analyse up to 1,000 reviews in the background.

A job runs in-process as an asyncio task. Every item goes through `AnalysisService`, so it
uses the cache and stores its analysis exactly like POST /v1/analyze. One semaphore,
shared by every job, bounds how many items run at once (`BATCH_CONCURRENCY`): it protects
the model's rate limit and the database pool, however many jobs are submitted.

An item's failure is data, not a job failure: it is stored with an error code and counted
in `failed`, and the job still completes.

Known limitation (SPEC §5): pending items live only in memory, so a restart loses the jobs
in progress. `recover()` marks them failed at startup.
"""

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight.db import repositories as repo
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable
from review_insight.services.analysis_service import AnalysisService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BatchInput:
    """One review of a batch, validated by the API like a POST /v1/analyze body."""

    text: str
    source: str
    product_id: str | None = None


class BatchService:
    def __init__(
        self,
        *,
        analysis: AnalysisService,
        session_factory: async_sessionmaker[AsyncSession],
        concurrency: int,
    ) -> None:
        self._analysis = analysis
        self._sessions = session_factory
        # One for the whole app: two jobs share the limit instead of doubling it.
        self._slots = asyncio.Semaphore(concurrency)
        # Strong references: the event loop keeps only weak ones, so an unreferenced task
        # can be garbage-collected mid-run. Each task removes itself when done.
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(self, items: Sequence[BatchInput]) -> uuid.UUID:
        """Store a pending job with its items, start it in the background, return its id.

        The job is committed before this returns, so GET /v1/batch/{id} finds it at once.
        """
        if not items:
            raise ValueError("a batch needs at least one item")
        async with self._sessions() as session:
            job = await repo.create_batch_job(session, total=len(items))
            job_id = job.id
            await session.commit()

        task = asyncio.create_task(self._run(job_id, list(items)), name=f"batch-{job_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job_id

    async def recover(self) -> int:
        """At startup: fail the jobs a previous process left pending or running."""
        async with self._sessions() as session:
            count = await repo.fail_interrupted_batch_jobs(session)
            await session.commit()
        if count:
            logger.warning("marked %d interrupted batch job(s) as failed", count)
        return count

    async def join(self) -> None:
        """Wait until every job submitted so far has ended."""
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        """Cancel the jobs in progress; the next startup's `recover()` fails them."""
        for task in self._tasks:
            task.cancel()
        await self.join()

    async def _run(self, job_id: uuid.UUID, items: list[BatchInput]) -> None:
        try:
            async with self._sessions() as session:
                await repo.start_batch_job(session, job_id)
                await session.commit()

            # TaskGroup, not gather: if an item cannot even be recorded (database down),
            # the other items are cancelled instead of running on unobserved.
            async with asyncio.TaskGroup() as group:
                for position, item in enumerate(items):
                    group.create_task(self._run_item(job_id, position, item))

            async with self._sessions() as session:
                await repo.finish_batch_job(session, job_id)
                await session.commit()
            logger.info("batch job %s finished (%d items)", job_id, len(items))
        except Exception:
            # Left pending/running: GET shows it unfinished, recover() fails it at startup.
            logger.exception("batch job %s stopped", job_id)

    async def _run_item(self, job_id: uuid.UUID, position: int, item: BatchInput) -> None:
        async with self._slots:
            analysis_id: uuid.UUID | None = None
            error_code: str | None = None
            try:
                # A session per item: a failed item rolls back alone.
                async with self._sessions() as session:
                    outcome = await self._analysis.analyze(
                        session, text=item.text, source=item.source, product_id=item.product_id
                    )
                analysis_id = outcome.analysis_id
            except LLMUnavailable:
                error_code = "llm_unavailable"
            except InvalidLLMOutput:
                error_code = "llm_invalid_output"
            except Exception:
                # Same contract as the API's 500: the code is stored, the details are logged.
                logger.exception("batch job %s item %d failed", job_id, position)
                error_code = "internal_error"

            async with self._sessions() as session:
                await repo.complete_batch_item(
                    session, job_id, position, analysis_id=analysis_id, error_code=error_code
                )
                await session.commit()
