"""Repository functions: the only code that writes SQL for the app's tables.

Each takes an `AsyncSession` and never commits: the caller (a service, T13+) owns the
transaction, so several repository calls succeed or fail together.

Concurrency is left to the database, never to a Python check-then-act:
- `INSERT ... ON CONFLICT DO NOTHING` for "create unless it exists" (reviews, analyses);
- `UPDATE ... SET n = n + 1` for counters (batch jobs).
"""

import hashlib
import uuid
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, cast

from sqlalchemy import CursorResult, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.sql import func

from review_insight.db.models import Analysis, AnalysisAspect, BatchJob, JobStatus, Review
from review_insight.domain.grounding import normalize_text
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.pricing import TokenUsage

_COST_QUANTUM = Decimal("0.00000001")  # NUMERIC(12, 8)


def text_hash(text: str) -> str:
    """sha256 hex of the normalized text (NFC, single spaces, trimmed): the cache key.

    Case is kept: "PIN TỆ" and "pin tệ" may be analyzed differently, so they are not merged.
    """
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


# --- Reviews -----------------------------------------------------------------------------


async def get_or_create_review(
    session: AsyncSession, *, text: str, source: str, product_id: str | None = None
) -> Review:
    """The stored review with this text, created if new. Safe under concurrent requests.

    The text is stored as the customer wrote it (evidence is checked against it); only the
    hash is normalized. If the text exists, the first writer's source and product_id stay.
    """
    key = text_hash(text)
    await session.execute(
        pg_insert(Review)
        .values(id=uuid.uuid4(), text=text, text_hash=key, source=source, product_id=product_id)
        # A concurrent insert of the same hash waits for the other transaction, then
        # does nothing instead of failing on the unique constraint.
        .on_conflict_do_nothing(index_elements=[Review.text_hash])
    )
    review = await session.scalar(select(Review).where(Review.text_hash == key))
    if review is None:  # pragma: no cover - only if the row was deleted in between
        raise RuntimeError(f"review {key} vanished right after insert")
    return review


# --- Analyses ----------------------------------------------------------------------------


def _analysis_key(model: str, prompt_version: int, fewshot: str) -> list[Any]:
    return [
        Analysis.model == model,
        Analysis.prompt_version == prompt_version,
        Analysis.fewshot == fewshot,
    ]


async def find_analysis(
    session: AsyncSession, *, text_hash: str, model: str, prompt_version: int, fewshot: str
) -> Analysis | None:
    """The stored analysis for this cache key (T14), with its aspects loaded, or None."""
    return await session.scalar(
        select(Analysis)
        .join(Review)
        .where(Review.text_hash == text_hash, *_analysis_key(model, prompt_version, fewshot))
        .options(selectinload(Analysis.aspects))
    )


def _money(value: float | Decimal) -> Decimal:
    # Through str: Decimal(0.1) would keep the float's binary error (0.1000000000000000055...).
    return Decimal(str(value)).quantize(_COST_QUANTUM)


async def save_analysis(
    session: AsyncSession,
    *,
    review_id: uuid.UUID,
    result: AnalysisResult,
    model: str,
    prompt_name: str,
    prompt_version: int,
    fewshot: str,
    usage: TokenUsage,
    cost_usd: float | Decimal,
    latency_ms: float,
    langfuse_trace_id: str | None,
) -> Analysis:
    """Store an analysis and its flattened aspects; idempotent per cache key.

    If the same key is already stored (two identical requests that both missed the
    cache), the first answer is kept and returned: no error, no duplicated aspects.
    """
    values: Mapping[str, Any] = {
        "id": uuid.uuid4(),
        "review_id": review_id,
        "model": model,
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
        "fewshot": fewshot,
        "result": result.model_dump(mode="json"),  # the API response, evidence included
        "urgency": result.urgency.value,
        "route_to": result.route_to.value,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": _money(cost_usd),
        "latency_ms": round(latency_ms),
        "langfuse_trace_id": langfuse_trace_id,
    }
    inserted = await session.scalar(
        pg_insert(Analysis)
        .values(**values)
        .on_conflict_do_nothing(constraint="uq_analyses_review_id_model_prompt_version_fewshot")
        .returning(Analysis.id)  # None when the row already existed
    )
    if inserted is not None and result.aspects:
        await session.execute(
            insert(AnalysisAspect),
            [
                {
                    "analysis_id": inserted,
                    "aspect": item.aspect.value,
                    "sentiment": item.sentiment.value,
                }
                for item in result.aspects
            ],
        )

    stored = await session.scalar(
        select(Analysis)
        .where(Analysis.review_id == review_id, *_analysis_key(model, prompt_version, fewshot))
        .options(selectinload(Analysis.aspects))
        .execution_options(populate_existing=True)
    )
    if stored is None:  # pragma: no cover - only if the row was deleted in between
        raise RuntimeError("analysis vanished right after insert")
    return stored


# --- Batch jobs --------------------------------------------------------------------------


async def create_batch_job(session: AsyncSession, *, total: int) -> BatchJob:
    job = BatchJob(total=total, status=JobStatus.PENDING.value, succeeded=0, failed=0)
    session.add(job)
    await session.flush()  # INSERT now; server defaults (created_at) come back via RETURNING
    return job


async def get_batch_job(session: AsyncSession, job_id: uuid.UUID) -> BatchJob | None:
    # populate_existing: counters change through UPDATE statements, so an object already
    # in this session's identity map may be stale.
    return await session.get(BatchJob, job_id, populate_existing=True)


async def start_batch_job(session: AsyncSession, job_id: uuid.UUID) -> None:
    await session.execute(
        update(BatchJob)
        .where(BatchJob.id == job_id, BatchJob.status == JobStatus.PENDING.value)
        .values(status=JobStatus.RUNNING.value)
    )


async def record_batch_item(session: AsyncSession, job_id: uuid.UUID, *, ok: bool) -> None:
    """Count one finished item. Atomic in the database, so concurrent workers lose nothing."""
    column = BatchJob.succeeded if ok else BatchJob.failed
    await session.execute(
        update(BatchJob).where(BatchJob.id == job_id).values({column: column + 1})
    )


async def finish_batch_job(session: AsyncSession, job_id: uuid.UUID) -> None:
    """The job ran to the end; item failures are in `failed`, not in the status."""
    await session.execute(
        update(BatchJob)
        .where(BatchJob.id == job_id)
        .values(status=JobStatus.COMPLETED.value, finished_at=func.now())
    )


async def fail_interrupted_batch_jobs(session: AsyncSession) -> int:
    """At startup: jobs still pending or running were lost with the previous process
    (SPEC §5, jobs run in-process). Marks them failed and returns how many there were."""
    result = await session.execute(
        update(BatchJob)
        .where(BatchJob.status.in_([JobStatus.PENDING.value, JobStatus.RUNNING.value]))
        .values(status=JobStatus.FAILED.value, finished_at=func.now())
    )
    return cast(CursorResult[Any], result).rowcount
