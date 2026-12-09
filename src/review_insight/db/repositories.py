"""Repository functions: the only code that writes SQL for the app's tables.

Each takes an `AsyncSession` and never commits: the caller (a service, T13+) owns the
transaction, so several repository calls succeed or fail together.

Concurrency is left to the database, never to a Python check-then-act:
- `INSERT ... ON CONFLICT DO NOTHING` for "create unless it exists" (reviews, analyses);
- `UPDATE ... SET n = n + 1` for counters (batch jobs);
- `UPDATE ... WHERE <still pending>` so a batch item is completed (and counted) once.
"""

import hashlib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from sqlalchemy import CursorResult, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.sql import func

from review_insight.data.visfd import AspectLabel, GoldReview
from review_insight.db.models import (
    Analysis,
    AnalysisAspect,
    BatchItem,
    BatchJob,
    FewshotExample,
    JobStatus,
    Review,
)
from review_insight.domain.enums import Aspect, Sentiment
from review_insight.domain.grounding import normalize_text
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.fewshot import EmbeddingIndex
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
    """A pending job with one pending item per review, at positions 0..total-1."""
    job = BatchJob(total=total, status=JobStatus.PENDING.value, succeeded=0, failed=0)
    session.add(job)
    await session.flush()  # INSERT now; server defaults (created_at) come back via RETURNING
    if total:
        # One multi-row INSERT (executemany), not `total` ORM objects in the session.
        await session.execute(
            insert(BatchItem), [{"job_id": job.id, "position": i} for i in range(total)]
        )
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


async def complete_batch_item(
    session: AsyncSession,
    job_id: uuid.UUID,
    position: int,
    *,
    analysis_id: uuid.UUID | None = None,
    error_code: str | None = None,
) -> bool:
    """Store one item's outcome and count it on its job, in the caller's transaction.

    Give exactly one of `analysis_id` (succeeded) or `error_code` (failed). Only a pending
    item is completed: a second call changes nothing and returns False, so a retried
    write never counts an item twice.
    """
    if (analysis_id is None) == (error_code is None):
        raise ValueError("give exactly one of analysis_id or error_code")
    result = await session.execute(
        update(BatchItem)
        .where(
            BatchItem.job_id == job_id,
            BatchItem.position == position,
            BatchItem.analysis_id.is_(None),
            BatchItem.error_code.is_(None),
        )
        .values(analysis_id=analysis_id, error_code=error_code)
    )
    if cast(CursorResult[Any], result).rowcount == 0:
        return False
    # Atomic in the database, so concurrent workers lose no count.
    column = BatchJob.succeeded if analysis_id is not None else BatchJob.failed
    await session.execute(
        update(BatchJob).where(BatchJob.id == job_id).values({column: column + 1})
    )
    return True


@dataclass(frozen=True)
class BatchItemResult:
    """One item as GET /v1/batch/{id}/results shows it. Both None: still pending."""

    position: int
    analysis: Analysis | None
    error_code: str | None


async def list_batch_results(
    session: AsyncSession, job_id: uuid.UUID, *, offset: int, limit: int
) -> list[BatchItemResult]:
    """Items `offset`..`offset + limit - 1` of a job, in request order.

    Positions are contiguous from 0, so the page is a range on the primary key
    (job_id, position): an index range scan, not OFFSET's read-and-discard.
    """
    rows = await session.execute(
        select(BatchItem.position, BatchItem.error_code, Analysis)
        .outerjoin(Analysis, Analysis.id == BatchItem.analysis_id)
        .where(
            BatchItem.job_id == job_id,
            BatchItem.position >= offset,
            BatchItem.position < offset + limit,
        )
        .order_by(BatchItem.position)
    )
    return [
        BatchItemResult(position=position, analysis=analysis, error_code=error_code)
        for position, error_code, analysis in rows
    ]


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


# --- Few-shot example pool (T13b) --------------------------------------------------------

# Float32, little-endian: what numpy writes and np.frombuffer reads back without parsing.
_VECTOR_DTYPE = np.dtype("<f4")


@dataclass(frozen=True, eq=False)
class FewshotPool:
    """The pool as the few-shot strategies use it: reviews, and vectors aligned with them."""

    reviews: list[GoldReview]
    index: EmbeddingIndex


def fewshot_rows(
    reviews: Sequence[GoldReview], vectors: npt.NDArray[np.float32], *, model: str
) -> list[dict[str, Any]]:
    """Table rows for reviews[i] with vectors[i]."""
    if len(reviews) != len(vectors):
        # A shift would attach every vector to the wrong review, silently.
        raise ValueError(f"{len(reviews)} reviews but {len(vectors)} vectors")
    return [
        {
            "review_index": review.index,
            "text": review.text,
            "n_star": review.n_star,
            # Sorted: the same labels always serialize the same way.
            "labels": sorted(
                [label.aspect.value, label.sentiment.value] for label in review.labels
            ),
            "embedding": np.asarray(vector, dtype=_VECTOR_DTYPE).tobytes(),
            "embedding_model": model,
        }
        for review, vector in zip(reviews, vectors, strict=True)
    ]


async def upsert_fewshot_examples(
    session: AsyncSession,
    *,
    reviews: Sequence[GoldReview],
    vectors: npt.NDArray[np.float32],
    model: str,
    chunk_size: int = 500,
) -> int:
    """Insert or update pool rows by train index; returns how many were written.

    Chunked: one statement per `chunk_size` rows keeps memory and statement size bounded
    (7,786 rows carry ~96 MB of vectors).
    """
    rows = fewshot_rows(reviews, vectors, model=model)
    for start in range(0, len(rows), chunk_size):
        statement = pg_insert(FewshotExample).values(rows[start : start + chunk_size])
        await session.execute(
            statement.on_conflict_do_update(
                index_elements=[FewshotExample.review_index],
                set_={
                    column: statement.excluded[column]
                    for column in ("text", "n_star", "labels", "embedding", "embedding_model")
                },
            )
        )
    return len(rows)


async def load_fewshot_pool(
    session: AsyncSession, *, model: str, chunk_size: int = 500
) -> FewshotPool | None:
    """The whole pool ordered by train index, or None when it is empty.

    Read in chunks of `chunk_size` rows (~6 MB): one SELECT of all 96 MB outlived
    Supabase's 2-minute statement_timeout over a slow link. Keyset pagination (index >
    last seen), not OFFSET, so every chunk is an index range scan of the same cost.
    """
    rows: list[FewshotExample] = []
    last = -1
    while True:
        chunk = (
            (
                await session.execute(
                    select(FewshotExample)
                    .where(FewshotExample.review_index > last)
                    .order_by(FewshotExample.review_index)
                    .limit(chunk_size)
                )
            )
            .scalars()
            .all()
        )
        if not chunk:
            break
        rows.extend(chunk)
        last = chunk[-1].review_index
    if not rows:
        return None

    models = {row.embedding_model for row in rows}
    if models != {model}:
        raise ValueError(f"the pool holds {sorted(models)} vectors, but queries use {model}")
    dimensions = {len(row.embedding) // _VECTOR_DTYPE.itemsize for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f"the pool mixes vector dimensions {sorted(dimensions)}")

    reviews = [
        GoldReview(
            split="train",
            index=row.review_index,
            text=row.text,
            n_star=row.n_star,
            posted_at=None,  # not needed to show an example
            labels=frozenset(
                AspectLabel(Aspect(aspect), Sentiment(sentiment))
                for aspect, sentiment in row.labels
            ),
        )
        for row in rows
    ]
    vectors = np.stack([np.frombuffer(row.embedding, dtype=_VECTOR_DTYPE) for row in rows])
    index = EmbeddingIndex(
        indices=np.array([row.review_index for row in rows], dtype=np.int64),
        vectors=vectors.astype(np.float32, copy=False),
        model=model,
    )
    return FewshotPool(reviews=reviews, index=index)
