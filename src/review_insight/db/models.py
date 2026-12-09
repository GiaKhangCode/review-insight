"""Database schema (SPEC §4.3) as SQLAlchemy 2 typed declarative models.

- `analyses.result` keeps the whole validated `AnalysisResult` as jsonb (what the API
  returns); `analysis_aspects` flattens its aspects into rows so `/insights` can aggregate
  them in SQL.
- Label columns are text with a CHECK built from the domain enums, not Postgres ENUM types:
  adding a label is a one-line migration, and the DB cannot drift from the contract.
- Every constraint and index has a deterministic name (naming convention below), so
  Alembic migrations can alter or drop it on any database.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CHAR,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency

# Few-shot strategy that produced an analysis; "none" = zero-shot. Part of the cache key.
FEWSHOT_STRATEGIES = ("none", "static", "dynamic")

# Why a batch item failed: the same codes as the API error envelope (SPEC §5).
BATCH_ITEM_ERRORS = ("llm_unavailable", "llm_invalid_output", "internal_error")


class JobStatus(StrEnum):
    """Batch job lifecycle (T15). `completed` even if some items failed: see `failed`."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"  # the job itself failed, e.g. interrupted by a restart


NAMING_CONVENTION = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _one_of(column: str, values: Iterable[str]) -> CheckConstraint:
    """CHECK that `column` holds one of `values` (named ck_<table>_<column>)."""
    allowed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=column)


def _created_at(*, index: bool = False) -> Mapped[datetime]:
    # Set by the database: one clock for every row, whichever app instance wrote it.
    return mapped_column(DateTime(timezone=True), server_default=func.now(), index=index)


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        # sha256 hex of the normalized text: the exact-match cache key (T14).
        CheckConstraint("text_hash ~ '^[0-9a-f]{64}$'", name="text_hash"),
    )

    # Generated in Python, so the id is known before the INSERT.
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    text: Mapped[str] = mapped_column(Text)
    text_hash: Mapped[str] = mapped_column(CHAR(64), unique=True)
    source: Mapped[str] = mapped_column(Text)
    product_id: Mapped[str | None] = mapped_column(Text, index=True)  # /insights filter
    created_at: Mapped[datetime] = _created_at(index=True)  # /insights date filter (T16)

    # lazy="raise": in async code an implicit lazy load fails anyway; this makes every
    # load explicit (selectinload) and the mistake obvious.
    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="review", lazy="raise", passive_deletes=True
    )


class Analysis(Base):
    __tablename__ = "analyses"
    __table_args__ = (
        UniqueConstraint("review_id", "model", "prompt_version", "fewshot"),
        _one_of("urgency", (u.value for u in Urgency)),
        _one_of("route_to", (r.value for r in Route)),
        _one_of("fewshot", FEWSHOT_STRATEGIES),
        CheckConstraint("prompt_version >= 1", name="prompt_version"),
        CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0 AND cost_usd >= 0 AND latency_ms >= 0",
            name="usage",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    review_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("reviews.id", ondelete="CASCADE"))
    model: Mapped[str] = mapped_column(Text)
    prompt_name: Mapped[str] = mapped_column(Text)
    prompt_version: Mapped[int] = mapped_column(Integer)
    fewshot: Mapped[str] = mapped_column(Text)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    urgency: Mapped[str] = mapped_column(Text)
    route_to: Mapped[str] = mapped_column(Text)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    # Exact decimal: summed over thousands of calls, float rounding would drift.
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 8))
    latency_ms: Mapped[int] = mapped_column(Integer)
    langfuse_trace_id: Mapped[str | None] = mapped_column(Text)  # None: tracing off
    created_at: Mapped[datetime] = _created_at()

    review: Mapped[Review] = relationship(back_populates="analyses", lazy="raise")
    aspects: Mapped[list["AnalysisAspect"]] = relationship(
        back_populates="analysis",
        lazy="raise",
        cascade="all, delete-orphan",
        passive_deletes=True,  # let ON DELETE CASCADE do it, without loading the rows
    )


class AnalysisAspect(Base):
    """One (aspect, sentiment) of an analysis, flattened for SQL aggregation."""

    __tablename__ = "analysis_aspects"
    __table_args__ = (
        _one_of("aspect", (a.value for a in Aspect)),
        _one_of("sentiment", (s.value for s in Sentiment)),
    )

    # Composite primary key: one sentiment per aspect, like the AnalysisResult contract.
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True
    )
    aspect: Mapped[str] = mapped_column(Text, primary_key=True)
    sentiment: Mapped[str] = mapped_column(Text)

    analysis: Mapped[Analysis] = relationship(back_populates="aspects", lazy="raise")


class BatchJob(Base):
    __tablename__ = "batch_jobs"
    __table_args__ = (
        _one_of("status", (s.value for s in JobStatus)),
        CheckConstraint(
            "total >= 0 AND succeeded >= 0 AND failed >= 0 AND succeeded + failed <= total",
            name="counts",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    status: Mapped[str] = mapped_column(Text, default=JobStatus.PENDING.value)
    total: Mapped[int] = mapped_column(Integer)
    succeeded: Mapped[int] = mapped_column(Integer, default=0)
    failed: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BatchItem(Base):
    """One review of a batch job (T15): pending, succeeded (analysis_id) or failed (error_code).

    The review text is not stored here: it lives in `reviews` once analysed, and a pending
    item's text is only in memory (jobs in progress are lost on restart, SPEC §5).
    """

    __tablename__ = "batch_items"
    __table_args__ = (
        _one_of("error_code", BATCH_ITEM_ERRORS),
        CheckConstraint("position >= 0", name="position"),
        CheckConstraint("analysis_id IS NULL OR error_code IS NULL", name="outcome"),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("batch_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    # Index in the request: results are returned in the order they were sent.
    position: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    # Not a copy: a cached analysis is shared by every job that sent the same text.
    analysis_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("analyses.id"))
    error_code: Mapped[str | None] = mapped_column(Text)


class FewshotExample(Base):
    """One train review of the few-shot pool (T13b), loaded into memory at startup.

    UIT-ViSFD is not redistributed: the pool lives only in this private database (RLS on,
    filled by scripts/upload_fewshot_pool.py), never in git or the image.
    """

    __tablename__ = "fewshot_examples"
    __table_args__ = (
        CheckConstraint("n_star BETWEEN 1 AND 5", name="n_star"),
        CheckConstraint("review_index >= 0", name="review_index"),
        # Whole float32 values only: a truncated vector is refused. mod(), not %: SQLAlchemy
        # escapes % in literal SQL for some drivers.
        CheckConstraint(
            "octet_length(embedding) > 0 AND mod(octet_length(embedding), 4) = 0", name="embedding"
        ),
    )

    # The train index, not a generated id: uploads are upserts by index.
    review_index: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    text: Mapped[str] = mapped_column(Text)
    n_star: Mapped[int] = mapped_column(SmallInteger)
    labels: Mapped[list[list[str]]] = mapped_column(JSONB)  # [["BATTERY", "positive"], ...]
    # float32 little-endian, as numpy writes it: read back with np.frombuffer, no parsing.
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    embedding_model: Mapped[str] = mapped_column(Text)
