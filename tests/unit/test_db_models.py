"""SQLAlchemy models (SPEC §4.3): checked on the metadata and the Postgres DDL, no database.

Behaviour against a real Postgres (constraints firing, round trips) is covered by
tests/integration/test_repositories.py.
"""

import pytest
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, Table, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from review_insight.db.models import (
    BATCH_ITEM_ERRORS,
    FEWSHOT_STRATEGIES,
    Analysis,
    AnalysisAspect,
    Base,
    BatchItem,
    BatchJob,
    FewshotExample,
    JobStatus,
    Review,
)
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency


def _table(name: str) -> Table:
    return Base.metadata.tables[name]


def _ddl(name: str) -> str:
    return str(CreateTable(_table(name)).compile(dialect=postgresql.dialect()))


def _checks(name: str) -> dict[str, str]:
    """CHECK constraint name -> its SQL, compiled for Postgres."""
    return {
        str(c.name): str(c.sqltext.compile(dialect=postgresql.dialect()))
        for c in _table(name).constraints
        if isinstance(c, CheckConstraint)
    }


# --- Tables and columns ------------------------------------------------------------------


def test_the_spec_tables_exist() -> None:
    assert set(Base.metadata.tables) == {
        "reviews",
        "analyses",
        "analysis_aspects",
        "batch_jobs",
        "batch_items",  # T15: one row per review of a batch job
        "fewshot_examples",  # T13b: the private example pool
    }
    assert Review.__tablename__ == "reviews"
    assert Analysis.__tablename__ == "analyses"
    assert AnalysisAspect.__tablename__ == "analysis_aspects"
    assert BatchJob.__tablename__ == "batch_jobs"
    assert BatchItem.__tablename__ == "batch_items"
    assert FewshotExample.__tablename__ == "fewshot_examples"


@pytest.mark.parametrize(
    ("table", "columns"),
    [
        (
            "reviews",
            {"id", "text", "text_hash", "source", "product_id", "created_at"},
        ),
        (
            "analyses",
            {
                "id", "review_id", "model", "prompt_name", "prompt_version", "fewshot",
                "result", "urgency", "route_to", "input_tokens", "output_tokens", "cost_usd",
                "latency_ms", "langfuse_trace_id", "created_at",
            },
        ),
        ("analysis_aspects", {"analysis_id", "aspect", "sentiment"}),
        (
            "batch_jobs",
            {"id", "status", "total", "succeeded", "failed", "created_at", "finished_at"},
        ),
        ("batch_items", {"job_id", "position", "analysis_id", "error_code"}),
        (
            "fewshot_examples",
            {"review_index", "text", "n_star", "labels", "embedding", "embedding_model"},
        ),
    ],
)  # fmt: skip
def test_columns_match_the_spec(table: str, columns: set[str]) -> None:
    # SPEC §4.3, plus analyses.fewshot (decided in T11: part of the cache key).
    assert set(_table(table).columns.keys()) == columns


@pytest.mark.parametrize(
    ("table", "nullable"),
    [
        ("reviews", {"product_id"}),
        ("analyses", {"langfuse_trace_id"}),  # tracing may be off (no Langfuse keys)
        ("analysis_aspects", set()),
        ("batch_jobs", {"finished_at"}),
        ("batch_items", {"analysis_id", "error_code"}),  # both NULL while pending
        ("fewshot_examples", set()),
    ],
)
def test_only_the_optional_columns_are_nullable(table: str, nullable: set[str]) -> None:
    assert {c.name for c in _table(table).columns if c.nullable} == nullable


def test_postgres_types() -> None:
    reviews, analyses, jobs = _ddl("reviews"), _ddl("analyses"), _ddl("batch_jobs")

    assert "id UUID NOT NULL" in reviews
    assert "text_hash CHAR(64) NOT NULL" in reviews  # sha256 hex: always 64 characters
    assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in reviews
    assert "result JSONB NOT NULL" in analyses  # jsonb: indexable, no duplicate keys
    assert "cost_usd NUMERIC(12, 8) NOT NULL" in analyses  # exact money, not a float
    assert "finished_at TIMESTAMP WITH TIME ZONE" in jobs


def test_created_at_is_set_by_the_database() -> None:
    # One clock (the DB's) for every row, whichever app instance wrote it.
    for name in ("reviews", "analyses", "batch_jobs"):
        default = _table(name).c.created_at.server_default
        assert default is not None, name


def test_new_rows_get_a_uuid_without_a_round_trip() -> None:
    # Generated in Python: the id is known before the INSERT, so related rows can be
    # built in the same transaction.
    for model in (Review, Analysis, BatchJob):
        column = model.__table__.c.id  # type: ignore[attr-defined]
        assert column.primary_key
        assert column.default is not None and column.default.is_callable


# --- Keys --------------------------------------------------------------------------------


def _uniques(name: str) -> list[set[str]]:
    return [
        {c.name for c in constraint.columns}
        for constraint in _table(name).constraints
        if isinstance(constraint, UniqueConstraint)
    ]


def test_a_review_text_is_stored_once() -> None:
    # The exact-match cache (T14) looks reviews up by the hash of the normalized text.
    assert {"text_hash"} in _uniques("reviews")


def test_an_analysis_is_unique_per_review_model_prompt_version_and_fewshot() -> None:
    # The T14 cache key: a change of model, prompt version or few-shot strategy is a miss.
    assert {"review_id", "model", "prompt_version", "fewshot"} in _uniques("analyses")


def test_an_aspect_appears_once_per_analysis() -> None:
    # Same rule as the AnalysisResult contract: one sentiment per aspect.
    primary_key = _table("analysis_aspects").primary_key
    assert {c.name for c in primary_key.columns} == {"analysis_id", "aspect"}


@pytest.mark.parametrize(
    ("table", "column", "target"),
    [("analyses", "review_id", "reviews.id"), ("analysis_aspects", "analysis_id", "analyses.id")],
)
def test_children_are_deleted_with_their_parent(table: str, column: str, target: str) -> None:
    [fk] = [
        c
        for c in _table(table).constraints
        if isinstance(c, ForeignKeyConstraint) and c.column_keys == [column]
    ]
    assert fk.elements[0].target_fullname == target
    assert fk.ondelete == "CASCADE"


def test_insights_filters_are_indexed() -> None:
    # GET /v1/insights filters by date and product_id (T16).
    indexed = {tuple(c.name for c in index.columns) for index in _table("reviews").indexes}
    assert {("created_at",), ("product_id",)} <= indexed


# --- CHECK constraints: closed label sets ------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column", "values"),
    [
        ("analyses", "urgency", [u.value for u in Urgency]),
        ("analyses", "route_to", [r.value for r in Route]),
        ("analyses", "fewshot", list(FEWSHOT_STRATEGIES)),
        ("analysis_aspects", "aspect", [a.value for a in Aspect]),
        ("analysis_aspects", "sentiment", [s.value for s in Sentiment]),
        ("batch_jobs", "status", [s.value for s in JobStatus]),
        ("batch_items", "error_code", list(BATCH_ITEM_ERRORS)),
    ],
)
def test_label_columns_only_accept_their_label_set(
    table: str, column: str, values: list[str]
) -> None:
    # Text + CHECK, not a Postgres ENUM type: adding a label is a one-line migration.
    # Generated from the domain enums, so the DB cannot drift from the contract.
    sql = _checks(table)[f"ck_{table}_{column}"]
    assert column in sql
    for value in values:
        assert f"'{value}'" in sql
    assert "ENUM" not in _ddl(table).upper()


def test_fewshot_strategies_cover_zero_shot() -> None:
    assert FEWSHOT_STRATEGIES == ("none", "static", "dynamic")


@pytest.mark.parametrize(
    ("table", "name"),
    [
        ("reviews", "ck_reviews_text_hash"),  # lowercase hex sha256
        ("analyses", "ck_analyses_prompt_version"),
        ("analyses", "ck_analyses_usage"),  # tokens, cost and latency are never negative
        ("batch_jobs", "ck_batch_jobs_counts"),  # succeeded + failed never exceed total
    ],
)
def test_numbers_and_hashes_are_checked(table: str, name: str) -> None:
    assert name in _checks(table)


def test_every_constraint_has_a_deterministic_name() -> None:
    # Alembic can only drop or alter a constraint it can name; Postgres' generated names
    # differ between databases. The naming convention makes them predictable.
    for table in Base.metadata.tables.values():
        for constraint in table.constraints:
            assert constraint.name, f"unnamed constraint on {table.name}"
        for index in table.indexes:
            assert index.name, f"unnamed index on {table.name}"
    assert _table("reviews").primary_key.name == "pk_reviews"


# --- Few-shot example pool (T13b) --------------------------------------------------------


def test_the_example_pool_is_keyed_by_train_index() -> None:
    primary_key = _table("fewshot_examples").primary_key
    assert [c.name for c in primary_key.columns] == ["review_index"]
    # A train index, not a generated id: the upload is an idempotent upsert by index.
    assert _table("fewshot_examples").c.review_index.autoincrement is False


def test_the_example_pool_types() -> None:
    ddl = _ddl("fewshot_examples")

    assert "review_index INTEGER NOT NULL" in ddl
    assert "labels JSONB NOT NULL" in ddl  # [["BATTERY", "positive"], ...]
    assert "embedding BYTEA NOT NULL" in ddl  # float32 little-endian, 4 bytes per value


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("ck_fewshot_examples_n_star", "n_star BETWEEN 1 AND 5"),
        ("ck_fewshot_examples_review_index", "review_index >= 0"),
        # Whole float32 values only: a truncated vector is refused by the database.
        ("ck_fewshot_examples_embedding", "mod(octet_length(embedding), 4) = 0"),
    ],
)
def test_the_example_pool_is_checked(name: str, fragment: str) -> None:
    assert fragment in _checks("fewshot_examples")[name]


# --- Batch items (T15) -------------------------------------------------------------------


def test_a_batch_item_is_keyed_by_job_and_position() -> None:
    # The position in the request: results come back in the order they were sent.
    primary_key = _table("batch_items").primary_key
    assert [c.name for c in primary_key.columns] == ["job_id", "position"]
    assert _table("batch_items").c.position.autoincrement is False


def _foreign_key(table: str, column: str) -> ForeignKeyConstraint:
    [fk] = [
        c
        for c in _table(table).constraints
        if isinstance(c, ForeignKeyConstraint) and c.column_keys == [column]
    ]
    return fk


def test_batch_items_are_deleted_with_their_job() -> None:
    fk = _foreign_key("batch_items", "job_id")
    assert fk.elements[0].target_fullname == "batch_jobs.id"
    assert fk.ondelete == "CASCADE"


def test_a_successful_item_points_at_its_analysis() -> None:
    # The result is not copied: a cached analysis is shared by every job that sent the text.
    fk = _foreign_key("batch_items", "analysis_id")
    assert fk.elements[0].target_fullname == "analyses.id"


def test_batch_item_error_codes_are_the_api_error_codes() -> None:
    # Same codes as the error envelope (SPEC §5), so a client handles them the same way.
    assert BATCH_ITEM_ERRORS == ("llm_unavailable", "llm_invalid_output", "internal_error")


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("ck_batch_items_position", "position >= 0"),
        # Pending (both NULL), succeeded (analysis_id) or failed (error_code): never both.
        ("ck_batch_items_outcome", "analysis_id IS NULL OR error_code IS NULL"),
    ],
)
def test_batch_items_are_checked(name: str, fragment: str) -> None:
    assert fragment in _checks("batch_items")[name]
