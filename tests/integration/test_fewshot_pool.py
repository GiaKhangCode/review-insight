"""Few-shot example pool in Postgres (T13b): upsert from the dataset, load at startup."""

import numpy as np
import pytest
from sqlalchemy import event, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight.data.visfd import AspectLabel, GoldReview
from review_insight.db import repositories as repo
from review_insight.db.models import FewshotExample
from review_insight.domain.enums import Aspect, Sentiment

pytestmark = pytest.mark.integration

MODEL = "gemini-embedding-2"


def _review(
    index: int, text_: str, *labels: tuple[Aspect, Sentiment], n_star: int = 4
) -> GoldReview:
    return GoldReview(
        split="train",
        index=index,
        text=text_,
        n_star=n_star,
        posted_at=None,
        labels=frozenset(AspectLabel(a, s) for a, s in labels),
    )


REVIEWS = [
    _review(7, "pin trâu", (Aspect.BATTERY, Sentiment.POSITIVE)),
    _review(2, "máy lag, giá cao", (Aspect.PERFORMANCE, Sentiment.NEGATIVE),
            (Aspect.PRICE, Sentiment.NEGATIVE), n_star=1),
    _review(5, "hỏi chút", n_star=3),  # no aspect: labels are empty
]  # fmt: skip
VECTORS = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


async def _count(factory: async_sessionmaker[AsyncSession]) -> int:
    async with factory() as session:
        return int(await session.scalar(select(func.count()).select_from(FewshotExample)) or 0)


async def _upload(
    factory: async_sessionmaker[AsyncSession],
    reviews: list[GoldReview] = REVIEWS,
    vectors: np.ndarray = VECTORS,
    model: str = MODEL,
) -> int:
    async with factory() as session:
        written = await repo.upsert_fewshot_examples(
            session, reviews=reviews, vectors=vectors, model=model, chunk_size=2
        )
        await session.commit()
    return written


async def test_the_pool_round_trips_reviews_labels_and_vectors(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    assert await _upload(session_factory) == 3  # written in chunks of 2

    async with session_factory() as session:
        pool = await repo.load_fewshot_pool(session, model=MODEL)

    assert pool is not None
    # Ordered by train index, rows aligned with the vectors.
    assert [r.index for r in pool.reviews] == [2, 5, 7]
    assert pool.index.indices.tolist() == [2, 5, 7]
    by_index = {r.index: r for r in REVIEWS}
    for review in pool.reviews:
        expected = by_index[review.index]
        assert (review.split, review.text, review.n_star, review.labels) == (
            "train",
            expected.text,
            expected.n_star,
            expected.labels,
        )
    np.testing.assert_array_equal(pool.index.vectors, VECTORS[[1, 2, 0]])
    assert pool.index.vectors.dtype == np.float32
    assert pool.index.model == MODEL


async def test_uploading_again_updates_rows_instead_of_duplicating_them(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _upload(session_factory)
    changed = [_review(7, "pin rất trâu", (Aspect.BATTERY, Sentiment.POSITIVE))]

    await _upload(session_factory, changed, np.array([[0.0, 1.0]], dtype=np.float32))

    assert await _count(session_factory) == 3
    async with session_factory() as session:
        pool = await repo.load_fewshot_pool(session, model=MODEL)
    assert pool is not None
    assert {r.index: r.text for r in pool.reviews}[7] == "pin rất trâu"
    np.testing.assert_array_equal(pool.index.vectors[-1], [0.0, 1.0])


async def test_an_empty_pool_loads_as_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # The caller turns this into "run scripts/upload_fewshot_pool.py".
    async with session_factory() as session:
        assert await repo.load_fewshot_pool(session, model=MODEL) is None


async def test_vectors_from_another_model_are_refused(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Query vectors from gemini-embedding-2 against a pool from another model: meaningless.
    await _upload(session_factory, model="text-embedding-004")

    async with session_factory() as session:
        with pytest.raises(ValueError, match="text-embedding-004"):
            await repo.load_fewshot_pool(session, model=MODEL)


async def test_mismatched_vector_sizes_are_refused(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _upload(session_factory)
    async with session_factory() as session:
        await session.execute(
            text("UPDATE fewshot_examples SET embedding = :e WHERE review_index = 5"),
            {"e": np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()},
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ValueError, match="dimension"):
            await repo.load_fewshot_pool(session, model=MODEL)


def test_the_reviews_and_vectors_must_line_up() -> None:
    # A wrong row count would attach every vector to the wrong review, silently.
    with pytest.raises(ValueError, match="3 reviews but 2 vectors"):
        repo.fewshot_rows(REVIEWS, VECTORS[:2], model=MODEL)


async def test_the_database_refuses_a_truncated_vector(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        session.add(
            FewshotExample(
                review_index=1, text="x", n_star=5, labels=[], embedding=b"\x00" * 6,
                embedding_model=MODEL,
            )
        )  # fmt: skip
        with pytest.raises(IntegrityError, match="ck_fewshot_examples_embedding"):
            await session.commit()


async def test_the_pool_is_loaded_in_bounded_chunks(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # One SELECT for all 7,786 rows (96 MB) outlived Supabase's 2-minute statement_timeout
    # from a slow link. Each query now reads at most `chunk_size` rows (keyset pagination).
    await _upload(session_factory)
    selects: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        if statement.lstrip().upper().startswith("SELECT") and "fewshot_examples" in statement:
            selects.append(statement)

    async with session_factory() as session:
        engine = session.bind.sync_engine  # type: ignore[union-attr]
        event.listen(engine, "before_cursor_execute", record)
        try:
            pool = await repo.load_fewshot_pool(session, model=MODEL, chunk_size=2)
        finally:
            event.remove(engine, "before_cursor_execute", record)

    assert pool is not None
    assert [r.index for r in pool.reviews] == [2, 5, 7]  # complete and in order
    np.testing.assert_array_equal(pool.index.vectors, VECTORS[[1, 2, 0]])
    assert len(selects) == 3  # chunks of 2, 1, then an empty one that ends the loop
    assert all("LIMIT" in s.upper() for s in selects)
