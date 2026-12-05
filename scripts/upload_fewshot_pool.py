"""Upload the few-shot example pool to the database (T13b).

Usage:
    uv run python scripts/upload_fewshot_pool.py --dry-run   # pair and check, write nothing
    uv run python scripts/upload_fewshot_pool.py             # write to DATABASE_URL

The pool is the train split (text, stars, labels) with its embeddings from
data/embeddings/train.npz (scripts/embed_train.py). UIT-ViSFD is not redistributed: the
pool goes only to this project's private database (RLS on), never to git or the image.

The target is DATABASE_URL (the local compose Postgres by default). To fill Supabase, set
DATABASE_URL to it for this one command. The run is one transaction, so a failure leaves
the previous pool untouched; it is read back and checked afterwards. Re-running updates rows
in place (upsert by train index).
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sqlalchemy.engine import make_url

from review_insight.config import Settings
from review_insight.data.visfd import GoldReview, load_split
from review_insight.db import repositories as repo
from review_insight.db.session import build_engine, build_session_factory
from review_insight.llm.fewshot import EmbeddingIndex

RAW_DIR = Path("data/raw/UIT-ViSFD")
EMBEDDINGS = Path("data/embeddings/train.npz")


def pool_from_dataset(
    train: Sequence[GoldReview], index: EmbeddingIndex, *, model: str
) -> tuple[list[GoldReview], npt.NDArray[np.float32]]:
    """Every train review with its own vector, paired by index (never by position)."""
    if index.model != model:
        raise ValueError(f"the embeddings were made with {index.model}, not {model}")
    row_of = {review_index: row for row, review_index in enumerate(index.indices.tolist())}
    train_indices = {review.index for review in train}

    missing = [review.index for review in train if review.index not in row_of]
    if missing:
        raise ValueError(
            f"{len(missing)} train review(s) have no vector (e.g. {missing[:5]}): "
            "rebuild data/embeddings/train.npz with scripts/embed_train.py"
        )
    unknown = sorted(set(row_of) - train_indices)
    if unknown:
        raise ValueError(
            f"{len(unknown)} vector(s) are for reviews not in the train split "
            f"(e.g. {unknown[:5]}): train.npz comes from another dataset version"
        )

    reviews = sorted(train, key=lambda review: review.index)
    vectors = index.vectors[[row_of[review.index] for review in reviews]]
    return reviews, vectors.astype(np.float32, copy=False)


def describe_target(url: str) -> str:
    """host:port/database, never the user or password."""
    parsed = make_url(url)
    return f"{parsed.host}:{parsed.port}/{parsed.database}"


async def _upload(
    settings: Settings, reviews: list[GoldReview], vectors: npt.NDArray[np.float32]
) -> None:
    engine = build_engine(settings.database_url)
    factory = build_session_factory(engine)
    try:
        async with factory() as session:  # one transaction: all rows or none
            await repo.upsert_fewshot_examples(
                session, reviews=reviews, vectors=vectors, model=settings.embedding_model
            )
            await session.commit()
        async with factory() as session:  # read back what the app will load
            pool = await repo.load_fewshot_pool(session, model=settings.embedding_model)
    finally:
        await engine.dispose()

    if pool is None or len(pool.reviews) != len(reviews):
        found = 0 if pool is None else len(pool.reviews)
        sys.exit(f"read back {found} rows, expected {len(reviews)}")
    if not np.array_equal(pool.index.vectors, vectors):
        sys.exit("read back different vectors than were written")
    print(f"verified: {len(pool.reviews)} examples, vectors identical to {EMBEDDINGS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS)
    parser.add_argument("--dry-run", action="store_true", help="pair and check, write nothing")
    args = parser.parse_args()

    settings = Settings()
    train = load_split("train", raw_dir=RAW_DIR)
    index = EmbeddingIndex.load(args.embeddings)
    try:
        reviews, vectors = pool_from_dataset(train, index, model=settings.embedding_model)
    except ValueError as exc:
        sys.exit(str(exc))

    target = describe_target(settings.database_url.get_secret_value())
    megabytes = vectors.nbytes / 1e6
    print(
        f"{len(reviews)} examples x {vectors.shape[1]} dims ({megabytes:.0f} MB of vectors, "
        f"{settings.embedding_model}) -> {target}"
    )
    if args.dry_run:
        return
    asyncio.run(_upload(settings, reviews, vectors))


if __name__ == "__main__":
    main()
