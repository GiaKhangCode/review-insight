"""scripts/upload_fewshot_pool.py: pair train reviews with their vectors, safely."""

import numpy as np
import pytest

from review_insight.data.visfd import GoldReview
from review_insight.llm.fewshot import EmbeddingIndex
from scripts.upload_fewshot_pool import describe_target, pool_from_dataset

MODEL = "gemini-embedding-2"


def _review(index: int) -> GoldReview:
    return GoldReview(
        split="train", index=index, text=f"review {index}", n_star=5, posted_at=None,
        labels=frozenset(),
    )  # fmt: skip


TRAIN = [_review(i) for i in (0, 1, 2)]


def _index(indices: list[int], *, model: str = MODEL) -> EmbeddingIndex:
    # Row i is [i-th index, 1]: easy to see which review a vector belongs to.
    vectors = np.array([[float(i), 1.0] for i in indices], dtype=np.float32)
    return EmbeddingIndex(indices=np.array(indices, dtype=np.int64), vectors=vectors, model=model)


def test_vectors_are_paired_by_index_not_by_position() -> None:
    reviews, vectors = pool_from_dataset(TRAIN, _index([2, 0, 1]), model=MODEL)

    assert [r.index for r in reviews] == [0, 1, 2]
    np.testing.assert_array_equal(vectors[:, 0], [0.0, 1.0, 2.0])  # each its own vector
    assert vectors.dtype == np.float32


def test_a_train_review_without_a_vector_is_refused() -> None:
    with pytest.raises(ValueError, match=r"1 train review\(s\) have no vector"):
        pool_from_dataset(TRAIN, _index([0, 1]), model=MODEL)


def test_a_vector_for_an_unknown_review_is_refused() -> None:
    # e.g. a train.npz built from another version of the dataset.
    with pytest.raises(ValueError, match=r"1 vector\(s\) .* not in the train split"):
        pool_from_dataset(TRAIN, _index([0, 1, 2, 9]), model=MODEL)


def test_vectors_from_another_model_are_refused() -> None:
    with pytest.raises(ValueError, match="text-embedding-004"):
        pool_from_dataset(TRAIN, _index([0, 1, 2], model="text-embedding-004"), model=MODEL)


def test_the_target_is_described_without_its_password() -> None:
    url = "postgresql+asyncpg://postgres.ref:s3cret-pw@aws-0-eu.pooler.supabase.com:5432/postgres"

    described = describe_target(url)

    assert described == "aws-0-eu.pooler.supabase.com:5432/postgres"
    assert "s3cret" not in described
