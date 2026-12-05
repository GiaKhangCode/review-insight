"""Few-shot example selection (SPEC §7.1 configs 3-6).

Both strategies pick solved train reviews to show the model before the review to analyze,
and both show them the same way (`format_examples`), so static vs dynamic compares only
how examples are chosen:

- `StaticFewShot`: the same hand-picked reviews for every input, covering all 10 aspects.
- `DynamicFewShot`: the k train reviews most similar to the input (cosine similarity of
  embeddings precomputed once by `scripts/embed_train.py`).

An example shows only the gold labels: UIT-ViSFD has no evidence, urgency or routing to
show, and inventing them would teach the model our guesses. The output schema still asks
for those fields.

Leakage rules: the pool holds train reviews only, and a review is never its own example.
"""

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from review_insight.data.visfd import GoldReview
from review_insight.domain.enums import Aspect
from review_insight.domain.grounding import normalize_text
from review_insight.llm.prompts import sanitize_review

# Review vs review is a symmetric comparison, so the train side (scripts/embed_train.py) and
# the query side use the same task type. (gemini-embedding-2 currently returns the same
# vector for any task type; stating one keeps both sides consistent if that changes.)
EMBEDDING_TASK_TYPE = "SEMANTIC_SIMILARITY"


class FewShotUnavailable(RuntimeError):  # noqa: N818 - reads as a state, like LLMUnavailable
    """Examples could not be selected for a transient reason (the embedding API failed or
    answered nonsense). The caller may fall back to static examples. Configuration errors
    (e.g. a query vector of the wrong dimension) stay ValueErrors: they must not be hidden."""


class FewShotStrategy(Protocol):
    name: str

    async def select(self, review: str) -> list[GoldReview]: ...


class QueryEmbedder(Protocol):
    """The slice of LangChain's `Embeddings` used here (`GoogleGenerativeAIEmbeddings` fits)."""

    async def aembed_query(self, text: str) -> list[float]: ...


# --- Formatting --------------------------------------------------------------------------


def _format_labels(review: GoldReview) -> str:
    if not review.labels:
        return "none"
    # Sorted: frozenset order changes between runs, and the prompt is part of the cache key.
    return "; ".join(
        f"{label.aspect.value}={label.sentiment.value}"
        for label in sorted(review.labels, key=lambda label: label.aspect.value)
    )


def format_examples(examples: Sequence[GoldReview]) -> str:
    """The `{examples}` block of a few-shot prompt. Each review is sanitized like the input."""
    return "\n\n".join(
        f"<example>\n<review>\n{sanitize_review(review.text)}\n</review>\n"
        f"Labels: {_format_labels(review)}\n</example>"
        for review in examples
    )


# --- Pool checks -------------------------------------------------------------------------


def _train_pool(pool: Iterable[GoldReview]) -> dict[int, GoldReview]:
    by_index: dict[int, GoldReview] = {}
    for review in pool:
        if review.split != "train":
            raise ValueError(
                f"few-shot pool must hold train reviews only, got {review.split} "
                f"review {review.index}"
            )
        if review.index in by_index:
            raise ValueError(f"duplicate review index {review.index} in the pool")
        by_index[review.index] = review
    return by_index


def _text_key(text: str) -> str:
    # Same tolerance as evidence grounding: composition, whitespace and case do not count.
    return normalize_text(text).casefold()


# --- Static few-shot ---------------------------------------------------------------------


class StaticFewShot:
    """The same hand-picked examples, in the given order, whatever the review."""

    name = "static"

    def __init__(self, pool: Iterable[GoldReview], *, indices: Sequence[int]) -> None:
        by_index = _train_pool(pool)
        if len(set(indices)) != len(indices):
            raise ValueError(f"duplicate indices in {list(indices)}")
        missing = [index for index in indices if index not in by_index]
        if missing:
            raise ValueError(f"indices not in the train pool: {missing}")
        self._examples = [by_index[index] for index in indices]

        covered = {label.aspect for review in self._examples for label in review.labels}
        uncovered = sorted(aspect.value for aspect in Aspect if aspect not in covered)
        if uncovered:
            raise ValueError(f"static examples must cover every aspect, missing: {uncovered}")

    async def select(self, review: str) -> list[GoldReview]:
        return list(self._examples)


# --- Embedding index ---------------------------------------------------------------------


@dataclass(frozen=True, eq=False)  # eq=False: numpy arrays do not compare to a single bool
class EmbeddingIndex:
    """Train review indices and their embeddings, row i embedding review indices[i]."""

    indices: npt.NDArray[np.int64]
    vectors: npt.NDArray[np.float32]
    model: str  # vectors from different models are not comparable

    def __post_init__(self) -> None:
        if (
            self.indices.ndim != 1
            or self.vectors.ndim != 2
            or len(self.indices) != len(self.vectors)
        ):
            raise ValueError(
                f"bad shape: indices {self.indices.shape}, vectors {self.vectors.shape}"
            )
        if len(np.unique(self.indices)) != len(self.indices):
            raise ValueError("duplicate review indices in the embedding index")
        zero_rows = self.indices[np.linalg.norm(self.vectors, axis=1) == 0]
        if len(zero_rows):
            raise ValueError(f"zero vectors for reviews {zero_rows.tolist()}")

    def save(self, path: Path) -> None:
        """Write atomically: a temporary file, flushed to disk, then swapped in.

        os.replace is atomic on one volume, so `path` is always either the old file or the
        complete new one. Writing in place once lost a good checkpoint to a MemoryError.
        """
        tmp = path.with_name(path.name + ".tmp")
        try:
            with tmp.open("wb") as file:  # a file object: numpy adds no ".npz" suffix
                np.savez_compressed(
                    file, indices=self.indices, vectors=self.vectors, model=self.model
                )
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)  # only left over if something failed

    @classmethod
    def load(cls, path: Path) -> "EmbeddingIndex":
        # allow_pickle=False (the default, stated on purpose): a pickle in a data file
        # would run arbitrary code on load.
        with np.load(path, allow_pickle=False) as data:
            return cls(
                indices=data["indices"].astype(np.int64),
                vectors=data["vectors"].astype(np.float32),
                model=str(data["model"]),
            )


# --- Dynamic few-shot --------------------------------------------------------------------


class DynamicFewShot:
    """The k train reviews nearest to the input by cosine similarity, most similar last.

    Most similar last puts the most useful example right before the review to analyze.
    Ties go to the lower review index, so the selection is reproducible.
    """

    name = "dynamic"

    def __init__(
        self,
        pool: Iterable[GoldReview],
        *,
        index: EmbeddingIndex,
        embedder: QueryEmbedder,
        k: int = 5,
    ) -> None:
        by_index = _train_pool(pool)
        missing = [i for i in index.indices.tolist() if i not in by_index]
        if missing:
            raise ValueError(f"embedded reviews not in the train pool: {missing}")
        # k < size: one candidate may be dropped as the input itself.
        if not 0 < k < len(index.indices):
            raise ValueError(f"k must be between 1 and {len(index.indices) - 1}, got {k}")

        self._k = k
        self._embedder = embedder
        self._ids = index.indices
        self._reviews = [by_index[i] for i in index.indices.tolist()]
        self._keys = [_text_key(review.text) for review in self._reviews]
        # Unit vectors once, here: cosine similarity is then one matrix-vector product.
        norms = np.linalg.norm(index.vectors, axis=1, keepdims=True)
        self._unit = (index.vectors / norms).astype(np.float32)

    async def select(self, review: str) -> list[GoldReview]:
        try:
            raw = await self._embedder.aembed_query(review)
        except Exception as exc:  # timeouts, 5xx, quota: the selection is unavailable
            # The type too: a timeout from asyncio.wait_for has an empty message.
            raise FewShotUnavailable(
                f"query embedding failed ({type(exc).__name__}): {exc}"
            ) from exc
        query = np.asarray(raw, dtype=np.float32)
        if query.shape != (self._unit.shape[1],):
            raise ValueError(
                f"query embedding dimension {query.shape} does not match the index "
                f"({self._unit.shape[1]}): was the index built with another model?"
            )
        norm = np.linalg.norm(query)
        if norm == 0:
            raise FewShotUnavailable("query embedding is a zero vector")

        scores = self._unit @ (query / norm)
        # lexsort sorts by the last key first: highest score, then lowest review index.
        order = np.lexsort((self._ids, -scores))
        key = _text_key(review)
        picked = [int(i) for i in order if self._keys[i] != key][: self._k]
        return [self._reviews[i] for i in reversed(picked)]
