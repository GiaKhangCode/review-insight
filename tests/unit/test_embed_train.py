"""scripts/embed_train.py: embed the train split once, within rate limits, resumably."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from review_insight.data.visfd import GoldReview
from scripts.embed_train import (
    DailyQuotaExhaustedError,
    PartsCheckpoint,
    Vector,
    embed_reviews,
    estimate_tokens,
    is_daily_quota,
    plan_batches,
    to_index,
)


def _review(index: int, text: str) -> GoldReview:
    return GoldReview(
        split="train", index=index, text=text, n_star=5, posted_at=None, labels=frozenset()
    )


REVIEWS = [_review(i, f"review số {i} " + "x" * (10 * i)) for i in range(1, 8)]


class FakeEmbedder:
    """Shaped like LangChain's Embeddings.aembed_documents; one vector per text."""

    def __init__(
        self, *, fail_first: list[BaseException] | None = None, fail_after: int = 0
    ) -> None:
        self.batches: list[list[str]] = []
        self.fail_first = list(fail_first or [])
        self.fail_after = fail_after  # successful calls before the failures start

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail_first and len(self.batches) >= self.fail_after:
            raise self.fail_first.pop(0)
        self.batches.append(texts)
        return [[float(len(text)), 1.0] for text in texts]


class FakeTime:
    """A clock that only moves when the code sleeps, so pacing is checked exactly."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class RateLimitedError(Exception):
    code = 429  # what google.genai's APIError carries; is_transient() reads it


class BadRequestError(Exception):
    code = 400


# The quotaId values Google sent back in the real run (message trimmed).
PER_MINUTE = "429 RESOURCE_EXHAUSTED. 'quotaId': 'EmbedContentRequestsPerMinutePerProjectPerModel'"
PER_DAY = "429 RESOURCE_EXHAUSTED. 'quotaId': 'EmbedContentRequestsPerDayPerProjectPerModel'"


class WrappedError(Exception):
    """Like LangChain's GoogleGenerativeAIError: no code of its own, the API error as cause."""


def _wrapped(message: str) -> WrappedError:
    try:
        raise RateLimitedError(message)
    except RateLimitedError as cause:
        error = WrappedError(f"Error embedding content: {message}")
        error.__cause__ = cause
        return error


async def _embed(
    reviews: Sequence[GoldReview],
    embedder: FakeEmbedder,
    time: FakeTime,
    *,
    progress: dict[int, Vector] | None = None,
    checkpoints: list[list[int]] | None = None,
    **kwargs: float,
) -> dict[int, Vector]:
    return await embed_reviews(
        reviews,
        embedder=embedder,
        progress=progress if progress is not None else {},
        tokens_per_minute=kwargs.get("tokens_per_minute", 1_000_000),
        texts_per_minute=kwargs.get("texts_per_minute", 1_000_000),
        limit=int(kwargs["limit"]) if "limit" in kwargs else None,
        max_texts=int(kwargs.get("max_texts", 3)),
        max_tokens=int(kwargs.get("max_tokens", 10_000)),
        retry_wait_s=kwargs.get("retry_wait_s", 60.0),
        on_batch=(lambda batch: checkpoints.append(sorted(batch)))
        if checkpoints is not None
        else None,
        clock=time.clock,
        sleep=time.sleep,
    )


# --- Token estimate and batching ---------------------------------------------------------


def test_the_token_estimate_is_conservative() -> None:
    # Measured on train: ~0.30 tokens per character. Over-estimating keeps us under TPM.
    assert estimate_tokens("x" * 1000) >= 300


def test_even_an_empty_text_costs_a_token() -> None:
    assert estimate_tokens("") == 1


def test_batches_respect_the_text_limit_and_keep_the_order() -> None:
    batches = plan_batches(REVIEWS, max_texts=3, max_tokens=10_000)

    assert [[r.index for r in batch] for batch in batches] == [[1, 2, 3], [4, 5, 6], [7]]


def test_batches_respect_the_token_limit() -> None:
    limit = estimate_tokens(REVIEWS[5].text) + estimate_tokens(REVIEWS[6].text) - 1

    batches = plan_batches(REVIEWS[5:], max_texts=100, max_tokens=limit)

    assert [[r.index for r in batch] for batch in batches] == [[6], [7]]


def test_a_text_over_the_token_limit_still_gets_its_own_batch() -> None:
    # The API decides whether it is too long; dropping it silently would leave a hole.
    batches = plan_batches(REVIEWS[6:], max_texts=100, max_tokens=1)

    assert [[r.index for r in batch] for batch in batches] == [[7]]


# --- Embedding ---------------------------------------------------------------------------


async def test_every_review_is_embedded_once_in_batches() -> None:
    embedder, time = FakeEmbedder(), FakeTime()

    done = await _embed(REVIEWS, embedder, time)

    assert sorted(done) == [r.index for r in REVIEWS]
    assert [len(batch) for batch in embedder.batches] == [3, 3, 1]
    np.testing.assert_array_equal(done[2], [float(len(REVIEWS[1].text)), 1.0])


async def test_vectors_are_kept_as_float32_arrays() -> None:
    # 7,786 x 3,072 Python floats in lists took ~0.7 GB and ran the machine out of memory
    # (2026-12-05); float32 arrays take a quarter of the raw float64 size, without overhead.
    done = await _embed(REVIEWS[:2], FakeEmbedder(), FakeTime())

    assert all(isinstance(v, np.ndarray) and v.dtype == np.float32 for v in done.values())


async def test_already_embedded_reviews_are_skipped_on_resume() -> None:
    embedder, time = FakeEmbedder(), FakeTime()
    progress = {i: np.array([9.0, 9.0], dtype=np.float32) for i in (1, 2)}

    done = await _embed(REVIEWS, embedder, time, progress=progress)

    assert sorted(done) == [r.index for r in REVIEWS]
    np.testing.assert_array_equal(done[1], [9.0, 9.0])  # kept, not re-embedded
    assert sum(len(batch) for batch in embedder.batches) == 5


async def test_each_new_batch_is_reported_on_its_own() -> None:
    # The caller saves each batch as its own small file: a crash loses one batch at most,
    # and no save ever rewrites (or can damage) the batches before it.
    checkpoints: list[list[int]] = []

    await _embed(REVIEWS, FakeEmbedder(), FakeTime(), checkpoints=checkpoints)

    assert checkpoints == [[1, 2, 3], [4, 5, 6], [7]]


async def test_requests_are_paced_to_the_token_budget() -> None:
    time = FakeTime()
    tokens = [sum(estimate_tokens(r.text) for r in REVIEWS[i : i + 3]) for i in (0, 3)]

    await _embed(REVIEWS, FakeEmbedder(), time, tokens_per_minute=60)

    # 60 tokens per minute = 1 token per second: a batch of N tokens buys N seconds.
    # Nothing to wait for after the last batch.
    assert time.sleeps == pytest.approx(tokens)


async def test_a_rate_limit_is_waited_out_and_retried() -> None:
    embedder, time = FakeEmbedder(fail_first=[RateLimitedError("429")]), FakeTime()

    done = await _embed(REVIEWS[:1], embedder, time, retry_wait_s=60.0)

    assert sorted(done) == [1]
    assert time.sleeps == [60.0]


async def test_a_rate_limit_that_persists_gives_up() -> None:
    embedder = FakeEmbedder(fail_first=[RateLimitedError("429")] * 10)

    with pytest.raises(RateLimitedError):
        await _embed(REVIEWS[:1], embedder, FakeTime())


async def test_a_permanent_error_is_raised_at_once() -> None:
    time = FakeTime()

    with pytest.raises(BadRequestError):
        await _embed(REVIEWS[:1], FakeEmbedder(fail_first=[BadRequestError("400")]), time)

    assert time.sleeps == []


async def test_a_wrong_number_of_vectors_is_an_error() -> None:
    # Seen for real: passing a list of plain strings got ONE embedding for the whole list.
    class MergingEmbedder(FakeEmbedder):
        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0]]

    with pytest.raises(ValueError, match="1 vectors for 3 texts"):
        await _embed(REVIEWS[:3], MergingEmbedder(), FakeTime())


# --- Free-tier quota: counted per text, not per request ----------------------------------
# Found in the first real run: a batch of 100 texts used the whole 100 "requests" per minute,
# and the 1K per day ran out after ~1,000 texts.


async def test_requests_are_paced_to_the_text_budget() -> None:
    time = FakeTime()

    await _embed(REVIEWS, FakeEmbedder(), time, texts_per_minute=3, max_texts=3)

    # Batches of 3, 3 and 1 at 3 texts per minute: a minute after each full batch.
    assert time.sleeps == pytest.approx([60.0, 60.0])


async def test_the_tighter_of_the_two_budgets_sets_the_pace() -> None:
    time = FakeTime()
    tokens = sum(estimate_tokens(r.text) for r in REVIEWS[:3])

    # 6 texts per minute: 3 texts buy 30 s. 60 tokens per minute: `tokens` buy `tokens` s.
    await _embed(REVIEWS[:4], FakeEmbedder(), time, texts_per_minute=6, tokens_per_minute=60)

    assert time.sleeps == pytest.approx([max(30.0, tokens)])


async def test_a_run_stops_after_the_limit_of_new_texts() -> None:
    embedder = FakeEmbedder()

    done = await _embed(REVIEWS, embedder, FakeTime(), limit=4)

    assert sorted(done) == [1, 2, 3, 4]
    assert [len(batch) for batch in embedder.batches] == [3, 1]


async def test_the_limit_counts_only_texts_embedded_in_this_run() -> None:
    progress = {i: np.array([9.0, 9.0], dtype=np.float32) for i in (1, 2)}

    done = await _embed(REVIEWS, FakeEmbedder(), FakeTime(), progress=progress, limit=3)

    assert sorted(done) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RateLimitedError(PER_DAY), True),
        (_wrapped(PER_DAY), True),  # found along the cause chain
        (RateLimitedError(PER_MINUTE), False),
        (BadRequestError("400 PerDay"), False),  # only a 429 is a quota error
    ],
)
def test_daily_quota_errors_are_told_apart(error: BaseException, expected: bool) -> None:
    assert is_daily_quota(error) is expected


async def test_the_daily_quota_stops_the_run_at_once_keeping_finished_batches() -> None:
    # Retrying every minute for the next 21 hours would be pointless.
    embedder = FakeEmbedder(fail_first=[_wrapped(PER_DAY)], fail_after=1)
    time, checkpoints = FakeTime(), list[list[int]]()

    with pytest.raises(DailyQuotaExhaustedError):
        await _embed(REVIEWS, embedder, time, checkpoints=checkpoints)

    assert checkpoints == [[1, 2, 3]]  # the first batch was saved before the stop
    # Only the pacing gap before batch 2 (a few ms at the test budgets), no 60 s retry wait.
    assert len(time.sleeps) == 1
    assert time.sleeps[0] < 1.0


async def test_a_per_minute_quota_error_is_still_retried() -> None:
    embedder = FakeEmbedder(fail_first=[_wrapped(PER_MINUTE)])
    time = FakeTime()

    done = await _embed(REVIEWS[:1], embedder, time, retry_wait_s=60.0)

    assert sorted(done) == [1]
    assert time.sleeps == [60.0]


# --- Building the index ------------------------------------------------------------------


def test_the_index_is_sorted_by_review_index() -> None:
    progress = {3: np.array([0.0, 1.0], np.float32), 1: np.array([1.0, 0.0], np.float32)}
    index = to_index(progress, model="gemini-embedding-2")

    assert index.indices.tolist() == [1, 3]
    np.testing.assert_allclose(index.vectors, [[1.0, 0.0], [0.0, 1.0]])
    assert index.vectors.dtype == np.float32
    assert index.model == "gemini-embedding-2"


# --- Checkpoint: one small file per batch ------------------------------------------------

MODEL = "gemini-embedding-2"


def _batch(*indices: int) -> dict[int, Vector]:
    return {i: np.array([float(i), 1.0], dtype=np.float32) for i in indices}


def test_a_fresh_checkpoint_is_empty(tmp_path: Path) -> None:
    assert PartsCheckpoint(tmp_path / "train.parts", model=MODEL).load() == {}


def test_batches_are_saved_as_separate_parts_and_loaded_together(tmp_path: Path) -> None:
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)

    checkpoint.save(_batch(1, 2, 3))
    checkpoint.save(_batch(4, 5))

    files = sorted(p.name for p in (tmp_path / "train.parts").iterdir())
    assert files == ["part_00001.npz", "part_00002.npz"]
    loaded = PartsCheckpoint(tmp_path / "train.parts", model=MODEL).load()  # a new run
    assert sorted(loaded) == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(loaded[4], [4.0, 1.0])
    assert all(v.dtype == np.float32 for v in loaded.values())


def test_a_part_holds_only_its_own_batch(tmp_path: Path) -> None:
    # Saving batch 2 must not rewrite batch 1: memory and disk work stay one batch wide.
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)
    checkpoint.save(_batch(1, 2, 3))
    first = (tmp_path / "train.parts" / "part_00001.npz").read_bytes()

    checkpoint.save(_batch(4))

    assert (tmp_path / "train.parts" / "part_00001.npz").read_bytes() == first


def test_a_failed_save_loses_only_that_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 2026-12-05 incident, replayed: running out of memory while saving.
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)
    checkpoint.save(_batch(1, 2, 3))

    def out_of_memory(file: object, **arrays: object) -> None:
        raise MemoryError("Unable to allocate output buffer.")

    monkeypatch.setattr(np, "savez_compressed", out_of_memory)
    with pytest.raises(MemoryError):
        checkpoint.save(_batch(4, 5))
    monkeypatch.undo()

    assert sorted(PartsCheckpoint(tmp_path / "train.parts", model=MODEL).load()) == [1, 2, 3]


def test_leftover_temporary_files_are_ignored(tmp_path: Path) -> None:
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)
    checkpoint.save(_batch(1))
    (tmp_path / "train.parts" / "part_00002.npz.tmp").write_bytes(b"half a zip")

    assert sorted(checkpoint.load()) == [1]


def test_parts_from_another_model_are_refused(tmp_path: Path) -> None:
    # Vectors of two models are not comparable: never mix them in one index.
    PartsCheckpoint(tmp_path / "train.parts", model="text-embedding-004").save(_batch(1))

    with pytest.raises(ValueError, match="text-embedding-004"):
        PartsCheckpoint(tmp_path / "train.parts", model=MODEL).load()


def test_a_review_in_two_parts_is_refused(tmp_path: Path) -> None:
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)
    checkpoint.save(_batch(1, 2))
    checkpoint.save(_batch(2, 3))

    with pytest.raises(ValueError, match="2"):
        checkpoint.load()


def test_clearing_removes_the_parts(tmp_path: Path) -> None:
    checkpoint = PartsCheckpoint(tmp_path / "train.parts", model=MODEL)
    checkpoint.save(_batch(1))

    checkpoint.clear()

    assert not (tmp_path / "train.parts").exists()
