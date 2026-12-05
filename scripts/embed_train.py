"""Embed the train split once for dynamic few-shot selection (SPEC §7.1 configs 5-6, T10).

Usage:
    uv run python scripts/embed_train.py --dry-run   # plan only: batches, tokens, time, cost
    uv run python scripts/embed_train.py             # writes data/embeddings/train.npz

Output: data/embeddings/train.npz (review indices, float32 vectors, model name). It lives
under data/ (not committed) because it is derived from the dataset. Review text never goes
into the file; the train CSV is still needed at runtime to show the examples.

Rate limits for gemini-embedding-2 (docs/GEMINI.md) count every TEXT in a batch as one
request. Free tier: 100 RPM, 30K TPM, 1K RPD, so the 7,786 train reviews take ~9 daily
runs. Paid tier 1: 3K RPM, 1M TPM, no daily cap: one run, e.g.
    uv run python scripts/embed_train.py --rpm 2500 --tpm 800000 --daily-limit 10000
Each run embeds at most --daily-limit new texts, paced under both the text and the token
budget. Every batch is saved as its own small file in data/embeddings/train.parts/
(written atomically), so a crash, even out of memory, loses one batch at most and never
damages the batches before it; the next run resumes from the parts. When the daily quota
runs out, the run stops at once, keeping the parts.
"""

import argparse
import asyncio
import math
import shutil
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from review_insight.config import Settings
from review_insight.data.visfd import GoldReview, load_split
from review_insight.llm.fewshot import EMBEDDING_TASK_TYPE, EmbeddingIndex
from review_insight.llm.pricing import TokenUsage, load_price_table
from review_insight.llm.resilience import is_transient

RAW_DIR = Path("data/raw/UIT-ViSFD")
OUTPUT = Path("data/embeddings/train.npz")
EMBEDDING_MODEL = "gemini-embedding-2"

# Measured on train with count_tokens: ~0.30 tokens per character. Rounded up on purpose.
TOKENS_PER_CHAR = 0.35

# One embedding. float32 arrays, never lists of Python floats: those take ~8x the memory
# and ran the machine out of it on 2026-12-05.
Vector = npt.NDArray[np.float32]


class DocumentEmbedder(Protocol):
    """The slice of LangChain's `Embeddings` used here."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...


class DailyQuotaExhaustedError(RuntimeError):
    """The per-day quota is used up: nothing will succeed until it resets."""


def is_daily_quota(exc: BaseException) -> bool:
    """A 429 whose quota is per day (Google names it in the quotaId, e.g. `...PerDay...`)."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "code", None) == 429 and "PerDay" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def _first_line(exc: BaseException, limit: int = 160) -> str:
    # Google's 429 body is ~2 KB of JSON; one line is enough in the progress output.
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return text if len(text) <= limit else text[:limit] + "..."


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) * TOKENS_PER_CHAR))


def plan_batches(
    reviews: Sequence[GoldReview], *, max_texts: int, max_tokens: int
) -> list[list[GoldReview]]:
    """Consecutive batches under both limits. An oversized text gets a batch of its own."""
    batches: list[list[GoldReview]] = []
    current: list[GoldReview] = []
    current_tokens = 0
    for review in reviews:
        tokens = estimate_tokens(review.text)
        if current and (len(current) == max_texts or current_tokens + tokens > max_tokens):
            batches.append(current)
            current, current_tokens = [], 0
        current.append(review)
        current_tokens += tokens
    if current:
        batches.append(current)
    return batches


async def embed_reviews(
    reviews: Sequence[GoldReview],
    *,
    embedder: DocumentEmbedder,
    progress: Mapping[int, Vector],
    tokens_per_minute: float,
    texts_per_minute: float,
    max_texts: int,
    max_tokens: int,
    retry_wait_s: float,
    limit: int | None = None,
    max_attempts: int = 5,
    on_batch: Callable[[dict[int, Vector]], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[int, Vector]:
    """Embed up to `limit` reviews missing from `progress`; returns progress plus new vectors.

    `on_batch` gets each new batch on its own (not the whole progress), to save it as one part.

    Pacing: a batch of N texts and T estimated tokens holds the next start back by
    max(N / texts_per_minute, T / tokens_per_minute) minutes, start to start, so both rates
    stay under budget whatever the latency.
    """
    done = dict(progress)
    todo = [review for review in reviews if review.index not in done]
    if limit is not None:
        todo = todo[:limit]
    next_start: float | None = None

    for batch in plan_batches(todo, max_texts=max_texts, max_tokens=max_tokens):
        if next_start is not None and clock() < next_start:
            await sleep(next_start - clock())
        texts = [review.text for review in batch]

        for attempt in range(1, max_attempts + 1):
            started = clock()
            try:
                vectors = await embedder.aembed_documents(texts)
                break
            except Exception as exc:
                if is_daily_quota(exc):
                    raise DailyQuotaExhaustedError(_first_line(exc)) from exc
                if not is_transient(exc) or attempt == max_attempts:
                    raise
                # Per-minute quotas are a one-minute window: wait it out, do not hammer it.
                print(f"  transient error: {_first_line(exc)}; retrying in {retry_wait_s:.0f} s")
                await sleep(retry_wait_s)

        if len(vectors) != len(texts):
            # A mismatch would shift every vector onto the wrong review, silently.
            raise ValueError(f"got {len(vectors)} vectors for {len(texts)} texts")
        new = {
            review.index: np.asarray(vector, dtype=np.float32)
            for review, vector in zip(batch, vectors, strict=True)
        }
        done.update(new)
        batch_tokens = sum(estimate_tokens(text) for text in texts)
        minutes = max(len(texts) / texts_per_minute, batch_tokens / tokens_per_minute)
        next_start = started + minutes * 60
        if on_batch is not None:
            on_batch(new)
    return done


def to_index(progress: Mapping[int, Vector], *, model: str) -> EmbeddingIndex:
    order = sorted(progress)
    return EmbeddingIndex(
        indices=np.array(order, dtype=np.int64),
        vectors=np.stack([progress[i] for i in order]).astype(np.float32, copy=False),
        model=model,
    )


class PartsCheckpoint:
    """Progress saved as one small file per batch: part_00001.npz, part_00002.npz, ...

    A save writes only the new batch (atomically, via EmbeddingIndex.save), so it never
    rewrites, and cannot damage, the parts before it.
    """

    def __init__(self, directory: Path, *, model: str) -> None:
        self.directory = directory
        self.model = model

    def _parts(self) -> list[Path]:
        if not self.directory.exists():
            return []
        # Only finished parts: a leftover "*.npz.tmp" is an interrupted save.
        return sorted(self.directory.glob("part_*.npz"))

    def save(self, batch: Mapping[int, Vector]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"part_{len(self._parts()) + 1:05d}.npz"
        to_index(batch, model=self.model).save(path)

    def load(self) -> dict[int, Vector]:
        done: dict[int, Vector] = {}
        for path in self._parts():
            part = EmbeddingIndex.load(path)
            if part.model != self.model:
                raise ValueError(f"{path} holds {part.model} vectors, not {self.model}")
            for index, vector in zip(part.indices.tolist(), part.vectors, strict=True):
                if index in done:
                    raise ValueError(f"review {index} is in two parts (last: {path})")
                done[index] = vector
        return done

    def clear(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def _finish(progress: Mapping[int, Vector], *, out: Path, checkpoint: PartsCheckpoint) -> None:
    index = to_index(progress, model=EMBEDDING_MODEL)
    index.save(out)  # atomic: the parts are only removed once this file is complete
    checkpoint.clear()
    print(f"wrote {out}: {index.vectors.shape[0]} reviews x {index.vectors.shape[1]} dims")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--rpm", type=float, default=90, help="texts per minute (limit: 100)")
    parser.add_argument("--tpm", type=float, default=24_000, help="80%% of the 30K TPM limit")
    parser.add_argument(
        "--daily-limit", type=int, default=900, help="new texts per run (limit: 1,000 a day)"
    )
    parser.add_argument("--max-texts", type=int, default=90, help="texts per request")
    parser.add_argument("--max-tokens", type=int, default=20_000, help="tokens per request")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, call nothing")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} already exists (embeddings are computed once); use --force")
    checkpoint = PartsCheckpoint(args.out.with_suffix(".parts"), model=EMBEDDING_MODEL)
    legacy = args.out.with_suffix(".partial.npz")
    if legacy.exists():
        print(f"ignoring {legacy} (the old single-file checkpoint): delete it when done")

    train = load_split("train", raw_dir=RAW_DIR)
    progress = checkpoint.load()
    if progress:
        print(f"resuming from {checkpoint.directory}: {len(progress)} reviews already embedded")
    todo = [review for review in train if review.index not in progress]
    if not todo:
        _finish(progress, out=args.out, checkpoint=checkpoint)
        return

    this_run = todo[: args.daily_limit]
    tokens = sum(estimate_tokens(review.text) for review in this_run)
    minutes = max(len(this_run) / args.rpm, tokens / args.tpm)
    all_tokens = sum(estimate_tokens(review.text) for review in todo)
    cost = load_price_table().cost_usd(
        EMBEDDING_MODEL, TokenUsage(input_tokens=all_tokens, output_tokens=0)
    )
    runs = math.ceil(len(todo) / args.daily_limit)
    print(
        f"{len(todo)} of {len(train)} train reviews left (~{runs} daily runs, "
        f"~${cost:.3f} at paid prices). This run: {len(this_run)} reviews, "
        f"~{tokens:,} tokens (estimate), ~{minutes:.0f} min"
    )
    if args.dry_run:
        return

    # Imported here: the dry run and the tests do not need the Google SDK.
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embedder = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=Settings().require_google_api_key(),
        task_type=EMBEDDING_TASK_TYPE,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    saved = len(progress)

    def save_checkpoint(batch: dict[int, Vector]) -> None:
        nonlocal saved
        checkpoint.save(batch)
        saved += len(batch)
        print(f"  {saved}/{len(train)} embedded ({time.monotonic() - started:.0f} s)")

    try:
        done = asyncio.run(
            embed_reviews(
                train,
                embedder=embedder,
                progress=progress,
                tokens_per_minute=args.tpm,
                texts_per_minute=args.rpm,
                limit=args.daily_limit,
                max_texts=args.max_texts,
                max_tokens=args.max_tokens,
                retry_wait_s=60.0,
                on_batch=save_checkpoint,
            )
        )
    except DailyQuotaExhaustedError as exc:
        sys.exit(
            f"daily quota used up ({exc}). Progress is saved in {checkpoint.directory}: run again "
            "after the quota resets (midnight Pacific time)."
        )

    left = len(train) - len(done)
    if left:
        print(f"{left} reviews left: run again after the daily quota resets")
    else:
        _finish(done, out=args.out, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
