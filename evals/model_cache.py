"""Eval-only wrappers: on-disk caches, request throttling and retries.

Model calls:       DiskCachedCall(ThrottledCall(real_call))
Query embeddings:  DiskCachedEmbedder(RetryingEmbedder(ThrottledEmbedder(real_embedder)))
Cache hits return at once, and only real API calls wait for the throttle. The caches live in
evals/.cache/ (gitignored).
"""

import asyncio
import hashlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import ModelCall, RawCall
from review_insight.llm.fewshot import QueryEmbedder
from review_insight.llm.pricing import TokenUsage
from review_insight.llm.resilience import is_transient

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("evals/.cache/responses")
DEFAULT_EMBEDDING_CACHE_DIR = Path("evals/.cache/embeddings")

# Bump if the entry layout changes: old entries then simply stop matching.
_FORMAT = 1

Sleep = Callable[[float], Awaitable[None]]


def _hash(payload: dict[str, Any]) -> str:
    blob = json.dumps({"format": _FORMAT, **payload}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _entry_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / f"{key}.json"  # 256 subfolders, not one huge dir


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)  # atomic: readers see the old state or the whole new file


def _corrupted(path: Path, exc: Exception) -> ValueError:
    # Silently calling the API again would spend quota: say which file to delete.
    return ValueError(f"corrupted cache entry {path}: {exc}. Delete the file to call again.")


# --- Model calls -------------------------------------------------------------------------


def _cache_key(model: str, messages: Sequence[BaseMessage]) -> str:
    """Hash of everything that determines the answer: model + the exact messages sent."""
    return _hash(
        {"model": model, "messages": [[message.type, message.content] for message in messages]}
    )


def _to_json(raw: RawCall) -> dict[str, Any]:
    return {
        "format": _FORMAT,
        "model": raw.model,
        "output": None if raw.output is None else raw.output.model_dump(mode="json"),
        "error": raw.error,
        "usage": raw.usage.model_dump(),
        "latency_ms": raw.latency_ms,
    }


def _read(path: Path) -> RawCall | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        output = data["output"]
        return RawCall(
            model=data["model"],
            output=None if output is None else AnalysisResult.model_validate(output),
            error=data["error"],
            usage=TokenUsage.model_validate(data["usage"]),
            latency_ms=float(data["latency_ms"]),  # the original call's latency, not the read's
            cached=True,
        )
    except (ValueError, KeyError, TypeError) as exc:  # JSON and validation errors included
        raise _corrupted(path, exc) from exc


class DiskCachedCall:
    """Replays responses already paid for. Exceptions (timeouts, 5xx) are never cached."""

    def __init__(self, inner: ModelCall, *, cache_dir: Path, model: str) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._model = model  # the requested model; part of the key

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        path = _entry_path(self._cache_dir, _cache_key(self._model, messages))

        # File I/O runs in a worker thread so it never blocks the event loop.
        hit = await asyncio.to_thread(_read, path)
        if hit is not None:
            return hit
        raw = await self._inner(messages)
        await asyncio.to_thread(_write_json, path, _to_json(raw))
        return raw


class _StartGate:
    """At most one start per `min_interval_s` (start-to-start), across all callers."""

    def __init__(self, min_interval_s: float, clock: Callable[[], float], sleep: Sleep) -> None:
        self._min_interval_s = min_interval_s
        self._clock = clock  # monotonic: unaffected by system clock changes
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next_start: float | None = None

    async def wait_turn(self) -> None:
        async with self._lock:  # concurrent callers queue here, one start at a time
            now = self._clock()
            if self._next_start is not None and now < self._next_start:
                await self._sleep(self._next_start - now)
            self._next_start = self._clock() + self._min_interval_s
        # The request runs after the lock: a slow call does not delay the next start.


class ThrottledCall:
    """Starts at most one request per `min_interval_s` (start-to-start), across all callers."""

    def __init__(
        self,
        inner: ModelCall,
        *,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._inner = inner
        self._gate = _StartGate(min_interval_s, clock, sleep)

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        await self._gate.wait_turn()
        return await self._inner(messages)


# --- Query embeddings (dynamic few-shot) -------------------------------------------------


def _read_latency(data: dict[str, Any]) -> float | None:
    """The original request's latency; None for entries written before it was kept."""
    if "latency_ms" not in data:
        return None
    value = data["latency_ms"]
    # bool is an int subclass: `true` is not a latency.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("latency_ms must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("latency_ms must be a finite, non-negative number")
    return float(value)


def _read_vector(path: Path) -> tuple[list[float], float | None] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        vector = data["vector"]
        if not isinstance(vector, list) or not vector:
            raise TypeError("vector must be a non-empty list of numbers")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("vector holds NaN or infinity")
        latency_ms = _read_latency(data)
    except (ValueError, KeyError, TypeError) as exc:
        raise _corrupted(path, exc) from exc
    return values, latency_ms


class _EmbedderWrapper:
    """Callable as `await wrapper(text)` and usable wherever a `QueryEmbedder` is expected."""

    async def __call__(self, text: str) -> list[float]:
        raise NotImplementedError

    async def aembed_query(self, text: str) -> list[float]:
        return await self(text)


class DiskCachedEmbedder(_EmbedderWrapper):
    """Replays query vectors already paid for. Keyed by model + the exact text sent.

    Entries hold the vector and the original request's latency: the key is a hash, so no
    review text is written to disk. The latency is measured around the inner embedder, so
    it includes retries (a client would wait for them too) and throttle waits, which are
    zero when reviews are scored one after another: a model call separates two queries.
    """

    def __init__(
        self,
        inner: QueryEmbedder,
        *,
        cache_dir: Path,
        model: str,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._model = model
        self._clock = clock

    async def __call__(self, text: str) -> list[float]:
        vector, _ = await self.timed(text)
        return vector

    async def timed(self, text: str) -> tuple[list[float], float | None]:
        """The vector and the original request's latency in ms (None: not recorded)."""
        path = _entry_path(self._cache_dir, _hash({"model": self._model, "text": text}))
        hit = await asyncio.to_thread(_read_vector, path)
        if hit is not None:
            return hit  # the original latency, not the time it took to read the disk
        start = self._clock()
        vector = await self._inner.aembed_query(text)
        latency_ms = (self._clock() - start) * 1000
        entry = {
            "format": _FORMAT,
            "model": self._model,
            "vector": vector,
            "latency_ms": latency_ms,
        }
        await asyncio.to_thread(_write_json, path, entry)
        return vector, latency_ms


class ThrottledEmbedder(_EmbedderWrapper):
    """Starts at most one embedding request per `min_interval_s` (start-to-start)."""

    def __init__(
        self,
        inner: QueryEmbedder,
        *,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._inner = inner
        self._gate = _StartGate(min_interval_s, clock, sleep)

    async def __call__(self, text: str) -> list[float]:
        await self._gate.wait_turn()
        return await self._inner.aembed_query(text)


class RetryingEmbedder(_EmbedderWrapper):
    """Retries transient embedding errors (429, 5xx, timeouts) with exponential backoff.

    After `max_attempts` calls the last error is raised unchanged: in an eval, a review
    without examples cannot be scored fairly, so the run stops instead of degrading.
    """

    def __init__(
        self,
        inner: QueryEmbedder,
        *,
        max_attempts: int = 3,
        initial_wait_s: float = 2.0,
        max_wait_s: float = 30.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._inner = inner
        self._max_attempts = max_attempts
        self._initial_wait_s = initial_wait_s
        self._max_wait_s = max_wait_s
        self._sleep = sleep

    async def __call__(self, text: str) -> list[float]:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(initial=self._initial_wait_s, max=self._max_wait_s),
            retry=retry_if_exception(is_transient),
            before_sleep=self._log_retry,
            sleep=self._sleep,
            reraise=True,  # the caller sees the real error, not tenacity's RetryError
        )
        async for attempt in retrying:
            with attempt:
                return await self._inner.aembed_query(text)
        raise AssertionError("unreachable: tenacity either returns or raises")

    def _log_retry(self, state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        wait = state.next_action.sleep if state.next_action else 0.0
        logger.warning(
            "embedding failed (%s); retry %d of %d in %.1f s",
            error,
            state.attempt_number,
            self._max_attempts - 1,
            wait,
        )
