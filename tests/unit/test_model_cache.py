"""Eval-only wrappers: on-disk caches, request throttling and retries, for model calls and
query embeddings."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from evals.model_cache import (
    DiskCachedCall,
    DiskCachedEmbedder,
    RetryingEmbedder,
    ThrottledCall,
    ThrottledEmbedder,
)
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult, AspectSentiment
from review_insight.llm.analyzer import RawCall
from review_insight.llm.pricing import TokenUsage

RESULT = AnalysisResult(
    aspects=[AspectSentiment(aspect=Aspect.BATTERY, sentiment=Sentiment.POSITIVE, evidence="pin")],
    urgency=Urgency.LOW,
    route_to=Route.NONE,
)
OK = RawCall(
    model="m-001",
    output=RESULT,
    error=None,
    usage=TokenUsage(input_tokens=700, output_tokens=100, cached_input_tokens=50),
    latency_ms=2200.0,
)


def _messages(review: str, system: str = "You analyze reviews.") -> list[BaseMessage]:
    return [SystemMessage(content=system), HumanMessage(content=f"<review>\n{review}\n</review>")]


def _files(root: Path, pattern: str) -> list[Path]:
    # Sync helper: blocking filesystem calls do not belong inside async test bodies.
    return sorted(root.rglob(pattern))


class CountingCall:
    def __init__(self, raw: RawCall = OK) -> None:
        self.raw = raw
        self.calls = 0

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        self.calls += 1
        return self.raw


class FailingCall:
    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        raise TimeoutError("request timed out")


# --- DiskCachedCall ----------------------------------------------------------------------


async def test_a_repeated_call_is_replayed_from_disk(tmp_path: Path) -> None:
    inner = CountingCall()
    cached = DiskCachedCall(inner, cache_dir=tmp_path, model="m")

    first = await cached(_messages("pin trâu"))
    second = await cached(_messages("pin trâu"))

    assert inner.calls == 1  # the API was hit once
    assert first.cached is False
    assert second.cached is True
    # Everything the eval reports is replayed, including the original latency and usage.
    assert (second.output, second.usage, second.latency_ms, second.model) == (
        OK.output,
        OK.usage,
        OK.latency_ms,
        OK.model,
    )


async def test_the_cache_survives_a_new_process(tmp_path: Path) -> None:
    await DiskCachedCall(CountingCall(), cache_dir=tmp_path, model="m")(_messages("pin trâu"))
    inner = CountingCall()

    replay = await DiskCachedCall(inner, cache_dir=tmp_path, model="m")(_messages("pin trâu"))

    assert inner.calls == 0
    assert replay.cached is True


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("m", _messages("pin trâu")), ("m", _messages("pin yếu"))),  # another review
        (("m", _messages("pin trâu")), ("other", _messages("pin trâu"))),  # another model
        # Any prompt edit misses, even if nobody bumped the prompt version.
        (("m", _messages("pin trâu")), ("m", _messages("pin trâu", system="You rate reviews."))),
    ],
)
async def test_anything_that_changes_the_request_changes_the_key(
    tmp_path: Path,
    first: tuple[str, list[BaseMessage]],
    second: tuple[str, list[BaseMessage]],
) -> None:
    inner = CountingCall()

    for model, messages in (first, second):
        await DiskCachedCall(inner, cache_dir=tmp_path, model=model)(messages)

    assert inner.calls == 2


async def test_schema_failures_are_cached_too(tmp_path: Path) -> None:
    # An invalid response is still the model's answer to that request, and it was billed.
    failed = RawCall(
        model="m", output=None, error="duplicate aspect(s): PERFORMANCE", usage=OK.usage,
        latency_ms=1900.0,
    )  # fmt: skip
    inner = CountingCall(failed)
    cached = DiskCachedCall(inner, cache_dir=tmp_path, model="m")

    await cached(_messages("x"))
    replay = await cached(_messages("x"))

    assert inner.calls == 1
    assert (replay.output, replay.error) == (None, "duplicate aspect(s): PERFORMANCE")


async def test_exceptions_are_not_cached(tmp_path: Path) -> None:
    # A timeout says nothing about the model's answer: the next run must try again.
    with pytest.raises(TimeoutError):
        await DiskCachedCall(FailingCall(), cache_dir=tmp_path, model="m")(_messages("x"))

    assert _files(tmp_path, "*.json") == []


async def test_writes_leave_no_partial_files(tmp_path: Path) -> None:
    await DiskCachedCall(CountingCall(), cache_dir=tmp_path, model="m")(_messages("x"))

    assert len(_files(tmp_path, "*.json")) == 1
    assert _files(tmp_path, "*.part") == []


async def test_a_corrupted_entry_fails_loudly_instead_of_silently_recalling(
    tmp_path: Path,
) -> None:
    # Silently re-calling would spend quota; tell the user which file to delete.
    cached = DiskCachedCall(CountingCall(), cache_dir=tmp_path, model="m")
    await cached(_messages("x"))
    [entry] = _files(tmp_path, "*.json")
    entry.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match=entry.name):
        await cached(_messages("x"))


# --- ThrottledCall -----------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


async def test_calls_are_spaced_by_the_minimum_interval() -> None:
    clock = FakeClock()
    throttled = ThrottledCall(CountingCall(), min_interval_s=5.0, clock=clock, sleep=clock.sleep)

    await throttled(_messages("a"))  # first call: no wait
    clock.now += 1.0  # 1 s later
    await throttled(_messages("b"))  # must wait the remaining 4 s
    clock.now += 10.0  # long pause
    await throttled(_messages("c"))  # no wait

    assert clock.slept == [pytest.approx(4.0)]


async def test_spacing_is_start_to_start_so_slow_calls_do_not_add_waits() -> None:
    # 12 RPM means 12 request *starts* per minute, however long each request takes.
    clock = FakeClock()

    class SlowCall(CountingCall):
        async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
            clock.now += 6.0  # the request itself takes 6 s
            return await super().__call__(messages)

    throttled = ThrottledCall(SlowCall(), min_interval_s=5.0, clock=clock, sleep=clock.sleep)

    await throttled(_messages("a"))
    await throttled(_messages("b"))

    assert clock.slept == []


# --- Query embedder wrappers (dynamic few-shot) ------------------------------------------


class CountingEmbedder:
    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or [0.6, 0.8]
        self.texts: list[str] = []

    async def aembed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return self.vector


class FlakyEmbedder(CountingEmbedder):
    """Fails `failures` times with `error`, then answers."""

    def __init__(self, error: BaseException, failures: int) -> None:
        super().__init__()
        self.error = error
        self.failures = failures

    async def aembed_query(self, text: str) -> list[float]:
        if self.failures > 0:
            self.failures -= 1
            self.texts.append(text)
            raise self.error
        return await super().aembed_query(text)


class ServerOverloadedError(Exception):
    code = 503


class BadRequestError(Exception):
    code = 400


async def test_a_repeated_query_embedding_is_replayed_from_disk(tmp_path: Path) -> None:
    inner = CountingEmbedder([0.6, 0.8])

    first = await DiskCachedEmbedder(inner, cache_dir=tmp_path, model="e")("pin trâu")
    # A new wrapper = a new process: the cache is on disk, not in memory.
    second = await DiskCachedEmbedder(inner, cache_dir=tmp_path, model="e")("pin trâu")

    assert inner.texts == ["pin trâu"]  # the API was hit once
    assert first == second == [0.6, 0.8]


async def test_the_embedder_cache_is_usable_as_a_query_embedder(tmp_path: Path) -> None:
    # DynamicFewShot only knows the QueryEmbedder protocol: `aembed_query(text)`.
    cached = DiskCachedEmbedder(CountingEmbedder(), cache_dir=tmp_path, model="e")

    assert await cached.aembed_query("pin trâu") == [0.6, 0.8]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("e", "pin trâu"), ("e", "pin yếu")),  # another review
        (("e", "pin trâu"), ("other", "pin trâu")),  # another embedding model
        (("e", "pin trâu"), ("e", "pin trau")),  # the exact text sent, not a normalized one
    ],
)
async def test_the_query_text_and_the_model_are_the_embedding_key(
    tmp_path: Path, first: tuple[str, str], second: tuple[str, str]
) -> None:
    inner = CountingEmbedder()

    for model, text in (first, second):
        await DiskCachedEmbedder(inner, cache_dir=tmp_path, model=model)(text)

    assert len(inner.texts) == 2


async def test_embedding_errors_are_not_cached(tmp_path: Path) -> None:
    inner = FlakyEmbedder(ServerOverloadedError("overloaded"), failures=1)
    cached = DiskCachedEmbedder(inner, cache_dir=tmp_path, model="e")

    with pytest.raises(ServerOverloadedError):
        await cached("x")

    assert _files(tmp_path, "*.json") == []
    assert await cached("x") == [0.6, 0.8]  # the next run asks the API again


async def test_embedding_cache_entries_hold_no_review_text(tmp_path: Path) -> None:
    # evals/.cache is gitignored, but the file name and body still must not need the text.
    await DiskCachedEmbedder(CountingEmbedder(), cache_dir=tmp_path, model="e")("pin trâu")

    [entry] = _files(tmp_path, "*.json")
    assert "pin" not in entry.name
    assert "pin" not in entry.read_text(encoding="utf-8")
    assert _files(tmp_path, "*.part") == []


async def test_a_corrupted_embedding_entry_fails_loudly(tmp_path: Path) -> None:
    cached = DiskCachedEmbedder(CountingEmbedder(), cache_dir=tmp_path, model="e")
    await cached("x")
    [entry] = _files(tmp_path, "*.json")
    entry.write_text('{"format": 1, "model": "e", "vector": "oops"}', encoding="utf-8")

    with pytest.raises(ValueError, match=entry.name):
        await cached("x")


class SlowEmbedder(CountingEmbedder):
    """Takes `seconds` on the fake clock, like a real request would."""

    def __init__(self, clock: FakeClock, seconds: float) -> None:
        super().__init__()
        self.clock = clock
        self.seconds = seconds

    async def aembed_query(self, text: str) -> list[float]:
        self.clock.now += self.seconds
        return await super().aembed_query(text)


async def test_the_embedding_latency_is_measured_and_stored(tmp_path: Path) -> None:
    # T19: dynamic few-shot latency includes the query embedding, so the cache keeps the
    # original request's latency, like DiskCachedCall keeps the model call's.
    clock = FakeClock()
    cached = DiskCachedEmbedder(
        SlowEmbedder(clock, 0.25), cache_dir=tmp_path, model="e", clock=clock
    )

    vector, latency_ms = await cached.timed("pin trâu")

    assert vector == [0.6, 0.8]
    assert latency_ms == pytest.approx(250.0)


async def test_a_replayed_embedding_reports_the_original_latency(tmp_path: Path) -> None:
    clock = FakeClock()
    inner = SlowEmbedder(clock, 0.25)
    await DiskCachedEmbedder(inner, cache_dir=tmp_path, model="e", clock=clock)("pin trâu")

    # A later run: reading the disk takes no time on this clock, the original 250 ms is kept.
    replay = DiskCachedEmbedder(inner, cache_dir=tmp_path, model="e", clock=clock)
    vector, latency_ms = await replay.timed("pin trâu")

    assert inner.texts == ["pin trâu"]  # no second request
    assert (vector, latency_ms) == ([0.6, 0.8], pytest.approx(250.0))


async def test_an_entry_written_before_latencies_were_kept_has_none(tmp_path: Path) -> None:
    cached = DiskCachedEmbedder(CountingEmbedder(), cache_dir=tmp_path, model="e")
    await cached("x")
    [entry] = _files(tmp_path, "*.json")
    entry.write_text('{"format": 1, "model": "e", "vector": [0.6, 0.8]}', encoding="utf-8")

    assert await cached.timed("x") == ([0.6, 0.8], None)  # unknown, not zero


@pytest.mark.parametrize("latency", ['"fast"', "-1", "null"])
async def test_a_corrupted_latency_fails_loudly(tmp_path: Path, latency: str) -> None:
    cached = DiskCachedEmbedder(CountingEmbedder(), cache_dir=tmp_path, model="e")
    await cached("x")
    [entry] = _files(tmp_path, "*.json")
    entry.write_text(
        f'{{"format": 1, "model": "e", "vector": [0.6, 0.8], "latency_ms": {latency}}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=entry.name):
        await cached.timed("x")


async def test_query_embeddings_are_spaced_start_to_start() -> None:
    clock = FakeClock()
    throttled = ThrottledEmbedder(
        CountingEmbedder(), min_interval_s=0.7, clock=clock, sleep=clock.sleep
    )

    await throttled("a")  # first call: no wait
    clock.now += 0.2
    await throttled("b")  # waits the remaining 0.5 s
    clock.now += 5.0
    await throttled("c")  # no wait

    assert clock.slept == [pytest.approx(0.5)]


async def test_a_transient_embedding_error_is_retried() -> None:
    clock = FakeClock()
    inner = FlakyEmbedder(ServerOverloadedError("overloaded"), failures=2)
    retrying = RetryingEmbedder(inner, max_attempts=3, sleep=clock.sleep)

    assert await retrying("x") == [0.6, 0.8]
    assert inner.texts == ["x", "x", "x"]
    assert len(clock.slept) == 2  # one backoff wait before each retry


async def test_embedding_retries_stop_after_max_attempts() -> None:
    clock = FakeClock()
    inner = FlakyEmbedder(ServerOverloadedError("overloaded"), failures=5)

    with pytest.raises(ServerOverloadedError):
        await RetryingEmbedder(inner, max_attempts=3, sleep=clock.sleep)("x")

    assert len(inner.texts) == 3


async def test_a_permanent_embedding_error_is_not_retried() -> None:
    # A 400 fails the same way every time: retrying would only burn the daily quota.
    clock = FakeClock()
    inner = FlakyEmbedder(BadRequestError("bad input"), failures=1)

    with pytest.raises(BadRequestError):
        await RetryingEmbedder(inner, max_attempts=3, sleep=clock.sleep)("x")

    assert inner.texts == ["x"]
    assert clock.slept == []
