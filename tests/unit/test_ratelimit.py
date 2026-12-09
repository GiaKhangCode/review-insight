"""Token bucket per API key (T17): a fake clock drives time, so no test sleeps.

Each key has a bucket of `per_minute` tokens, refilled continuously at `per_minute / 60`
tokens per second. A request takes one token; with none left it is refused, with the
seconds until the next token (the Retry-After value).
"""

import pytest

from review_insight.api.ratelimit import TokenBucketLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _limiter(clock: FakeClock, per_minute: int = 60) -> TokenBucketLimiter:
    return TokenBucketLimiter(per_minute=per_minute, clock=clock)


def test_a_full_bucket_allows_a_burst_then_refuses(clock: FakeClock) -> None:
    limiter = _limiter(clock)

    allowed = [limiter.acquire("key-a") for _ in range(60)]

    assert allowed == [0.0] * 60  # 0.0 = allowed, no wait
    assert limiter.acquire("key-a") > 0


def test_a_refused_request_says_when_to_retry(clock: FakeClock) -> None:
    limiter = _limiter(clock)
    for _ in range(60):
        limiter.acquire("key-a")

    # 60/min = one token per second.
    assert limiter.acquire("key-a") == pytest.approx(1.0)
    clock.advance(0.25)
    assert limiter.acquire("key-a") == pytest.approx(0.75)


def test_the_retry_delay_follows_the_rate(clock: FakeClock) -> None:
    limiter = _limiter(clock, per_minute=30)  # one token every 2 s
    for _ in range(30):
        limiter.acquire("key-a")

    assert limiter.acquire("key-a") == pytest.approx(2.0)


def test_tokens_refill_with_time(clock: FakeClock) -> None:
    limiter = _limiter(clock)
    for _ in range(60):
        limiter.acquire("key-a")

    clock.advance(0.5)
    assert limiter.acquire("key-a") > 0  # half a token is not enough
    clock.advance(0.5)
    assert limiter.acquire("key-a") == 0.0
    assert limiter.acquire("key-a") > 0


def test_refused_requests_do_not_consume_tokens(clock: FakeClock) -> None:
    # A client hammering while limited must not push its own recovery further away.
    limiter = _limiter(clock)
    for _ in range(60):
        limiter.acquire("key-a")
    for _ in range(100):
        limiter.acquire("key-a")

    clock.advance(1.0)
    assert limiter.acquire("key-a") == 0.0


def test_an_idle_bucket_never_holds_more_than_its_capacity(clock: FakeClock) -> None:
    limiter = _limiter(clock)
    limiter.acquire("key-a")

    clock.advance(3600)  # an hour idle would be 3,600 tokens without the cap
    allowed = sum(limiter.acquire("key-a") == 0.0 for _ in range(100))

    assert allowed == 60


def test_each_key_has_its_own_bucket(clock: FakeClock) -> None:
    limiter = _limiter(clock, per_minute=2)
    limiter.acquire("key-a")
    limiter.acquire("key-a")

    assert limiter.acquire("key-a") > 0
    assert limiter.acquire("key-b") == 0.0  # another client is not slowed by key-a


def test_the_limit_must_be_positive(clock: FakeClock) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        TokenBucketLimiter(per_minute=0, clock=clock)


def test_it_works_with_the_default_clock() -> None:
    # The default is time.monotonic: wall-clock time can jump (NTP sync), monotonic time
    # only moves forward, so a clock change cannot refill or drain a bucket.
    limiter = TokenBucketLimiter(per_minute=1)

    assert limiter.acquire("key-a") == 0.0
    assert limiter.acquire("key-a") > 0
