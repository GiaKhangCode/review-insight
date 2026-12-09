"""Per-API-key rate limit for /v1 (SPEC §5, T17): a token bucket per key, in memory.

Each key has a bucket of `per_minute` tokens, refilled continuously at `per_minute / 60`
tokens per second. A request takes one token; with none left it gets 429 `rate_limited`
and a Retry-After header. Every /v1 call costs one token, a batch included: a batch's
model spend is already bounded by BATCH_CONCURRENCY and its 1,000-item cap.

Known limitation: the buckets live in one process. With several replicas each replica
counts on its own, so a key could get `replicas x limit`. One replica today (SPEC §10);
a shared store (Redis) would be the fix if that changes.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request, Security

from review_insight.api.deps import api_key_header, require_api_key
from review_insight.api.errors import ApiError, ErrorEnvelope

# Documented on every /v1 router, next to the dependency that produces it.
RATE_LIMITED_RESPONSE: dict[int | str, dict[str, object]] = {
    429: {"model": ErrorEnvelope, "description": "Rate limit exceeded; see Retry-After."}
}


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float  # clock time of the last refill


class TokenBucketLimiter:
    """No lock needed: `acquire` never awaits, so on the event loop it runs to completion
    before any other request can touch the same bucket."""

    def __init__(self, *, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        if per_minute < 1:
            raise ValueError("the rate limit must be at least 1 request per minute")
        self._capacity = float(per_minute)
        self._rate = per_minute / 60.0  # tokens per second
        # Monotonic by default: a wall-clock change (NTP) cannot refill or drain buckets.
        self._clock = clock
        # One entry per valid API key: bounded by API_KEYS, since auth runs first.
        self._buckets: dict[str, _Bucket] = {}

    def acquire(self, key: str) -> float:
        """Take a token for `key`: 0.0 if allowed, else the seconds until one is available."""
        now = self._clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = _Bucket(tokens=self._capacity, updated=now)
        else:
            # Refill for the time elapsed, never above the capacity (no hoarding while idle).
            elapsed = now - bucket.updated
            bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._rate)
            bucket.updated = now

        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return 0.0
        # Refused: nothing is taken, so retrying while limited does not delay recovery.
        return (1 - bucket.tokens) / self._rate


async def rate_limit(
    request: Request,
    api_key: Annotated[str | None, Security(api_key_header)],
    _authenticated: Annotated[None, Depends(require_api_key)],
) -> None:
    """429 when the caller's key has no token left. Runs after authentication (declared as
    a dependency), so an invalid key is 401 and never gets a bucket."""
    limiter: TokenBucketLimiter = request.app.state.rate_limiter
    assert api_key is not None  # noqa: S101 - require_api_key refused a missing key
    wait_s = limiter.acquire(api_key)
    if wait_s > 0:
        raise ApiError(
            429,
            "rate_limited",
            "Too many requests for this API key; retry after the Retry-After delay.",
            # Whole seconds, rounded up: retrying at the advertised time must succeed.
            headers={"Retry-After": str(math.ceil(wait_s))},
        )
