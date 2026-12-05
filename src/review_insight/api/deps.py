"""FastAPI dependencies shared by the /v1 routers.

The app factory puts what they need on `app.state` (settings, session factory), so tests
can build a small app with fakes instead of patching globals.
"""

import logging
import secrets
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight.api.errors import ApiError, request_id_of
from review_insight.config import Settings

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"

# auto_error=False: a missing header reaches our code, which answers with the error
# envelope instead of FastAPI's default body. Declaring it via Security also documents the
# scheme in OpenAPI (the "Authorize" button in /docs).
_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="One of the keys in API_KEYS.",
)


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _is_known_key(candidate: str, settings: Settings) -> bool:
    given = candidate.encode()
    matched = False
    for key in settings.api_keys:
        # compare_digest takes the same time wherever the first difference is, so response
        # timing does not reveal how much of a guess was right. Every key is compared (no
        # early exit), so timing does not reveal which key matched either.
        matched |= secrets.compare_digest(given, key.get_secret_value().encode())
    return matched


async def require_api_key(
    request: Request,
    api_key: Annotated[str | None, Security(_api_key_header)],
) -> None:
    """401 unless X-API-Key is one of API_KEYS. No keys configured: everything is refused."""
    if not api_key:
        raise ApiError(401, "unauthorized", f"Missing {API_KEY_HEADER} header.")
    if not _is_known_key(api_key, _settings(request)):
        # Never log the value: a mistyped key is often a real key for something else.
        logger.warning("rejected an invalid API key", extra={"request_id": request_id_of(request)})
        raise ApiError(401, "unauthorized", "Invalid API key.")


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """One session per request, always closed.

    It never commits: code after `yield` may run after the response is sent, so a failed
    commit there would hide behind a 200. Services commit explicitly before answering;
    anything left uncommitted (a bug, an exception) is rolled back here.
    """
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as session:
        try:
            yield session
        finally:
            if session.in_transaction():
                await session.rollback()
