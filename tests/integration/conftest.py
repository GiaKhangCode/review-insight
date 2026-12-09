"""Fixtures for tests against a real Postgres (SPEC §11): `docker compose up -d db`.

They use their own database (`review_insight_test` by default, or TEST_DATABASE_URL),
created and migrated once per session and emptied before every test. They never read
DATABASE_URL, so they cannot touch the dev database or Supabase.
"""

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from review_insight.db.session import build_engine, build_session_factory

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_DATABASE_URL = "postgresql+asyncpg://review:review@127.0.0.1:5433/review_insight_test"
TABLES = "reviews, analyses, analysis_aspects, batch_jobs, batch_items, fewshot_examples"


def _test_database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)
    name = make_url(url).database or ""
    # These tests delete every row: refuse anything that is not clearly a test database.
    if not name.endswith("_test"):
        raise pytest.UsageError(
            f"TEST_DATABASE_URL must name a database ending in _test, got {name!r}"
        )
    return url


async def _create_database_if_missing(url: str) -> None:
    target = make_url(url)
    # CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT, from the
    # server's maintenance database.
    admin = create_async_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": target.database},
            )
            if not exists:
                await conn.execute(text(f'CREATE DATABASE "{target.database}"'))
    finally:
        await admin.dispose()


def alembic_config() -> Config:
    return Config(str(REPO_ROOT / "alembic.ini"))


def run_alembic(url: str, action: str, *args: str) -> None:
    """Run an Alembic command against `url` (migrations/env.py reads DATABASE_URL)."""
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    try:
        getattr(command, action)(alembic_config(), *args)
    finally:
        if previous is None:
            del os.environ["DATABASE_URL"]
        else:
            os.environ["DATABASE_URL"] = previous


@pytest.fixture(scope="session")
def database_url() -> str:
    """The migrated test database. Skips locally without Postgres; fails in CI."""
    url = _test_database_url()
    try:
        asyncio.run(_create_database_if_missing(url))
    except (OSError, ConnectionError) as exc:  # nothing listening on the port
        if os.environ.get("CI"):
            raise  # CI must run these tests, never skip them silently
        pytest.skip(f"no test Postgres ({type(exc).__name__}): run `docker compose up -d db`")
    run_alembic(url, "upgrade", "head")
    return url


@pytest.fixture
def alembic(database_url: str) -> Callable[..., None]:
    """`alembic("upgrade", "head")` against the test database."""

    def run(action: str, *args: str) -> None:
        run_alembic(database_url, action, *args)

    return run


@pytest.fixture
async def session_factory(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """A session factory on an emptied database. One engine per test: each async test has
    its own event loop, and asyncpg connections belong to the loop that opened them."""
    engine = build_engine(SecretStr(database_url))
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {TABLES} CASCADE"))
    try:
        yield build_session_factory(engine)
    finally:
        await engine.dispose()


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session
