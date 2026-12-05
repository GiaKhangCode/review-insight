"""Engine and session factory: built without connecting, so no database is needed here."""

import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.pool import AsyncAdaptedQueuePool, NullPool

from review_insight.config import LOCAL_DATABASE_URL
from review_insight.db.session import build_engine, build_session_factory, engine_options

SESSION_POOLER = "postgresql+asyncpg://postgres.ref:pw@aws-0-eu.pooler.supabase.com:5432/postgres"
TRANSACTION_POOLER = (
    "postgresql+asyncpg://postgres.ref:pw@aws-0-eu.pooler.supabase.com:6543/postgres"
)


@pytest.mark.parametrize("url", [LOCAL_DATABASE_URL, SESSION_POOLER])
def test_a_direct_or_session_pooled_database_gets_a_connection_pool(url: str) -> None:
    options = engine_options(url)

    assert "poolclass" not in options  # SQLAlchemy's default queue pool
    assert options["pool_pre_ping"] is True  # drop connections the server closed
    assert options["connect_args"] == {}  # prepared statements cached, as usual


def test_the_transaction_pooler_gets_no_statement_cache_and_no_pool() -> None:
    # Port 6543 (Supabase transaction mode, like PgBouncer): consecutive transactions may
    # run on different server connections, so a cached prepared statement may not exist
    # there, and two clients' auto-numbered statement names can collide.
    options = engine_options(TRANSACTION_POOLER)

    assert options["poolclass"] is NullPool  # the pooler pools; a second pool would hold
    args = options["connect_args"]
    assert args["statement_cache_size"] == 0  # asyncpg's own cache
    assert args["prepared_statement_cache_size"] == 0  # SQLAlchemy's adapter cache
    name = args["prepared_statement_name_func"]
    assert name() != name()  # unique names: no collision between clients
    assert name().startswith("__asyncpg_")


def test_the_engine_uses_asyncpg_and_hides_the_password() -> None:
    engine = build_engine(SecretStr(SESSION_POOLER))

    assert engine.dialect.driver == "asyncpg"
    assert isinstance(engine.pool, AsyncAdaptedQueuePool)
    assert "pw" not in str(engine.url)  # engines end up in logs and tracebacks
    assert "pw" not in repr(engine)


def test_building_the_engine_does_not_connect() -> None:
    # The app factory builds it at startup; an unreachable DB must not crash /healthz.
    # /readyz (T12) is the place that checks the connection.
    engine = build_engine(SecretStr("postgresql+asyncpg://u:pw@unreachable.invalid:5432/db"))

    assert engine.url.host == "unreachable.invalid"


def test_the_transaction_pooler_engine_has_no_pool_of_its_own() -> None:
    engine = build_engine(SecretStr(TRANSACTION_POOLER))

    assert isinstance(engine.pool, NullPool)


def test_sessions_keep_their_objects_usable_after_commit() -> None:
    # expire_on_commit=False: after commit, reading an attribute must not trigger an
    # implicit (and in async code, failing) reload from the database.
    factory = build_session_factory(build_engine(SecretStr(LOCAL_DATABASE_URL)))

    assert factory.class_ is AsyncSession
    assert factory.kw["expire_on_commit"] is False
