"""Async engine and session factory.

Building either opens no connection: the first query does. So an unreachable database
never stops the app from starting; `/readyz` (T12) is what checks the connection.

Supabase offers two poolers (SPEC §3):
- session pooler, port 5432: behaves like a direct connection. The recommended setup.
- transaction pooler, port 6543 (PgBouncer-style): consecutive transactions may run on
  different server connections, so prepared statements cannot be cached or reused, and
  their auto-numbered names can collide between clients.
"""

import uuid
from typing import Any

from pydantic import SecretStr
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

TRANSACTION_POOLER_PORT = 6543


def _unique_statement_name() -> str:
    return f"__asyncpg_{uuid.uuid4()}__"


def engine_options(url: str) -> dict[str, Any]:
    """Keyword arguments for `create_async_engine`, chosen from the URL's port."""
    options: dict[str, Any] = {
        # Ping before handing out a pooled connection: the server or the network may have
        # closed it while idle, and the request would fail instead of reconnecting.
        "pool_pre_ping": True,
        "connect_args": {},
    }
    if make_url(url).port == TRANSACTION_POOLER_PORT:
        options["poolclass"] = NullPool  # the pooler pools; a second pool only holds slots
        options["connect_args"] = {
            "statement_cache_size": 0,  # asyncpg's cache
            "prepared_statement_cache_size": 0,  # SQLAlchemy's asyncpg adapter cache
            "prepared_statement_name_func": _unique_statement_name,
        }
    return options


def build_engine(url: SecretStr) -> AsyncEngine:
    raw = url.get_secret_value()
    # SQLAlchemy masks the password in str(engine.url) and repr(engine).
    return create_async_engine(raw, **engine_options(raw))


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: objects stay readable after commit. Otherwise the next
    # attribute access reloads from the DB, an implicit query that fails in async code.
    return async_sessionmaker(engine, expire_on_commit=False)
