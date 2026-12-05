"""Alembic environment: runs migrations with the app's own settings and models.

- The URL comes from `Settings` (DATABASE_URL or the local default), never from
  alembic.ini, so no password is committed and Alembic targets the same database as the app.
- Connection options come from `engine_options`, so the Supabase transaction pooler works
  here too. NullPool: a migration is one short-lived connection.
- `target_metadata` is the models' metadata: `alembic revision --autogenerate` diffs the
  database against it, and `alembic check` fails if a model change has no migration.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from review_insight.config import Settings
from review_insight.db.models import Base
from review_insight.db.session import engine_options

config = context.config
if config.config_file_name is not None:
    # Logging setup from alembic.ini. disable_existing_loggers=False: the default (True)
    # silences every logger created before, e.g. the app's, when migrations run in-process
    # (integration tests, or a migration step at startup).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _database_url() -> str:
    return Settings().database_url.get_secret_value()


def _configure(**kwargs: object) -> None:
    context.configure(
        target_metadata=target_metadata,
        # Also diff server defaults (e.g. created_at DEFAULT now()), not only columns.
        compare_server_default=True,
        **kwargs,  # type: ignore[arg-type]
    )


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it (for review)."""
    _configure(url=_database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def _run_sync(connection: Connection) -> None:
    _configure(connection=connection)
    with context.begin_transaction():  # one transaction: Postgres DDL is transactional
        context.run_migrations()


async def run_migrations_online() -> None:
    url = _database_url()
    options = engine_options(url) | {"poolclass": NullPool}
    engine = create_async_engine(url, **options)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run_sync)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
