"""Enable row level security on every table (Supabase Data API exposure).

Supabase serves the public schema through its Data API (PostgREST) to anyone holding the
project's anon key. With RLS on and no policy, those roles can read and write nothing.
The app and Alembic connect as the table owner, which RLS does not restrict (no FORCE),
so they are unaffected. Harmless on plain Postgres (local, CI).

Written by hand: autogenerate does not track RLS. New tables need the same statement;
tests/integration/test_migrations.py fails for any public table without RLS.

Revision ID: 56bd5680aa11
Revises: 671dd64d23de
Create Date: 2026-12-05 08:17:25.558165

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "56bd5680aa11"
down_revision: str | Sequence[str] | None = "671dd64d23de"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# alembic_version too: it is in the public schema like the others.
TABLES = ("reviews", "analyses", "analysis_aspects", "batch_jobs", "alembic_version")


def upgrade() -> None:
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
