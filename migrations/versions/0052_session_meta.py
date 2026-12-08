"""Sessions: user title and trash (soft delete).

Revision ID: 0052
Revises: 0051
Create Date: 2026-12-08

- ``session_meta``: one row per session the user renamed or trashed.
  ``title`` overrides the analysis title; ``deleted_at`` / ``purge_after``
  put the session in the trash until it is restored or purged by the
  ``sessions.trash_days`` loop in ``pawn-server serve``.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0052"
down_revision: Union[str, None] = "0051"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if "session_meta" in set(sa.inspect(bind).get_table_names()):
        return
    op.create_table(
        "session_meta",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("purge_after", sa.DateTime(timezone=True), nullable=True),
        sa.Column("trash_state", JSONB(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_session_meta_deleted_at", "session_meta", ["deleted_at"])


def downgrade() -> None:
    op.drop_index("ix_session_meta_deleted_at", table_name="session_meta")
    op.drop_table("session_meta")
