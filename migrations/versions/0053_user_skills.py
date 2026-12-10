"""User skills: approvals and switches for vault skill notes.

Revision ID: 0053
Revises: 0052
Create Date: 2026-12-10

- ``agent_user_skills``: one row per user skill (``Pawn/Skills/{slug}.md``)
  holding the approved hash, enabled flag, autonomy and auto-select override;
  ``origin='builtin'`` rows toggle a built-in skill. See
  ``pawn_agent/core/user_skills.py`` and docs/SKILLS.md.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0053"
down_revision: Union[str, None] = "0052"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if "agent_user_skills" in set(sa.inspect(bind).get_table_names()):
        return
    op.create_table(
        "agent_user_skills",
        sa.Column("slug", sa.String(), primary_key=True),
        sa.Column("origin", sa.String(), nullable=False, server_default="user"),
        sa.Column("path", sa.String(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("auto_select", sa.Boolean(), nullable=True),
        sa.Column("autonomy", sa.String(), nullable=False, server_default="confirm"),
        sa.Column("sha256_approved", sa.String(), nullable=True),
        sa.Column("sha256_seen", sa.String(), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("agent_user_skills")
