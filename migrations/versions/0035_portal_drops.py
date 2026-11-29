"""Portal drops: quick text drops nested into a timeline.

Revision ID: 0035
Revises: 0034
Create Date: 2026-11-29

``portal_drops`` holds the structure of the Drops timeline (threads, nesting,
background proposals). The text itself lives in vault notes under
``Pawn/Drops/``. See docs/PORTAL.md "Drops".
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0035"
down_revision: Union[str, None] = "0034"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "portal_drops",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("kind", sa.String(), nullable=False, server_default="drop"),
        sa.Column("note_key", sa.String(), nullable=True, unique=True),
        sa.Column("content_hash", sa.String(), nullable=True),
        sa.Column("source", sa.String(), nullable=False, server_default="portal"),
        sa.Column("device", sa.String(), nullable=True),
        sa.Column("title", sa.String(), nullable=False, server_default=""),
        sa.Column("thread_id", sa.String(), nullable=True),
        sa.Column("parent_id", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="raw"),
        sa.Column("proposal", sa.JSON(), nullable=True),
        sa.Column("extract", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("pinned", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("captured_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_portal_drops_content_hash", "portal_drops", ["content_hash"])
    op.create_index("ix_portal_drops_thread_id", "portal_drops", ["thread_id"])
    op.create_index("ix_portal_drops_parent_id", "portal_drops", ["parent_id"])
    op.create_index("ix_portal_drops_captured_at", "portal_drops", ["captured_at"])


def downgrade() -> None:
    op.drop_index("ix_portal_drops_captured_at", table_name="portal_drops")
    op.drop_index("ix_portal_drops_parent_id", table_name="portal_drops")
    op.drop_index("ix_portal_drops_thread_id", table_name="portal_drops")
    op.drop_index("ix_portal_drops_content_hash", table_name="portal_drops")
    op.drop_table("portal_drops")
