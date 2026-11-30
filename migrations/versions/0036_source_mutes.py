"""Source mutes: a whole session (or note) stops feeding attention layers.

Revision ID: 0036
Revises: 0035
Create Date: 2026-11-30

``coworker_source_mutes`` has one row per muted source. ``state`` remembers
what the mute changed (item ids, subject ids with their previous status) so
unmute restores exactly that. See docs/COWORKER.md "Muting a source".
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0036"
down_revision: Union[str, None] = "0035"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # The app's runtime ``create_all`` may have created the table already.
    if sa.inspect(op.get_bind()).has_table("coworker_source_mutes"):
        return
    op.create_table(
        "coworker_source_mutes",
        sa.Column("source_kind", sa.String(), primary_key=True),
        sa.Column("source_ref", sa.String(), primary_key=True),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("state", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("coworker_source_mutes")
