"""The shared play queue.

Revision ID: 0060
Revises: 0059
Create Date: 2026-12-23

- ``player_queue``: one row holding what is queued, where playback is and
  which client holds it, so it continues on another device
  (docs/LIBRARY.md#player).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0060"
down_revision: Union[str, None] = "0059"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if "player_queue" in set(sa.inspect(op.get_bind()).get_table_names()):
        return
    op.create_table(
        "player_queue",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("entries", sa.JSON(), nullable=True),
        sa.Column("original", sa.JSON(), nullable=True),
        sa.Column("current_key", sa.String(), nullable=True),
        sa.Column("position_s", sa.Float(), nullable=False, server_default="0"),
        sa.Column("state", sa.String(), nullable=False, server_default="paused"),
        sa.Column("shuffle", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("repeat", sa.String(), nullable=False, server_default="off"),
        sa.Column("holder_id", sa.String(), nullable=True),
        sa.Column("holder_name", sa.String(), nullable=True),
        sa.Column("pickup", sa.String(), nullable=True),
        sa.Column("clients", sa.JSON(), nullable=True),
        sa.Column("rev", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("command_seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("changed_by", sa.String(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("player_queue")
