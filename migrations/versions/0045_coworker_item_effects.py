"""Coworker item effects: outbox for triage side effects (notes, thread appends,
label embeddings) worked in the background by ``pawn-server serve``.

Revision ID: 0045
Revises: 0044
Create Date: 2026-12-07
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0045"
down_revision: Union[str, None] = "0044"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "coworker_item_effects"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if TABLE in inspector.get_table_names():
        return
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("item_id", sa.String(), nullable=False),
        sa.Column("effect", sa.String(), nullable=False),
        sa.Column("args", sa.JSON(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("next_at", sa.DateTime(), nullable=True),
        sa.Column("done_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_coworker_item_effects_item_id", TABLE, ["item_id"])
    op.create_index("ix_coworker_item_effects_pending", TABLE, ["done_at", "next_at"])


def downgrade() -> None:
    op.drop_index("ix_coworker_item_effects_pending", table_name=TABLE)
    op.drop_index("ix_coworker_item_effects_item_id", table_name=TABLE)
    op.drop_table(TABLE)
