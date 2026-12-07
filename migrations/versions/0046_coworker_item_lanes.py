"""Coworker item lanes: where an item belongs (inbox, approvals, watch, ledger,
feed). Set when the item is created (``pawn_agent/core/coworker/admission.py``);
existing rows start in ``inbox`` until ``pawn-server coworker route --apply``.

Revision ID: 0046
Revises: 0045
Create Date: 2026-12-07
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0046"
down_revision: Union[str, None] = "0045"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "coworker_items"
INDEX = "ix_coworker_items_lane"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "lane" not in {c["name"] for c in inspector.get_columns(TABLE)}:
        op.add_column(TABLE, sa.Column("lane", sa.String(), nullable=False, server_default="inbox"))
    if INDEX not in {i["name"] for i in inspector.get_indexes(TABLE)}:
        op.create_index(INDEX, TABLE, ["lane"])


def downgrade() -> None:
    op.drop_index(INDEX, table_name=TABLE)
    op.drop_column(TABLE, "lane")
