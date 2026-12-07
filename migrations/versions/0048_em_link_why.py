"""Emergence links: ``why`` on ``em_links``, the one line that says why an
observation bears on a subject (board backfill, dreaming). Boards show it on
strings and cards (docs/plans/BOARDS_V2.md, phase 0).

Revision ID: 0048
Revises: 0047
Create Date: 2026-12-07
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0048"
down_revision: Union[str, None] = "0047"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "em_links"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "why" not in {c["name"] for c in inspector.get_columns(TABLE)}:
        op.add_column(TABLE, sa.Column("why", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column(TABLE, "why")
