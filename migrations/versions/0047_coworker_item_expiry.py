"""Coworker item expiry: ``expires_at`` on items. An untouched open item in an
expiring lane becomes ``expired`` (not a rejection) when it passes.

Revision ID: 0047
Revises: 0046
Create Date: 2026-12-07
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0047"
down_revision: Union[str, None] = "0046"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "coworker_items"
INDEX = "ix_coworker_items_expires_at"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "expires_at" not in {c["name"] for c in inspector.get_columns(TABLE)}:
        op.add_column(TABLE, sa.Column("expires_at", sa.DateTime(), nullable=True))
    if INDEX not in {i["name"] for i in inspector.get_indexes(TABLE)}:
        op.create_index(INDEX, TABLE, ["expires_at"])


def downgrade() -> None:
    op.drop_index(INDEX, table_name=TABLE)
    op.drop_column(TABLE, "expires_at")
