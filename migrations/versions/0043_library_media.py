"""Library media: audio items (music, uploads), play positions, device player state.

Revision ID: 0043
Revises: 0042
Create Date: 2026-12-05
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0043"
down_revision: Union[str, None] = "0042"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = (
    sa.Column("kind", sa.String(), nullable=False, server_default="article"),
    sa.Column("media_meta", sa.JSON(), nullable=True),
    sa.Column("play_position_s", sa.Float(), nullable=True),
    sa.Column("played_at", sa.DateTime(), nullable=True),
)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    have = {c["name"] for c in inspector.get_columns("library_items")}
    for col in _COLUMNS:
        if col.name not in have:
            op.add_column("library_items", col.copy())
    indexes = {i["name"] for i in inspector.get_indexes("library_items")}
    if "ix_library_items_kind" not in indexes:
        op.create_index("ix_library_items_kind", "library_items", ["kind"])
    if "media_state" not in {c["name"] for c in inspector.get_columns("devices")}:
        op.add_column("devices", sa.Column("media_state", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("devices", "media_state")
    op.drop_index("ix_library_items_kind", table_name="library_items")
    for col in reversed(_COLUMNS):
        op.drop_column("library_items", col.name)
