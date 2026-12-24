"""Library playlists.

Revision ID: 0059
Revises: 0058
Create Date: 2026-12-23

- ``library_playlists`` and ``library_playlist_entries``: ordered lists of
  library items, repeats allowed (docs/LIBRARY.md#playlists).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0059"
down_revision: Union[str, None] = "0058"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = set(sa.inspect(op.get_bind()).get_table_names())
    if "library_playlists" not in have:
        op.create_table(
            "library_playlists",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("name", sa.String(), nullable=False, unique=True),
            sa.Column("color", sa.String(), nullable=True),
            sa.Column("position", sa.Float(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
        )
    if "library_playlist_entries" not in have:
        op.create_table(
            "library_playlist_entries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column(
                "playlist_id",
                sa.String(),
                sa.ForeignKey("library_playlists.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "item_id",
                sa.String(),
                sa.ForeignKey("library_items.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("position", sa.Float(), nullable=False, server_default="0"),
            sa.Column("added_at", sa.DateTime(), nullable=True),
        )
        for col in ("playlist_id", "item_id"):
            op.create_index(
                f"ix_library_playlist_entries_{col}", "library_playlist_entries", [col]
            )


def downgrade() -> None:
    op.drop_table("library_playlist_entries")
    op.drop_table("library_playlists")
