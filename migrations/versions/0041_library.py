"""Library: saved web articles and collections (docs/LIBRARY.md).

Revision ID: 0041
Revises: 0040
Create Date: 2026-12-05
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0041"
down_revision: Union[str, None] = "0040"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("library_items"):
        op.create_table(
            "library_items",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("url", sa.String(), nullable=False),
            sa.Column("source_url", sa.String(), nullable=True),
            sa.Column("title", sa.String(), nullable=False, server_default=""),
            sa.Column("site", sa.String(), nullable=True),
            sa.Column("author", sa.String(), nullable=True),
            sa.Column("published", sa.String(), nullable=True),
            sa.Column("lang", sa.String(), nullable=True),
            sa.Column("image", sa.String(), nullable=True),
            sa.Column("note_path", sa.String(), nullable=False),
            sa.Column("status", sa.String(), nullable=False, server_default="unread"),
            sa.Column("collection", sa.String(), nullable=True),
            sa.Column("position", sa.Float(), nullable=False, server_default="0"),
            sa.Column("tags", sa.JSON(), nullable=True),
            sa.Column("auto_tags", sa.JSON(), nullable=True),
            sa.Column("summary", sa.Text(), nullable=True),
            sa.Column("key_points", sa.JSON(), nullable=True),
            sa.Column("entities", sa.JSON(), nullable=True),
            sa.Column("why", sa.Text(), nullable=True),
            sa.Column("relevance", sa.Float(), nullable=True),
            sa.Column("word_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("content_hash", sa.String(), nullable=True),
            sa.Column("enrich_status", sa.String(), nullable=False, server_default="pending"),
            sa.Column("enrich_log", sa.JSON(), nullable=True),
            sa.Column("narration_status", sa.String(), nullable=False, server_default="none"),
            sa.Column("audio_path", sa.String(), nullable=True),
            sa.Column("audio_seconds", sa.Float(), nullable=True),
            sa.Column("check_status", sa.String(), nullable=True),
            sa.Column("checked_at", sa.DateTime(), nullable=True),
            sa.Column("origin", sa.JSON(), nullable=True),
            sa.Column("saved_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.Column("read_at", sa.DateTime(), nullable=True),
            sa.Column("triaged_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint("url", name="uq_library_items_url"),
        )
        op.create_index("ix_library_items_status", "library_items", ["status"])
        op.create_index("ix_library_items_collection", "library_items", ["collection"])
        op.create_index("ix_library_items_content_hash", "library_items", ["content_hash"])
        op.create_index("ix_library_items_saved_at", "library_items", ["saved_at"])
    if not inspector.has_table("library_collections"):
        op.create_table(
            "library_collections",
            sa.Column("name", sa.String(), primary_key=True),
            sa.Column("position", sa.Float(), nullable=False, server_default="0"),
            sa.Column("color", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("library_collections")
    op.drop_table("library_items")
