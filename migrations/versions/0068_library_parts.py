"""Text of books read on the e-reader, by chapter.

Revision ID: 0068
Revises: 0067
Create Date: 2026-12-30

``library_parts`` holds the chapters of ``kind: book`` library items
(docs/LIBRARY.md#books). The text stays out of the vault note on purpose: what
reads notes must never pull a whole book into a prompt.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0068"
down_revision: Union[str, None] = "0067"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if "library_parts" in set(sa.inspect(op.get_bind()).get_table_names()):
        return
    op.create_table(
        "library_parts",
        sa.Column("item_id", sa.String(), primary_key=True),
        sa.Column("idx", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("title", sa.String(), nullable=False, server_default=""),
        sa.Column("level", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("page_from", sa.Integer(), nullable=True),
        sa.Column("page_to", sa.Integer(), nullable=True),
        sa.Column("page_starts", sa.JSON(), nullable=True),
        sa.Column("chars", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("hash", sa.String(), nullable=False, server_default=""),
        sa.Column("indexed", sa.String(), nullable=False, server_default=""),
        sa.Column("markdown", sa.Text(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("summary_state", sa.String(), nullable=False, server_default="none"),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_library_parts_summary_state", "library_parts", ["summary_state"])


def downgrade() -> None:
    op.drop_table("library_parts")
