"""Ink behind an annotation written on the e-reader.

Revision ID: 0067
Revises: 0066
Create Date: 2026-12-30

``annotation_ink`` keeps the pen strokes of a margin note made in Pawn Reader
(docs/READER.md), what Pawn read in them, and the answer to a "?" note. The
annotation itself stays a ``portal_annotations`` row, so the portal shows it
like any other web note.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0067"
down_revision: Union[str, None] = "0066"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if "annotation_ink" in set(sa.inspect(op.get_bind()).get_table_names()):
        return
    op.create_table(
        "annotation_ink",
        sa.Column("annotation_id", sa.String(), primary_key=True),
        sa.Column("device_id", sa.String(), nullable=True),
        sa.Column("strokes", sa.JSON(), nullable=True),
        sa.Column("transcript", sa.Text(), nullable=True),
        sa.Column("state", sa.String(), nullable=False, server_default="none"),
        sa.Column("tries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("answer_state", sa.String(), nullable=False, server_default="none"),
        sa.Column("answer_md", sa.Text(), nullable=True),
        sa.Column("asked", sa.Text(), nullable=True),
        sa.Column("night_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_annotation_ink_state", "annotation_ink", ["state"])
    op.create_index("ix_annotation_ink_answer_state", "annotation_ink", ["answer_state"])


def downgrade() -> None:
    op.drop_table("annotation_ink")
