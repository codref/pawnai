"""Boards v2 phases 4-5: pages read by shifts.

Revision ID: 0051
Revises: 0050
Create Date: 2026-12-07

- ``portal_board_reads``: one web page a shift read for a board, with its
  URL, host, a quote and the brief it went into (``note_key`` under
  ``Pawn/Reads/``). A page that became evidence is the card ``read:{id}``;
  pages read but not cited (or refused by the board's Sources) are kept too,
  so the log can say what Pawn opened.

The board's Sources live in the existing ``portal_boards.sources`` column
(migration 0049); learning labels go to ``em_labels`` (``target_kind:
board_shift``). See docs/plans/BOARDS_V2.md.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0051"
down_revision: Union[str, None] = "0050"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if "portal_board_reads" in set(sa.inspect(bind).get_table_names()):
        return
    op.create_table(
        "portal_board_reads",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("board", sa.String(), nullable=False, index=True),
        sa.Column("shift_id", sa.String(), nullable=True, index=True),
        sa.Column("url", sa.String(), nullable=False),
        sa.Column("host", sa.String(), nullable=False, index=True),
        sa.Column("title", sa.String(), nullable=False, server_default=""),
        sa.Column("quote", sa.Text(), nullable=True),
        sa.Column("why", sa.Text(), nullable=True),
        # cited (a card) | read (opened, not cited) | refused (Sources said no)
        sa.Column("status", sa.String(), nullable=False, server_default="cited"),
        sa.Column("note_key", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("portal_board_reads")
