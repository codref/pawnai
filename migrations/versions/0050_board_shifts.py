"""Boards v2 phase 3: shifts, the evidence × claims ratings, merged cards.

Revision ID: 0050
Revises: 0049
Create Date: 2026-12-07

- ``portal_board_shifts``: one working session by Pawn on a board (trigger,
  status, progress, budget used, report, verdict and state before/after).
- ``portal_board_ratings``: how a card bears on a claim (for / against /
  resolves / neutral), written by shifts or the user.
- ``portal_board_entries.fact_ref``: a ``merged`` card restates this one.

See docs/plans/BOARDS_V2.md.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0050"
down_revision: Union[str, None] = "0049"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    have = {c["name"] for c in inspector.get_columns("portal_board_entries")}
    if "fact_ref" not in have:
        with op.batch_alter_table("portal_board_entries") as t:
            t.add_column(sa.Column("fact_ref", sa.String(), nullable=True))
    tables = set(inspector.get_table_names())
    if "portal_board_ratings" not in tables:
        op.create_table(
            "portal_board_ratings",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("board", sa.String(), nullable=False, index=True),
            sa.Column("ref", sa.String(), nullable=False),
            sa.Column("claim_ref", sa.String(), nullable=False),
            sa.Column("rating", sa.String(), nullable=False),
            sa.Column("why", sa.Text(), nullable=True),
            sa.Column("by", sa.String(), nullable=False, server_default="pawn"),
            sa.Column("shift_id", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint("board", "ref", "claim_ref", name="uq_portal_board_ratings_cell"),
        )
    if "portal_board_shifts" not in tables:
        op.create_table(
            "portal_board_shifts",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("board", sa.String(), nullable=False, index=True),
            sa.Column("trigger", sa.String(), nullable=False),
            sa.Column("status", sa.String(), nullable=False, server_default="queued"),
            sa.Column("progress", sa.String(), nullable=True),
            sa.Column("job_id", sa.String(), nullable=True),
            sa.Column("started_at", sa.DateTime(), nullable=True),
            sa.Column("ended_at", sa.DateTime(), nullable=True),
            sa.Column("budget_used", sa.JSON(), nullable=True),
            sa.Column("stats", sa.JSON(), nullable=True),
            sa.Column("report_md", sa.Text(), nullable=True),
            sa.Column("verdict_before", sa.JSON(), nullable=True),
            sa.Column("verdict_after", sa.JSON(), nullable=True),
            sa.Column("state_before", sa.String(), nullable=True),
            sa.Column("state_after", sa.String(), nullable=True),
            sa.Column("error", sa.Text(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("portal_board_shifts")
    op.drop_table("portal_board_ratings")
    with op.batch_alter_table("portal_board_entries") as t:
        t.drop_column("fact_ref")
