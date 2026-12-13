"""Browsing history from the browser companion (Trail).

Revision ID: 0055
Revises: 0054
Create Date: 2026-12-13

- ``web_pages``: one row per canonical URL with visit counts, dwell time and
  the readable text of pages the user stayed on.
- ``web_visits``: one row per visit (id = the extension's visit id).
See ``pawn_server/core/web_trail.py`` and docs/BROWSER_COMPANION.md#trail.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0055"
down_revision: Union[str, None] = "0054"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "web_pages" not in tables:
        op.create_table(
            "web_pages",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("url_canonical", sa.String(), nullable=False, unique=True),
            sa.Column("url", sa.String(), nullable=False),
            sa.Column("title", sa.String(), nullable=False, server_default=""),
            sa.Column("domain", sa.String(), nullable=False, server_default=""),
            sa.Column("first_seen", sa.DateTime(), nullable=True),
            sa.Column("last_seen", sa.DateTime(), nullable=True),
            sa.Column("visit_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("dwell_total_s", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("text_hash", sa.String(), nullable=True),
            sa.Column("text_chars", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("excerpt", sa.Text(), nullable=True),
            sa.Column("indexed_at", sa.DateTime(), nullable=True),
            sa.Column("library_id", sa.String(), nullable=True),
        )
        op.create_index("ix_web_pages_domain", "web_pages", ["domain"])
        op.create_index("ix_web_pages_last_seen", "web_pages", ["last_seen"])
    if "web_visits" not in tables:
        op.create_table(
            "web_visits",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column(
                "page_id",
                sa.String(),
                sa.ForeignKey("web_pages.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("visited_at", sa.DateTime(), nullable=False),
            sa.Column("left_at", sa.DateTime(), nullable=True),
            sa.Column("dwell_s", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("referrer", sa.String(), nullable=True),
            sa.Column("transition", sa.String(), nullable=True),
            sa.Column("device", sa.String(), nullable=True),
        )
        op.create_index("ix_web_visits_page_id", "web_visits", ["page_id"])
        op.create_index("ix_web_visits_visited_at", "web_visits", ["visited_at"])


def downgrade() -> None:
    op.drop_table("web_visits")
    op.drop_table("web_pages")
