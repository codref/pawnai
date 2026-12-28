"""Quality loop: turn evidence, issues and flags (docs/QUALITY.md)."""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0065"
down_revision: Union[str, None] = "0064"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEXES = (
    ("quality_turns", "conversation"),
    ("quality_turns", "created_at"),
    ("quality_issues", "status"),
    ("quality_issues", "last_seen"),
    ("quality_flags", "issue_id"),
    ("quality_flags", "run_id"),
    ("quality_flags", "message_id"),
)


def upgrade() -> None:
    have = set(sa.inspect(op.get_bind()).get_table_names())
    if "quality_turns" not in have:
        op.create_table(
            "quality_turns",
            sa.Column("run_id", sa.String(), primary_key=True),
            sa.Column("conversation", sa.String(), nullable=True),
            sa.Column("source", sa.String(), nullable=False, server_default="other"),
            sa.Column("model", sa.String(), nullable=False, server_default=""),
            sa.Column("skill", sa.String(), nullable=True),
            sa.Column("prompt", sa.Text(), nullable=True),
            sa.Column("answer", sa.Text(), nullable=True),
            sa.Column("stopped", sa.String(), nullable=True),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("steps", sa.JSON(), nullable=True),
            sa.Column("checks", sa.JSON(), nullable=True),
            sa.Column("info", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
    if "quality_issues" not in have:
        op.create_table(
            "quality_issues",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("fingerprint", sa.String(), nullable=False, unique=True),
            sa.Column("aliases", sa.JSON(), nullable=True),
            sa.Column("title", sa.String(), nullable=False),
            sa.Column("status", sa.String(), nullable=False, server_default="open"),
            sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("models", sa.JSON(), nullable=True),
            sa.Column("regressed", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("first_seen", sa.DateTime(), nullable=False),
            sa.Column("last_seen", sa.DateTime(), nullable=False),
            sa.Column("seen_at", sa.DateTime(), nullable=True),
            sa.Column("closed_at", sa.DateTime(), nullable=True),
            sa.Column("closed_count", sa.Integer(), nullable=False, server_default="0"),
        )
    if "quality_flags" not in have:
        op.create_table(
            "quality_flags",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("issue_id", sa.String(), nullable=False),
            sa.Column("run_id", sa.String(), nullable=True),
            sa.Column("message_id", sa.String(), nullable=True),
            sa.Column("reason", sa.String(), nullable=True),
            sa.Column("note", sa.Text(), nullable=True),
            sa.Column("surface", sa.String(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
    inspector = sa.inspect(op.get_bind())
    for table, column in _INDEXES:
        name = f"ix_{table}_{column}"
        if name not in {i["name"] for i in inspector.get_indexes(table)}:
            op.create_index(name, table, [column])


def downgrade() -> None:
    for table, column in reversed(_INDEXES):
        op.drop_index(f"ix_{table}_{column}", table_name=table)
    for table in ("quality_flags", "quality_issues", "quality_turns"):
        op.drop_table(table)
