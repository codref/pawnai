"""Pulse feeds: entries, runs, subscriptions, display spec (docs/BROWSE.md#feeds).

Revision ID: 0040
Revises: 0039
Create Date: 2026-12-03
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0040"
down_revision: Union[str, None] = "0039"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("browse_pulses")}
    if "display" not in columns:
        op.add_column("browse_pulses", sa.Column("display", sa.JSON(), nullable=True))

    if not inspector.has_table("browse_pulse_entries"):
        op.create_table(
            "browse_pulse_entries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("pulse_id", sa.String(), nullable=False),
            sa.Column("key", sa.String(), nullable=False),
            sa.Column("data", sa.JSON(), nullable=True),
            sa.Column("history", sa.JSON(), nullable=True),
            sa.Column("first_seen_at", sa.DateTime(), nullable=True),
            sa.Column("last_seen_at", sa.DateTime(), nullable=True),
            sa.Column("changed_at", sa.DateTime(), nullable=True),
            sa.Column("gone_at", sa.DateTime(), nullable=True),
            sa.Column("alerted_at", sa.DateTime(), nullable=True),
            sa.Column("read_at", sa.DateTime(), nullable=True),
            sa.Column("saved", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.UniqueConstraint("pulse_id", "key", name="uq_browse_pulse_entries_key"),
        )
        op.create_index("ix_browse_pulse_entries_pulse_id", "browse_pulse_entries", ["pulse_id"])
        op.create_index(
            "ix_browse_pulse_entries_first_seen_at", "browse_pulse_entries", ["first_seen_at"]
        )

    if not inspector.has_table("browse_pulse_runs"):
        op.create_table(
            "browse_pulse_runs",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("pulse_id", sa.String(), nullable=False),
            sa.Column("run_at", sa.DateTime(), nullable=True),
            sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("new", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("changed", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("gone", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("alerted", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("metrics", sa.JSON(), nullable=True),
        )
        op.create_index("ix_browse_pulse_runs_pulse_id", "browse_pulse_runs", ["pulse_id"])
        op.create_index("ix_browse_pulse_runs_run_at", "browse_pulse_runs", ["run_at"])

    if not inspector.has_table("browse_pulse_subscriptions"):
        op.create_table(
            "browse_pulse_subscriptions",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("pulse_id", sa.String(), nullable=False),
            sa.Column("target_kind", sa.String(), nullable=False),
            sa.Column("target_ref", sa.String(), nullable=False),
            sa.Column("mode", sa.String(), nullable=False, server_default="alert"),
            sa.Column("cron_expression", sa.String(), nullable=True),
            sa.Column("react", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("last_delivered_at", sa.DateTime(), nullable=True),
            sa.Column("next_digest_at", sa.DateTime(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint(
                "pulse_id", "target_kind", "target_ref", name="uq_browse_pulse_subscriptions"
            ),
        )
        op.create_index(
            "ix_browse_pulse_subscriptions_pulse_id", "browse_pulse_subscriptions", ["pulse_id"]
        )
        op.create_index(
            "ix_browse_pulse_subscriptions_target_ref",
            "browse_pulse_subscriptions",
            ["target_ref"],
        )


def downgrade() -> None:
    op.drop_table("browse_pulse_subscriptions")
    op.drop_table("browse_pulse_runs")
    op.drop_table("browse_pulse_entries")
    op.drop_column("browse_pulses", "display")
