"""Pulse origin conversation and event log (docs/BROWSE.md#pulses-in-chat).

Revision ID: 0039
Revises: 0038
Create Date: 2026-12-03
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0039"
down_revision: Union[str, None] = "0038"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("browse_pulses")}
    if "origin_conversation" not in columns:
        op.add_column("browse_pulses", sa.Column("origin_conversation", sa.String(), nullable=True))
        op.create_index(
            "ix_browse_pulses_origin_conversation", "browse_pulses", ["origin_conversation"]
        )
    if inspector.has_table("browse_pulse_events"):
        return
    op.create_table(
        "browse_pulse_events",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("pulse_id", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("actor", sa.String(), nullable=False, server_default="system"),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("item_id", sa.String(), nullable=True),
        sa.Column("data", sa.JSON(), nullable=True),
        sa.Column("conversation", sa.String(), nullable=True),
        sa.Column("delivered_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_browse_pulse_events_pulse_id", "browse_pulse_events", ["pulse_id"])
    op.create_index("ix_browse_pulse_events_conversation", "browse_pulse_events", ["conversation"])
    op.create_index("ix_browse_pulse_events_created_at", "browse_pulse_events", ["created_at"])


def downgrade() -> None:
    op.drop_table("browse_pulse_events")
    op.drop_index("ix_browse_pulses_origin_conversation", table_name="browse_pulses")
    op.drop_column("browse_pulses", "origin_conversation")
