"""Call alerts: what was already done before each planner event.

Revision ID: 0065
Revises: 0064
Create Date: 2026-12-27

``event_alerts``: one row per event, start time and kind (prep | ping), written
by the ``event_alerts`` loop in ``pawn-server serve`` (docs/PLANNER.md "Call
alerts"). A moved event has a new start, so it is announced again.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0065"
down_revision: Union[str, None] = "0064"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if "event_alerts" in set(sa.inspect(op.get_bind()).get_table_names()):
        return
    op.create_table(
        "event_alerts",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("event_id", sa.String(), nullable=False),
        sa.Column("start", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False, server_default="working"),
        sa.Column("channel", sa.String(), nullable=True),
        sa.Column("tries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("event_id", "start", "kind", name="uq_event_alerts_once"),
    )


def downgrade() -> None:
    op.drop_table("event_alerts")
