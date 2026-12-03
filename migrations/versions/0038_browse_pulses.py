"""Browse pulses: recipes run on a schedule (docs/BROWSE.md).

Revision ID: 0038
Revises: 0037
Create Date: 2026-12-03
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0038"
down_revision: Union[str, None] = "0037"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if sa.inspect(bind).has_table("browse_pulses"):
        return
    op.create_table(
        "browse_pulses",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("recipe", sa.String(), nullable=False),
        sa.Column("sha256", sa.String(), nullable=False),
        sa.Column("pending_sha256", sa.String(), nullable=True),
        sa.Column("device", sa.String(), nullable=False, server_default=""),
        sa.Column("schedule_kind", sa.String(), nullable=False, server_default="interval"),
        sa.Column("interval_seconds", sa.Integer(), nullable=True),
        sa.Column("cron_expression", sa.String(), nullable=True),
        sa.Column("timezone", sa.String(), nullable=False, server_default="UTC"),
        sa.Column("condition_kind", sa.String(), nullable=False, server_default="new"),
        sa.Column("condition", sa.Text(), nullable=True),
        sa.Column("interrupt", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("status", sa.String(), nullable=False, server_default="proposed"),
        sa.Column("paused_reason", sa.Text(), nullable=True),
        sa.Column("state", sa.JSON(), nullable=True),
        sa.Column("failures", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("repairs", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("next_run_at", sa.DateTime(), nullable=True),
        sa.Column("last_run_at", sa.DateTime(), nullable=True),
        sa.Column("last_alert_at", sa.DateTime(), nullable=True),
        sa.Column("approved_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_browse_pulses_recipe", "browse_pulses", ["recipe"])
    op.create_index("ix_browse_pulses_status", "browse_pulses", ["status"])
    op.create_index("ix_browse_pulses_next_run_at", "browse_pulses", ["next_run_at"])


def downgrade() -> None:
    op.drop_table("browse_pulses")
