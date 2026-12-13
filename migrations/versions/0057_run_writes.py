"""Journal of vault writes per agent run (chat Resources dock).

Revision ID: 0057
Revises: 0056
Create Date: 2026-12-13

- ``agent_run_writes``: one row per vault write/move/delete made during an
  agent run, recorded by ``pawn_agent/core/run_writes.py``. The portal lists a
  chat's rows as its Resources (docs/PORTAL.md#chat-resources).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0057"
down_revision: Union[str, None] = "0056"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "agent_run_writes" in tables:
        return
    op.create_table(
        "agent_run_writes",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("conversation", sa.String(), nullable=True),
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("op", sa.String(), nullable=False, server_default="write"),
        sa.Column("dst_key", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_agent_run_writes_run_id", "agent_run_writes", ["run_id"])
    op.create_index("ix_agent_run_writes_conversation", "agent_run_writes", ["conversation"])


def downgrade() -> None:
    op.drop_index("ix_agent_run_writes_conversation", table_name="agent_run_writes")
    op.drop_index("ix_agent_run_writes_run_id", table_name="agent_run_writes")
    op.drop_table("agent_run_writes")
