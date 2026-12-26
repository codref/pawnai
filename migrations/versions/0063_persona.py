"""What the agent learned about the user, and its own space (docs/PERSONA.md).

- ``agent_memory_log``: every change the agent made to ``About me.md``, with
  the words it came from and whether the user undid it.
- ``agent_self_state``: the last version of the agent's own note ``Self.md``.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0063"
down_revision: Union[str, None] = "0062"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = set(sa.inspect(op.get_bind()).get_table_names())
    if "agent_memory_log" not in have:
        op.create_table(
            "agent_memory_log",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("op", sa.String(), nullable=False, server_default="add"),
            sa.Column("section", sa.String(), nullable=False, server_default=""),
            sa.Column("text", sa.Text(), nullable=False, server_default=""),
            sa.Column("old_text", sa.Text(), nullable=True),
            sa.Column("quote", sa.Text(), nullable=True),
            sa.Column("source", sa.String(), nullable=True),
            sa.Column("conversation", sa.String(), nullable=True),
            sa.Column("run_id", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("undone_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.create_index(
            "ix_agent_memory_log_conversation", "agent_memory_log", ["conversation"]
        )
    if "agent_self_state" not in have:
        op.create_table(
            "agent_self_state",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("text", sa.Text(), nullable=False, server_default=""),
            sa.Column("rev", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_by", sa.String(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("agent_self_state")
    op.drop_index("ix_agent_memory_log_conversation", table_name="agent_memory_log")
    op.drop_table("agent_memory_log")
