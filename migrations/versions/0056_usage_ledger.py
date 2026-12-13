"""Usage ledger for Settings → Usage & analytics.

Revision ID: 0056
Revises: 0055
Create Date: 2026-12-13

- ``usage_llm_calls``: one row per LLM call (tokens, latency, model, source).
- ``usage_tool_calls``: one row per CliTool run inside an agent turn.
See ``pawn_agent/core/usage.py``, ``pawn_server/core/analytics.py`` and
docs/PORTAL.md#analytics.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0056"
down_revision: Union[str, None] = "0055"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "usage_llm_calls" not in tables:
        op.create_table(
            "usage_llm_calls",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("ts", sa.DateTime(), nullable=False),
            sa.Column("model", sa.String(), nullable=False, server_default=""),
            sa.Column("provider", sa.String(), nullable=True),
            sa.Column("source", sa.String(), nullable=False, server_default="other"),
            sa.Column("purpose", sa.String(), nullable=True),
            sa.Column("conversation", sa.String(), nullable=True),
            sa.Column("run_id", sa.String(), nullable=True),
            sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("reasoning_tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("elapsed_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("ok", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("error_kind", sa.String(), nullable=True),
        )
        op.create_index("ix_usage_llm_calls_ts", "usage_llm_calls", ["ts"])
        op.create_index("ix_usage_llm_calls_run_id", "usage_llm_calls", ["run_id"])
    if "usage_tool_calls" not in tables:
        op.create_table(
            "usage_tool_calls",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("ts", sa.DateTime(), nullable=False),
            sa.Column("run_id", sa.String(), nullable=True),
            sa.Column("conversation", sa.String(), nullable=True),
            sa.Column("source", sa.String(), nullable=False, server_default="other"),
            sa.Column("tool", sa.String(), nullable=False),
            sa.Column("skill", sa.String(), nullable=True),
            sa.Column("returncode", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("ok", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("elapsed_ms", sa.Float(), nullable=True),
            sa.Column("output_chars", sa.Integer(), nullable=False, server_default="0"),
        )
        op.create_index("ix_usage_tool_calls_ts", "usage_tool_calls", ["ts"])
        op.create_index("ix_usage_tool_calls_run_id", "usage_tool_calls", ["run_id"])
        op.create_index("ix_usage_tool_calls_tool", "usage_tool_calls", ["tool"])


def downgrade() -> None:
    op.drop_table("usage_tool_calls")
    op.drop_table("usage_llm_calls")
