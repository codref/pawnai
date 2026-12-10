"""Browser workflows: approvals and the action log.

Revision ID: 0054
Revises: 0053
Create Date: 2026-12-10

- ``browse_workflows``: one row per workflow recipe (``kind: workflow``) with
  the approved hash, autonomy (confirm | auto) and preferred browser.
- ``browse_workflow_runs``: every workflow action (run, open, write, read,
  close), including those waiting for the user's approval.
See ``pawn_server/core/browser/workflows.py`` and docs/SKILLS.md.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0054"
down_revision: Union[str, None] = "0053"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "browse_workflows" not in tables:
        op.create_table(
            "browse_workflows",
            sa.Column("slug", sa.String(), primary_key=True),
            sa.Column("sha256_approved", sa.String(), nullable=True),
            sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("autonomy", sa.String(), nullable=False, server_default="confirm"),
            sa.Column("runs_on", sa.String(), nullable=True),
            sa.Column("last_run_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        )
    if "browse_workflow_runs" not in tables:
        op.create_table(
            "browse_workflow_runs",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("slug", sa.String(), nullable=False),
            sa.Column("sha256", sa.String(), nullable=False),
            sa.Column("op", sa.String(), nullable=False),
            sa.Column("status", sa.String(), nullable=False),
            sa.Column("args", JSONB(), nullable=True),
            sa.Column("summary", sa.Text(), nullable=True),
            sa.Column("result", JSONB(), nullable=True),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("device", sa.String(), nullable=True),
            sa.Column("tab", sa.String(), nullable=True),
            sa.Column("conversation", sa.String(), nullable=True),
            sa.Column("item_id", sa.String(), nullable=True),
            sa.Column("actor", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.create_index("ix_browse_workflow_runs_slug", "browse_workflow_runs", ["slug"])
        op.create_index("ix_browse_workflow_runs_status", "browse_workflow_runs", ["status"])
        op.create_index(
            "ix_browse_workflow_runs_conversation", "browse_workflow_runs", ["conversation"]
        )


def downgrade() -> None:
    op.drop_table("browse_workflow_runs")
    op.drop_table("browse_workflows")
