"""Session kind: ``manual`` takes vs ``ambient`` conversations.

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-01

``session_state.kind`` is ``manual`` for every existing session. An always-on
recorder sends ``kind: ambient`` on ``transcribe-diarize``; those sessions are
diarized but ``session_completed`` skips coworker item extraction.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0037"
down_revision: Union[str, None] = "0036"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    if not insp.has_table("session_state"):
        return
    if "kind" in {c["name"] for c in insp.get_columns("session_state")}:
        return
    op.add_column(
        "session_state",
        sa.Column("kind", sa.String(), nullable=False, server_default="manual"),
    )


def downgrade() -> None:
    op.drop_column("session_state", "kind")
