"""Archive old messages inside a portal chat.

Revision ID: 0058
Revises: 0057
Create Date: 2026-12-14

- ``portal_messages.archived_at``: set by ``/archive <date>`` in the portal
  (``POST /v1/portal/chats/{id}/archive``). Archived messages are hidden from
  the chat view but still found by portal search (docs/PORTAL.md#archiving-messages).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0058"
down_revision: Union[str, None] = "0057"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    cols = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("portal_messages")}
    if "archived_at" not in cols:
        op.add_column("portal_messages", sa.Column("archived_at", sa.DateTime(), nullable=True))


def downgrade() -> None:
    op.drop_column("portal_messages", "archived_at")
