"""Public share links ("dead drops").

Revision ID: 0061
Revises: 0060
Create Date: 2026-12-23

- ``portal_shares``: one expiring, optionally password-protected read-only link.
- ``portal_share_access``: who tried to open it (docs/SHARING.md).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0061"
down_revision: Union[str, None] = "0060"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = set(sa.inspect(op.get_bind()).get_table_names())
    if "portal_shares" not in have:
        op.create_table(
            "portal_shares",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("kind", sa.String(), nullable=False),
            sa.Column("ref", sa.String(), nullable=False),
            sa.Column("title", sa.String(), nullable=False, server_default=""),
            sa.Column("token_hash", sa.String(), nullable=False),
            sa.Column("mode", sa.String(), nullable=False, server_default="frozen"),
            sa.Column("options", sa.JSON(), nullable=True),
            sa.Column("password_hash", sa.String(), nullable=True),
            sa.Column("grant_key", sa.String(), nullable=False),
            sa.Column("snapshot", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("expires_at", sa.DateTime(), nullable=True),
            sa.Column("max_opens", sa.Integer(), nullable=True),
            sa.Column("opens", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_total", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("revoked_at", sa.DateTime(), nullable=True),
            sa.Column("revoked_reason", sa.String(), nullable=True),
            sa.Column("last_opened_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_portal_shares_ref", "portal_shares", ["ref"])
        op.create_index("ix_portal_shares_token_hash", "portal_shares", ["token_hash"], unique=True)
    if "portal_share_access" not in have:
        op.create_table(
            "portal_share_access",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column(
                "share_id",
                sa.String(),
                sa.ForeignKey("portal_shares.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("at", sa.DateTime(), nullable=False),
            sa.Column("ip", sa.String(), nullable=False, server_default=""),
            sa.Column("user_agent", sa.String(), nullable=False, server_default=""),
            sa.Column("outcome", sa.String(), nullable=False),
        )
        op.create_index("ix_portal_share_access_share_id", "portal_share_access", ["share_id"])


def downgrade() -> None:
    op.drop_table("portal_share_access")
    op.drop_table("portal_shares")
