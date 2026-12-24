"""Portal notes: latest edited documents and encrypted-note parameters.

Revision ID: 0062
Revises: 0061
Create Date: 2026-12-24

- ``portal_doc_edits``: documents the user edited in the portal, newest first.
- ``portal_note_crypto``: salt, KDF settings and check value of the
  encrypted-notes passphrase (docs/PORTAL.md#encrypted-notes).
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0062"
down_revision: Union[str, None] = "0061"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = set(sa.inspect(op.get_bind()).get_table_names())
    if "portal_doc_edits" not in have:
        op.create_table(
            "portal_doc_edits",
            sa.Column("key", sa.String(), primary_key=True),
            sa.Column("title", sa.String(), nullable=False, server_default=""),
            sa.Column("auto_title", sa.String(), nullable=True),
            sa.Column("encrypted", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("edited_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_portal_doc_edits_edited_at", "portal_doc_edits", ["edited_at"])
    if "portal_note_crypto" not in have:
        op.create_table(
            "portal_note_crypto",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("kdf", sa.String(), nullable=False),
            sa.Column("iterations", sa.Integer(), nullable=False),
            sa.Column("salt", sa.String(), nullable=False),
            sa.Column("check", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("portal_note_crypto")
    op.drop_table("portal_doc_edits")
