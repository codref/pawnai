"""Portal appearance: entry icons/headers and tag colours (docs/PORTAL.md).

Revision ID: 0042
Revises: 0041
Create Date: 2026-12-05
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0042"
down_revision: Union[str, None] = "0041"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("portal_entry_styles"):
        op.create_table(
            "portal_entry_styles",
            sa.Column("target_kind", sa.String(), primary_key=True),
            sa.Column("target_ref", sa.String(), primary_key=True),
            sa.Column("icon", sa.String(), nullable=True),
            sa.Column("icon_tint", sa.String(), nullable=True),
            sa.Column("header", sa.JSON(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
        )
    if not inspector.has_table("portal_tag_styles"):
        op.create_table(
            "portal_tag_styles",
            sa.Column("tag", sa.String(), primary_key=True),
            sa.Column("color", sa.String(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("portal_tag_styles")
    op.drop_table("portal_entry_styles")
