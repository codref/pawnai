"""Reminder drops: a drop with a due time.

Revision ID: 0064
Revises: 0063
Create Date: 2026-12-17

- ``portal_drops.remind_at`` (naive UTC) and ``remind_state``
  (pending | fired | done | failed): set by "ricordami …" / "remind me …" and
  fired by the ``reminders`` loop in ``pawn-server serve``
  (docs/QUICK_DROP.md "Reminders", docs/PORTAL.md "Drops").
- ``fired_at``, ``remind_device``, ``when_text``, ``remind_guess``,
  ``remind_tries``: delivery bookkeeping and display.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0064"
down_revision: Union[str, None] = "0063"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = (
    ("remind_at", lambda: sa.Column("remind_at", sa.DateTime(), nullable=True)),
    ("remind_state", lambda: sa.Column("remind_state", sa.String(), nullable=True)),
    ("fired_at", lambda: sa.Column("fired_at", sa.DateTime(), nullable=True)),
    ("remind_device", lambda: sa.Column("remind_device", sa.String(), nullable=True)),
    ("when_text", lambda: sa.Column("when_text", sa.String(), nullable=True)),
    (
        "remind_guess",
        lambda: sa.Column("remind_guess", sa.Boolean(), nullable=False, server_default=sa.false()),
    ),
    (
        "remind_tries",
        lambda: sa.Column("remind_tries", sa.Integer(), nullable=False, server_default="0"),
    ),
)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    cols = {c["name"] for c in inspector.get_columns("portal_drops")}
    for name, make in _COLUMNS:
        if name not in cols:
            op.add_column("portal_drops", make())
    indexes = {i["name"] for i in inspector.get_indexes("portal_drops")}
    for name in ("remind_at", "remind_state"):
        index = f"ix_portal_drops_{name}"
        if index not in indexes:
            op.create_index(index, "portal_drops", [name])


def downgrade() -> None:
    op.drop_index("ix_portal_drops_remind_state", table_name="portal_drops")
    op.drop_index("ix_portal_drops_remind_at", table_name="portal_drops")
    for name, _make in reversed(_COLUMNS):
        op.drop_column("portal_drops", name)
