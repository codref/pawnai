"""Boards v2 phase 1: the board ledger, the tray and the activity log.

Revision ID: 0049
Revises: 0048
Create Date: 2026-12-07

- ``portal_board_entries`` is a board's membership: each card is in the
  ``tray`` (dropped, not sorted yet), ``placed`` on the wall, or
  ``discarded`` (with the reason). It replaces ``portal_boards.pins`` and
  ``hidden``, which are copied in (pins → placed, hidden → discarded "hidden
  by you") and no longer written.
- ``portal_board_log`` records every action on a board, by the user or by
  Pawn, with what it changed, so it can be shown and undone.
- ``portal_boards`` gains ``state`` (``draft`` for a board without a
  question, ``open`` for a question board), ``autonomy``, ``budget``,
  ``sources``, ``verdict``, ``view`` (used from phase 2 on) and
  ``refreshed_at`` (when a lens last added its matches to the tray).

See docs/plans/BOARDS_V2.md.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0049"
down_revision: Union[str, None] = "0048"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

BOARD_COLUMNS = (
    ("state", sa.String(), "draft"),
    ("autonomy", sa.String(), None),
    ("budget", sa.JSON(), None),
    ("sources", sa.JSON(), None),
    ("verdict", sa.JSON(), None),
    ("view", sa.String(), None),
    ("refreshed_at", sa.DateTime(), None),
)


def _ids(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return [str(v) for v in value or [] if v]


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    have = {c["name"] for c in inspector.get_columns("portal_boards")}
    with op.batch_alter_table("portal_boards") as t:
        for name, typ, default in BOARD_COLUMNS:
            if name not in have:
                t.add_column(
                    sa.Column(
                        name,
                        typ,
                        nullable=default is None,
                        server_default=default,
                    )
                )
    tables = set(inspector.get_table_names())
    if "portal_board_entries" not in tables:
        op.create_table(
            "portal_board_entries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("board", sa.String(), nullable=False, index=True),
            sa.Column("ref", sa.String(), nullable=False),
            sa.Column("state", sa.String(), nullable=False, server_default="tray"),
            sa.Column("claim_id", sa.String(), nullable=True),
            sa.Column("side", sa.String(), nullable=True),
            sa.Column("why", sa.Text(), nullable=True),
            sa.Column("added_by", sa.String(), nullable=False, server_default="user"),
            sa.Column("shift_id", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("decided_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint("board", "ref", name="uq_portal_board_entries_board_ref"),
        )
    if "portal_board_log" not in tables:
        op.create_table(
            "portal_board_log",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("board", sa.String(), nullable=False, index=True),
            sa.Column("shift_id", sa.String(), nullable=True, index=True),
            sa.Column("at", sa.DateTime(), nullable=False, index=True),
            sa.Column("actor", sa.String(), nullable=False, server_default="user"),
            sa.Column("action", sa.String(), nullable=False),
            sa.Column("target_ref", sa.String(), nullable=True),
            sa.Column("before", sa.JSON(), nullable=True),
            sa.Column("after", sa.JSON(), nullable=True),
            sa.Column("why", sa.Text(), nullable=True),
            sa.Column("evidence_refs", sa.JSON(), nullable=True),
            sa.Column("url", sa.String(), nullable=True),
            sa.Column("undone_at", sa.DateTime(), nullable=True),
            sa.Column("undone_by", sa.String(), nullable=True),
        )

    boards = sa.table(
        "portal_boards",
        sa.column("name", sa.String()),
        sa.column("kind", sa.String()),
        sa.column("pins", sa.JSON()),
        sa.column("hidden", sa.JSON()),
        sa.column("subject_id", sa.String()),
        sa.column("state", sa.String()),
        sa.column("spec", sa.JSON()),
    )
    entries = sa.table(
        "portal_board_entries",
        sa.column("id", sa.String()),
        sa.column("board", sa.String()),
        sa.column("ref", sa.String()),
        sa.column("state", sa.String()),
        sa.column("why", sa.Text()),
        sa.column("added_by", sa.String()),
        sa.column("created_at", sa.DateTime()),
        sa.column("decided_at", sa.DateTime()),
    )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    done = {
        (r.board, r.ref) for r in bind.execute(sa.select(entries.c.board, entries.c.ref)).fetchall()
    }
    rows = []
    for b in bind.execute(
        sa.select(
            boards.c.name,
            boards.c.kind,
            boards.c.pins,
            boards.c.hidden,
            boards.c.subject_id,
            boards.c.spec,
        )
    ).fetchall():
        if b.kind == "items":
            continue
        hidden = _ids(b.hidden)
        for ref, state, why in [
            *((p, "placed", None) for p in _ids(b.pins) if p not in hidden),
            *((h, "discarded", "hidden by you") for h in hidden),
        ]:
            if (b.name, ref) in done:
                continue
            done.add((b.name, ref))
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "board": b.name,
                    "ref": ref[:300],
                    "state": state,
                    "why": why,
                    "added_by": "user",
                    "created_at": now,
                    "decided_at": now,
                }
            )
        state = "open" if b.kind == "question" and b.subject_id else "draft"
        values: dict[str, Any] = {"state": state}
        if b.kind == "lens":
            # A lens that existed before the tray puts its first matches straight
            # on the wall, so it looks as it did (boards.refresh_lens).
            spec = b.spec if isinstance(b.spec, dict) else json.loads(b.spec or "{}")
            values["spec"] = {**(spec or {}), "legacy_place": True}
        bind.execute(sa.update(boards).where(boards.c.name == b.name).values(**values))
    if rows:
        op.bulk_insert(entries, rows)


def downgrade() -> None:
    bind = op.get_bind()
    # Put the wall back into pins and the discards into hidden.
    entries = sa.table(
        "portal_board_entries",
        sa.column("board", sa.String()),
        sa.column("ref", sa.String()),
        sa.column("state", sa.String()),
    )
    boards = sa.table(
        "portal_boards",
        sa.column("name", sa.String()),
        sa.column("pins", sa.JSON()),
        sa.column("hidden", sa.JSON()),
    )
    by_board: dict[str, dict[str, list[str]]] = {}
    for e in bind.execute(sa.select(entries.c.board, entries.c.ref, entries.c.state)).fetchall():
        slot = by_board.setdefault(e.board, {"pins": [], "hidden": []})
        if e.state in ("placed", "tray"):
            slot["pins"].append(e.ref)
        elif e.state == "discarded":
            slot["hidden"].append(e.ref)
    for name, slot in by_board.items():
        bind.execute(
            sa.update(boards)
            .where(boards.c.name == name)
            .values(pins=slot["pins"], hidden=slot["hidden"])
        )
    op.drop_table("portal_board_log")
    op.drop_table("portal_board_entries")
    with op.batch_alter_table("portal_boards") as t:
        for name, _typ, _default in reversed(BOARD_COLUMNS):
            t.drop_column(name)
