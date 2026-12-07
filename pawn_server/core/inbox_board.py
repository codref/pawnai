"""Inbox board (``GET /v1/portal/inbox/board``): the kanban view in one call.

Columns (docs/plans/INBOX_V2.md, phases 3-4):

- **approvals**: open items in the ``approvals`` lane (a strip above the board).
- **incoming**: open ``inbox`` items. Session items are grouped into one card
  per session (title, one-line summary and what else the session produced);
  the rest (manual, pulse, schedule…) are lone cards.
- **today**: planned checks for today, carried ones first (the Day checklist).
- **week**: planned checks on the next 7 days, by day.
- **watch**: open ``watch`` items grouped by person, each with the rule that
  put it there, plus snoozed items (they come back on their date).
- **done**: done / filed / task items touched today.

Everything is read from the DB (no vault), so the board loads as fast as the
item list. Every drop on the board maps to an existing item action.
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from typing import Any, Optional

from sqlalchemy import select

logger = logging.getLogger(__name__)

_SPEAKER = re.compile(r"^speaker[_ ]?\d+$", re.IGNORECASE)
_OPEN = ("new", "notified")
_DONE = ("done", "filed", "task")
WEEK_DAYS = 7


def _first_sentence(text: Optional[str], limit: int = 160) -> str:
    one = " ".join(str(text or "").split())
    if not one:
        return ""
    cut = re.split(r"(?<=[.!?])\s", one, maxsplit=1)[0]
    return cut if len(cut) <= limit else cut[: limit - 1].rstrip() + "…"


def _session_meta(dsn: str, session_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Title and one-line summary per session (latest analysis)."""
    if not session_ids:
        return {}
    try:
        from pawn_server.core.sessions_api import _load_analyses  # noqa: PLC0415

        analyses = _load_analyses(dsn, session_ids)
    except Exception as exc:  # noqa: BLE001 - titles are decoration
        logger.debug("board session titles skipped: %s", exc)
        return {}
    out: dict[str, dict[str, Any]] = {}
    for sid, a in analyses.items():
        out[sid] = {
            "title": str(getattr(a, "title", "") or "") or None,
            "summary": _first_sentence(getattr(a, "summary", None)) or None,
        }
    return out


def _open_rows_for_sessions(dsn: str, session_ids: list[str]) -> list[dict[str, Any]]:
    """Open items (every lane) of these sessions, for the card's counts."""
    if not session_ids:
        return []
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    with _get_session(dsn) as db:
        rows = db.scalars(
            select(CoworkerItem)
            .where(CoworkerItem.source_kind == "session")
            .where(CoworkerItem.source_ref.in_(session_ids))
            .where(CoworkerItem.status.in_(itemdb.OPEN_STATUSES))
        ).all()
        return [itemdb.item_dict(r) for r in rows]


def _done_today(cfg: Any) -> list[dict[str, Any]]:
    from pawn_agent.core.coworker import admission  # noqa: PLC0415
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    start = admission.day_start(cfg).replace(tzinfo=None)
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem)
            .where(CoworkerItem.status.in_(_DONE))
            .where(CoworkerItem.updated_at >= start)
            .order_by(CoworkerItem.updated_at.desc())
            .limit(100)
        ).all()
        return [itemdb.item_dict(r) for r in rows]


def session_card(
    sid: str,
    mine: list[dict[str, Any]],
    every: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """One Incoming card for a session: its inbox items plus what else it made."""
    lanes: dict[str, int] = {}
    unknown = 0
    for row in every:
        lane = str(row.get("lane") or "inbox")
        lanes[lane] = lanes.get(lane, 0) + 1
        if _SPEAKER.match(str(row.get("owner") or "").strip()):
            unknown += 1
    newest = max((str(r.get("created_at") or "") for r in mine), default="")
    return {
        "key": f"session:{sid}",
        "source_kind": "session",
        "source_ref": sid,
        "title": meta.get("title") or f"Session · {sid}",
        "summary": meta.get("summary"),
        "created_at": newest or None,
        "items": mine,
        "counts": {
            "for_you": len(mine),
            "ledger": lanes.get("ledger", 0),
            "impacts": lanes.get("watch", 0),
            "fold": lanes.get("fold", 0),
            "unknown_speakers": unknown,
        },
    }


def watch_groups(cfg: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Watch items grouped by person, biggest group first."""
    from pawn_agent.core.coworker import admission  # noqa: PLC0415

    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        owner = " ".join(str(row.get("owner") or "").split())
        key = owner.lower() or "~"
        group = groups.setdefault(
            key, {"person": owner or None, "items": [], "threads": [], "kinds": {}}
        )
        group["items"].append({**row, "reason": admission.watch_reason(row, cfg)})
        thread = str(row.get("thread") or "").strip()
        if thread and thread not in group["threads"]:
            group["threads"].append(thread)
        kind = str(row.get("kind") or "")
        group["kinds"][kind] = group["kinds"].get(kind, 0) + 1
    return sorted(
        groups.values(),
        key=lambda g: (g["person"] is None, -len(g["items"]), str(g["person"] or "")),
    )


def build_board(cfg: Any) -> dict[str, Any]:
    from pawn_agent.core.coworker import admission, checks  # noqa: PLC0415
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    dsn = cfg.db_dsn
    icfg = admission.inbox_cfg(cfg)
    today = checks.today_local(cfg)

    approvals = itemdb.list_items(dsn, statuses=list(_OPEN), lanes=[admission.APPROVALS], limit=100)
    incoming_rows = itemdb.list_items(dsn, statuses=list(_OPEN), lanes=[admission.INBOX], limit=300)
    watch_rows = itemdb.list_items(dsn, statuses=list(_OPEN), lanes=[admission.WATCH], limit=200)
    snoozed = itemdb.list_items(dsn, statuses=["snoozed"], limit=200)
    planned = itemdb.list_items(dsn, statuses=[checks.PLANNED], limit=500)

    # Incoming: one card per session, lone cards for the rest, newest first.
    by_session: dict[str, list[dict[str, Any]]] = {}
    lone: list[dict[str, Any]] = []
    for row in incoming_rows:
        if row.get("source_kind") == "session" and row.get("source_ref"):
            by_session.setdefault(str(row["source_ref"]), []).append(row)
        else:
            lone.append(row)
    sids = list(by_session)
    meta = _session_meta(dsn, sids)
    every: dict[str, list[dict[str, Any]]] = {}
    for row in _open_rows_for_sessions(dsn, sids):
        every.setdefault(str(row["source_ref"]), []).append(row)
    cards = [
        session_card(sid, rows, every.get(sid, rows), meta.get(sid, {}))
        for sid, rows in by_session.items()
    ]
    for row in lone:
        cards.append({"key": f"item:{row['id']}", "item": row, "created_at": row.get("created_at")})
    cards.sort(key=lambda c: str(c.get("created_at") or ""), reverse=True)

    # Today and the week read the same checks as the Day checklist.
    today_cards: list[dict[str, Any]] = []
    week: dict[str, list[dict[str, Any]]] = {}
    end = (date.fromisoformat(today) + timedelta(days=WEEK_DAYS)).isoformat()
    for row in planned:
        cday = checks.check_day_of(row)
        if not cday:
            continue
        if cday <= today:
            today_cards.append({**row, "carried": cday < today})
        elif cday <= end:
            week.setdefault(cday, []).append(row)
    today_cards.sort(
        key=lambda r: (not r["carried"], checks.check_day_of(r), str(r.get("created_at") or ""))
    )
    days = [
        (date.fromisoformat(today) + timedelta(days=n)).isoformat() for n in range(1, WEEK_DAYS + 1)
    ]
    week_cols = [{"day": d, "items": week.get(d, [])} for d in days]

    snoozed.sort(key=lambda r: str(r.get("snooze_until") or ""))
    return {
        "today": today,
        "limits": {"today": int(getattr(icfg, "today_limit", 5) or 5)},
        "watch_days": int(getattr(icfg, "watch_days", 7) or 7),
        "approvals": approvals,
        "incoming": cards,
        "today_items": today_cards,
        "week": week_cols,
        "watch": watch_groups(cfg, watch_rows),
        "snoozed": snoozed,
        "done": _done_today(cfg),
        "lanes": itemdb.count_open_by_lane(dsn),
    }
