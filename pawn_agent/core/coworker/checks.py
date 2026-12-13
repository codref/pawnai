"""Checks: "make sure this happens", looked at while planning a day.

A check is a coworker item with status ``planned`` and ``payload.check_day``
(a local ``YYYY-MM-DD``). It leaves the inbox and shows on that day's Day
checklist; an unresolved check from an earlier day is carried over onto today
until it is ticked (``done``), moved to another day, or dropped (``muted``).

Checks typed on the Day tab are items too: ``source_kind = "manual"``,
``kind = "check"``, no vault note.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from pawn_agent.core.coworker import db as itemdb

PLANNED = "planned"
DONE = "done"
MANUAL_SOURCE = ("manual", "planner")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _zone(cfg: Any) -> Any:
    name = str(getattr(getattr(cfg, "coworker", None), "timezone", "") or "UTC")
    try:
        return ZoneInfo(name)
    except Exception:
        return timezone.utc


def today_local(cfg: Any) -> str:
    return datetime.now(_zone(cfg)).date().isoformat()


def next_working_day(cfg: Any, *, after: Optional[str] = None) -> str:
    """The next Monday–Friday after *after* (default: today, local)."""
    cur = date.fromisoformat(after or today_local(cfg)) + timedelta(days=1)
    while cur.weekday() >= 5:
        cur += timedelta(days=1)
    return cur.isoformat()


def parse_check_day(cfg: Any, arg: Optional[str]) -> str:
    """``YYYY-MM-DD``, ``today`` or ``tomorrow``; anything else → next working day."""
    text = (arg or "").strip().lower()
    if _DAY_RE.match(text):
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    if text == "today":
        return today_local(cfg)
    if text == "tomorrow":
        return (date.fromisoformat(today_local(cfg)) + timedelta(days=1)).isoformat()
    return next_working_day(cfg)


def check_day_of(item: dict[str, Any]) -> str:
    return str((item.get("payload") or {}).get("check_day") or "")


def planned_payload(item: dict[str, Any], day: str) -> dict[str, Any]:
    payload = dict(item.get("payload") or {})
    payload["check_day"] = day
    payload.pop("done_at", None)
    return payload


def done_payload(item: dict[str, Any]) -> dict[str, Any]:
    payload = dict(item.get("payload") or {})
    payload["done_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return payload


def checks_for_day(dsn: str, day: str, *, today: str) -> list[dict[str, Any]]:
    """The checklist for *day*.

    Planned checks on *day*, plus (when *day* is today) planned checks from
    earlier days marked ``carried``, plus checks done for *day*. Carried
    first (oldest first), then the day's own, then done.
    """
    rows = itemdb.list_items(dsn, statuses=[PLANNED, DONE], limit=500)
    carried: list[dict[str, Any]] = []
    own: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    for row in rows:
        cday = check_day_of(row)
        if not cday:
            continue
        if row["status"] == DONE:
            if cday == day:
                done.append(row)
        elif cday == day:
            own.append({**row, "carried": False})
        elif day == today and cday < day:
            carried.append({**row, "carried": True})
    carried.sort(key=check_day_of)
    own.sort(key=lambda r: str(r.get("created_at") or ""))
    done.sort(key=lambda r: str((r.get("payload") or {}).get("done_at") or ""))
    return carried + own + [{**r, "carried": False} for r in done]


#: Longest quote kept from a check's web source.
SOURCE_QUOTE_CHARS = 2000


def check_source(source: Optional[dict[str, Any]]) -> Optional[dict[str, str]]:
    """The web page a check came from (browser companion Task), cleaned:
    ``{url, title, quote}`` with an http(s) URL, else ``None``."""
    if not isinstance(source, dict):
        return None
    url = str(source.get("url") or "").strip()[:4000]
    if not re.match(r"^https?://", url, re.I):
        return None
    out = {"url": url}
    title = " ".join(str(source.get("title") or "").split())[:300]
    quote = str(source.get("quote") or "").strip()[:SOURCE_QUOTE_CHARS]
    if title:
        out["title"] = title
    if quote:
        out["quote"] = quote
    return out


def create_check(
    cfg: Any,
    text: str,
    day: Optional[str] = None,
    *,
    source: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """A free-form check typed on the Day tab (or by the agent, or sent from
    a web page by the browser companion with ``source``)."""
    body = " ".join((text or "").split())
    src = check_source(source)
    if not body and src and src.get("quote"):
        body = " ".join(src["quote"].split())[:500]
    if not body:
        raise ValueError("a check needs text")
    cday = parse_check_day(cfg, day) if day else today_local(cfg)
    digest = hashlib.sha1(f"{body}|{cday}|{datetime.now(timezone.utc)}".encode()).hexdigest()
    return itemdb.insert_item(
        cfg.db_dsn,
        source_kind=MANUAL_SOURCE[0],
        source_ref=MANUAL_SOURCE[1],
        kind="check",
        text=body,
        fingerprint=f"check:{digest[:16]}",
        status=PLANNED,
        payload={"check_day": cday, **({"source": src} if src else {})},
    )
