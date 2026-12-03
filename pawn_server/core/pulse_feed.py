"""Pulse feeds: what a pulse has seen, readable by you and by Pawn (docs/BROWSE.md#feeds).

The diff in :mod:`pulses` decides *when to alert* from ``state.last``. This
module keeps *what was seen*: every entry with its latest data, when it first
and last showed up, when it changed, left, or alerted, a short numeric history
(an HN score over time, a price), and per-run counts for the feed's chart.

The display spec (``browse_pulses.display``) says how a feed renders: which
field is the title, which is the link, typed columns, default sort, table or
cards, charts. It is inferred from the first good run and can be changed by the
user or the agent without re-approving the recipe (it never changes what the
browser does).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

from sqlalchemy import select

from pawn_agent.utils.db import BrowsePulse, BrowsePulseEntry, BrowsePulseRun, _get_session

logger = logging.getLogger(__name__)

HISTORY_KEEP = 100
RUN_KEEP = 500
GONE_KEEP = 1000
STATUSES = ("current", "all", "unread", "alerted", "saved", "gone", "new")
MARKS = ("read", "unread", "save", "unsave")
COLUMN_TYPES = ("text", "number", "link", "date", "image", "tag")
VIEWS = ("table", "cards")
CHART_KINDS = ("line", "bar", "spark")
#: Pseudo-fields every entry has, usable in sort and columns.
META_FIELDS = ("_first_seen", "_last_seen", "_changed")

_NUMBER_RE = re.compile(r"^\s*[-+]?[€$£¥]?\s*\d[\d.,' ]*\s*(%|[A-Za-z€$£¥]{1,4})?\s*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?")
_DATE_NAME_RE = re.compile(r"(date|time|_at$|^at$|published|updated|created|posted|when)", re.I)
_IMAGE_RE = re.compile(r"\.(png|jpe?g|gif|webp|avif|svg)(\?|$)", re.I)
LINK_NAMES = ("url", "link", "href", "permalink", "page")
TITLE_NAMES = ("title", "name", "headline", "subject", "label", "summary", "text")
IMAGE_NAMES = ("image", "img", "thumbnail", "thumb", "picture", "photo", "cover")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _entries(output: Any, id_field: str) -> list[tuple[str, dict[str, Any]]]:
    """``(key, entry)`` pairs, the same keying as :func:`pulses.diff`."""
    if isinstance(output, list):
        out = []
        for entry in output:
            if isinstance(entry, dict) and entry.get(id_field) not in (None, ""):
                out.append((str(entry[id_field]), entry))
        return out
    if isinstance(output, dict):
        return [("True", {"_page": True, **output})]
    return []


def number(value: Any) -> Optional[float]:
    """A number when *value* clearly is one (``589``, ``"€ 1.299"``, ``"12%"``), else None.

    Stricter than :func:`pulses.num`: titles that merely contain digits are not numbers.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str) and len(value) <= 32 and _NUMBER_RE.match(value):
        from pawn_server.core.pulses import num  # noqa: PLC0415

        found = num(value)
        return None if math.isnan(found) else found
    return None


def numbers(entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in entry.items():
        if key.startswith("_"):
            continue
        found = number(value)
        if found is not None:
            out[key] = found
    return out


# ── Ingest ────────────────────────────────────────────────────────────────


def ingest(
    dsn: str,
    pulse_id: str,
    output: Any,
    id_field: str,
    *,
    alerted: Iterable[str] = (),
    schema: Optional[dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Optional[dict[str, Any]]:
    """Fold one good run's *output* into the pulse's feed. Never raises.

    Returns the run's counts (``new``, ``changed``, ``gone``, ``count``,
    ``alerted``) or None when the feed tables are missing.
    """
    try:
        return _ingest(dsn, pulse_id, output, id_field, set(alerted), schema, now or _now())
    except Exception as exc:  # noqa: BLE001 — the feed is a view; never break the pulse
        logger.warning("pulse %s feed not updated: %s", pulse_id, exc)
        return None


def _ingest(
    dsn: str,
    pulse_id: str,
    output: Any,
    id_field: str,
    alerted: set[str],
    schema: Optional[dict[str, Any]],
    now: datetime,
) -> dict[str, Any]:
    pairs = _entries(output, id_field)
    stamp = now.isoformat(timespec="seconds")
    counts = {"count": len(pairs), "new": 0, "changed": 0, "gone": 0, "alerted": 0}
    with _get_session(dsn) as db:
        rows = {
            r.key: r
            for r in db.scalars(
                select(BrowsePulseEntry).where(BrowsePulseEntry.pulse_id == pulse_id)
            ).all()
        }
        present: set[str] = set()
        for key, entry in pairs:
            if key in present:
                continue
            present.add(key)
            nums = numbers(entry)
            row = rows.get(key)
            if row is None:
                row = BrowsePulseEntry(
                    id=uuid.uuid4().hex[:16],
                    pulse_id=pulse_id,
                    key=key,
                    data=entry,
                    history=[{"t": stamp, **nums}] if nums else [],
                    first_seen_at=now,
                    last_seen_at=now,
                    saved=False,
                )
                db.add(row)
                rows[key] = row
                counts["new"] += 1
            else:
                if _digest(row.data) != _digest(entry):
                    row.data = entry
                    row.changed_at = now
                    counts["changed"] += 1
                history = list(row.history or [])
                last = {k: v for k, v in (history[-1] if history else {}).items() if k != "t"}
                if nums and nums != last:
                    history.append({"t": stamp, **nums})
                    row.history = history[-HISTORY_KEEP:]
                row.last_seen_at = now
                row.gone_at = None
            if key in alerted:
                row.alerted_at = now
                row.read_at = None
                counts["alerted"] += 1
        for key, row in rows.items():
            if key not in present and row.gone_at is None:
                row.gone_at = now
                counts["gone"] += 1
        db.add(
            BrowsePulseRun(
                id=uuid.uuid4().hex[:16],
                pulse_id=pulse_id,
                run_at=now,
                metrics=_metrics([e for _, e in pairs]),
                **counts,
            )
        )
        pulse = db.get(BrowsePulse, pulse_id)
        if pulse is not None and not pulse.display:
            pulse.display = infer_display(schema, [e for _, e in pairs], id_field)
        db.flush()
        _prune(db, pulse_id)
    return counts


def _metrics(entries: list[dict[str, Any]]) -> dict[str, Any]:
    columns: dict[str, list[float]] = {}
    for entry in entries:
        for key, value in numbers(entry).items():
            columns.setdefault(key, []).append(value)
    return {
        key: {
            "min": min(vals),
            "max": max(vals),
            "avg": round(sum(vals) / len(vals), 3),
            "sum": round(sum(vals), 3),
        }
        for key, vals in columns.items()
        if vals
    }


def _prune(db: Any, pulse_id: str) -> None:
    old_runs = db.scalars(
        select(BrowsePulseRun)
        .where(BrowsePulseRun.pulse_id == pulse_id)
        .order_by(BrowsePulseRun.run_at.desc())
        .offset(RUN_KEEP)
    ).all()
    for row in old_runs:
        db.delete(row)
    old_gone = db.scalars(
        select(BrowsePulseEntry)
        .where(
            BrowsePulseEntry.pulse_id == pulse_id,
            BrowsePulseEntry.gone_at.is_not(None),
            BrowsePulseEntry.saved.is_(False),
        )
        .order_by(BrowsePulseEntry.gone_at.desc())
        .offset(GONE_KEEP)
    ).all()
    for row in old_gone:
        db.delete(row)


def forget(dsn: str, pulse_id: str) -> None:
    """Drop a deleted pulse's feed."""
    try:
        with _get_session(dsn) as db:
            for model in (BrowsePulseEntry, BrowsePulseRun):
                for row in db.scalars(select(model).where(model.pulse_id == pulse_id)).all():
                    db.delete(row)
    except Exception as exc:  # noqa: BLE001
        logger.info("pulse %s feed not dropped: %s", pulse_id, exc)


# ── Display spec ──────────────────────────────────────────────────────────


def _field_type(name: str, values: list[Any]) -> str:
    lname = name.lower()
    present = [v for v in values if v not in (None, "")]
    if not present:
        return "text"
    strings = [v for v in present if isinstance(v, str)]
    if lname in IMAGE_NAMES or (strings and all(_IMAGE_RE.search(s) for s in strings)):
        return "image"
    if strings and all(s.startswith(("http://", "https://")) for s in strings):
        return "link"
    if all(isinstance(v, bool) for v in present):
        return "tag"
    if all(number(v) is not None for v in present):
        return "date" if _DATE_NAME_RE.search(lname) and _looks_epoch(present) else "number"
    if strings and (all(_DATE_RE.match(s) for s in strings) or _DATE_NAME_RE.search(lname)):
        if all(_DATE_RE.match(s) for s in strings):
            return "date"
    if strings and len(strings) == len(present):
        distinct = {s for s in strings}
        short = all(len(s) <= 24 for s in strings)
        if short and len(present) >= 4 and len(distinct) <= max(3, len(present) // 3):
            return "tag"
    return "text"


def _looks_epoch(values: list[Any]) -> bool:
    nums = [number(v) or 0 for v in values]
    return all(1e9 <= n <= 1e13 for n in nums)


def infer_display(
    schema: Optional[dict[str, Any]], sample: list[dict[str, Any]], id_field: str = "id"
) -> dict[str, Any]:
    """A display spec from the recipe schema and a run's entries (heuristics, no model)."""
    props = ((schema or {}).get("items") or schema or {}).get("properties") or {}
    order: list[str] = []
    for entry in sample[:50]:
        for key in entry:
            if not key.startswith("_") and key not in order:
                order.append(key)
    for key in props:
        if key not in order:
            order.append(key)
    types = {k: _field_type(k, [e.get(k) for e in sample[:50]]) for k in order}
    for key, prop in props.items():
        if types.get(key) == "text" and (prop or {}).get("type") in ("number", "integer"):
            types[key] = "number"

    def first(names: Iterable[str], kinds: tuple[str, ...]) -> Optional[str]:
        for name in names:
            for key in order:
                if key.lower() == name and types[key] in kinds:
                    return key
        return None

    link = first(LINK_NAMES, ("link",)) or next((k for k in order if types[k] == "link"), None)
    title = first(TITLE_NAMES, ("text", "tag")) or next(
        (k for k in order if types[k] == "text"), None
    )
    title = title or link or (id_field if id_field in order else (order[0] if order else None))
    image = next((k for k in order if types[k] == "image"), None)
    rank = {"number": 0, "tag": 1, "date": 2, "link": 3, "text": 4, "image": 5}
    columns = []
    for key in sorted(order, key=lambda k: (rank.get(types[k], 9), order.index(k))):
        if key == title:
            continue
        # The id usually duplicates the link (HN: id is the story URL).
        if key == id_field and link and key != link:
            if all(str(e.get(key)) == str(e.get(link)) for e in sample[:50]):
                continue
        col: dict[str, Any] = {"field": key, "type": types[key]}
        if types[key] == "link":
            col["label"] = "site" if key == link else key
        if types[key] == "number":
            col["chart"] = "spark"
        columns.append(col)
    numbers_ = [c["field"] for c in columns if c["type"] == "number"]
    dates = [c["field"] for c in columns if c["type"] == "date"]
    sort = (
        {"field": numbers_[0], "desc": True}
        if numbers_
        else {"field": dates[0] if dates else "_first_seen", "desc": True}
    )
    charts: list[dict[str, Any]] = [{"kind": "bar", "y": "new"}, {"kind": "line", "y": "count"}]
    if numbers_:
        charts.append({"kind": "line", "y": f"{numbers_[0]}.max"})
    return {
        "title": title,
        "link": link,
        "image": image,
        "columns": columns,
        "sort": sort,
        "view": "cards" if image else "table",
        "charts": charts,
        "inferred": True,
    }


class DisplayError(ValueError):
    pass


def clean_display(spec: Any) -> dict[str, Any]:
    """Validate a display spec from the user or the agent (raises :class:`DisplayError`)."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as exc:
            raise DisplayError(f"display is not JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise DisplayError("display must be an object")

    def field(value: Any, what: str) -> Optional[str]:
        if value in (None, ""):
            return None
        if not isinstance(value, str) or len(value) > 80:
            raise DisplayError(f"{what} must be a field name")
        return value

    out: dict[str, Any] = {
        "title": field(spec.get("title"), "title"),
        "link": field(spec.get("link"), "link"),
        "image": field(spec.get("image"), "image"),
    }
    columns = []
    for col in spec.get("columns") or []:
        if isinstance(col, str):
            col = {"field": col}
        if not isinstance(col, dict) or not field(col.get("field"), "column field"):
            raise DisplayError("each column needs a field")
        kind = col.get("type") or "text"
        if kind not in COLUMN_TYPES:
            raise DisplayError(f"column type must be one of {', '.join(COLUMN_TYPES)}")
        clean = {"field": col["field"], "type": kind}
        if col.get("label"):
            clean["label"] = str(col["label"])[:40]
        if col.get("hidden"):
            clean["hidden"] = True
        if col.get("chart") in ("spark",):
            clean["chart"] = "spark"
        columns.append(clean)
    out["columns"] = columns[:30]
    sort = spec.get("sort") or {}
    if isinstance(sort, str):
        sort = {"field": sort.lstrip("-"), "desc": sort.startswith("-")}
    if sort:
        out["sort"] = {"field": field(sort.get("field"), "sort"), "desc": bool(sort.get("desc"))}
    view = spec.get("view") or "table"
    if view not in VIEWS:
        raise DisplayError("view must be table or cards")
    out["view"] = view
    charts = []
    for chart in spec.get("charts") or []:
        if not isinstance(chart, dict) or chart.get("kind") not in CHART_KINDS:
            raise DisplayError(f"chart kind must be one of {', '.join(CHART_KINDS)}")
        charts.append({"kind": chart["kind"], "y": field(chart.get("y"), "chart y") or "count"})
    out["charts"] = charts[:6]
    return out


def display_of(dsn: str, pulse_id: str) -> Optional[dict[str, Any]]:
    with _get_session(dsn) as db:
        row = db.get(BrowsePulse, pulse_id)
        return dict(row.display) if row is not None and row.display else None


# ── Reading ───────────────────────────────────────────────────────────────


def _host(url: Any) -> str:
    try:
        return (urlparse(str(url)).hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def entry_view(row: BrowsePulseEntry, since: Optional[datetime] = None) -> dict[str, Any]:
    data = {k: v for k, v in (row.data or {}).items() if k != "_page"}
    return {
        "id": row.id,
        "pulse_id": row.pulse_id,
        "key": row.key,
        "data": data,
        "first_seen_at": _iso(row.first_seen_at),
        "last_seen_at": _iso(row.last_seen_at),
        "changed_at": _iso(row.changed_at),
        "gone_at": _iso(row.gone_at),
        "alerted_at": _iso(row.alerted_at),
        "read": row.read_at is not None,
        "saved": bool(row.saved),
        "fresh": bool(since and row.first_seen_at and row.first_seen_at > since),
        "updated": bool(since and row.changed_at and row.changed_at > since),
        "history": list(row.history or []),
    }


def _previous_run(db: Any, pulse_id: str) -> Optional[datetime]:
    """When the run before the latest one happened: entries after it are fresh."""
    runs = db.scalars(
        select(BrowsePulseRun.run_at)
        .where(BrowsePulseRun.pulse_id == pulse_id)
        .order_by(BrowsePulseRun.run_at.desc())
        .limit(2)
    ).all()
    return runs[1] if len(runs) == 2 else None


def parse_since(text: Optional[str]) -> Optional[datetime]:
    """``24h`` / ``7d`` / ``30m`` / an ISO time → a UTC naive datetime."""
    if not text:
        return None
    match = re.match(r"^\s*(\d+)\s*([mhd])\s*$", text)
    if match:
        size = {"m": 60, "h": 3600, "d": 86400}[match.group(2)]
        return _now() - timedelta(seconds=int(match.group(1)) * size)
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise DisplayError("since must look like 24h, 7d or an ISO time") from exc
    if value.tzinfo:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def list_entries(
    dsn: str,
    pulse_id: str,
    *,
    status: str = "current",
    since: Optional[datetime] = None,
    q: Optional[str] = None,
    keys: Optional[list[str]] = None,
    limit: int = 500,
    offset: int = 0,
) -> dict[str, Any]:
    """Entries of one feed, newest first, with totals for the filter chips."""
    if status not in STATUSES:
        raise DisplayError(f"status must be one of {', '.join(STATUSES)}")
    with _get_session(dsn) as db:
        pulse = db.get(BrowsePulse, pulse_id)
        prev = _previous_run(db, pulse_id)
        rows = db.scalars(
            select(BrowsePulseEntry)
            .where(BrowsePulseEntry.pulse_id == pulse_id)
            .order_by(BrowsePulseEntry.first_seen_at.desc(), BrowsePulseEntry.key)
        ).all()
        views = [entry_view(r, prev) for r in rows]
        display = dict(pulse.display) if pulse is not None and pulse.display else None
    current = [v for v in views if not v["gone_at"]]
    totals = {
        "current": len(current),
        "all": len(views),
        "unread": sum(1 for v in current if not v["read"]),
        "alerted": sum(1 for v in views if v["alerted_at"]),
        "saved": sum(1 for v in views if v["saved"]),
        "gone": sum(1 for v in views if v["gone_at"]),
        "new": sum(1 for v in current if v["fresh"]),
    }
    picked = {
        "current": current,
        "all": views,
        "unread": [v for v in current if not v["read"]],
        "alerted": [v for v in views if v["alerted_at"]],
        "saved": [v for v in views if v["saved"]],
        "gone": [v for v in views if v["gone_at"]],
        "new": [v for v in current if v["fresh"]],
    }[status]
    if keys:
        wanted = set(keys)
        picked = [v for v in picked if v["key"] in wanted]
    if since is not None:
        cut = since.isoformat()
        picked = [
            v
            for v in picked
            if (v["first_seen_at"] or "") >= cut
            or (v["changed_at"] or "") >= cut
            or (v["alerted_at"] or "") >= cut
        ]
    if q:
        needle = q.lower()
        picked = [v for v in picked if needle in json.dumps(v["data"], ensure_ascii=False).lower()]
    total = len(picked)
    return {
        "entries": picked[offset : offset + max(1, min(limit, 2000))],
        "total": total,
        "totals": totals,
        "display": display,
        "previous_run_at": _iso(prev),
    }


def entries_by_id(dsn: str, ids: list[str]) -> dict[str, dict[str, Any]]:
    """Entries by their row id (board wire cards), any pulse."""
    if not ids:
        return {}
    try:
        with _get_session(dsn) as db:
            rows = db.scalars(select(BrowsePulseEntry).where(BrowsePulseEntry.id.in_(ids))).all()
            return {r.id: entry_view(r) for r in rows}
    except Exception:  # noqa: BLE001 — no feed tables
        return {}


def wire_entries(dsn: str, pulse_id: str, *, limit: int = 12) -> list[dict[str, Any]]:
    """What a board shows of a pulse: alerted, saved and unread entries first."""
    try:
        found = list_entries(dsn, pulse_id, status="current", limit=2000)
    except Exception:  # noqa: BLE001 — no feed tables
        return []
    rank = sorted(
        found["entries"],
        key=lambda e: (
            not e["alerted_at"],
            not e["saved"],
            e["read"],
            not e["fresh"],
            -(datetime.fromisoformat(e["first_seen_at"]).timestamp() if e["first_seen_at"] else 0),
        ),
    )
    return rank[:limit]


def mark(dsn: str, pulse_id: str, keys: Optional[list[str]], action: str) -> int:
    """Mark entries read / unread / saved / unsaved (``keys=None``: every current one)."""
    if action not in MARKS:
        raise DisplayError(f"mark must be one of {', '.join(MARKS)}")
    now = _now()
    changed = 0
    with _get_session(dsn) as db:
        query = select(BrowsePulseEntry).where(BrowsePulseEntry.pulse_id == pulse_id)
        if keys is None:
            query = query.where(BrowsePulseEntry.gone_at.is_(None))
        else:
            query = query.where(BrowsePulseEntry.key.in_(keys or [""]))
        for row in db.scalars(query).all():
            if action == "read" and row.read_at is None:
                row.read_at = now
            elif action == "unread" and row.read_at is not None:
                row.read_at = None
            elif action == "save" and not row.saved:
                row.saved = True
            elif action == "unsave" and row.saved:
                row.saved = False
            else:
                continue
            changed += 1
    return changed


def unread_counts(dsn: str, pulse_ids: Optional[list[str]] = None) -> dict[str, int]:
    """Unread current entries per pulse (for list badges and the chat dock)."""
    try:
        with _get_session(dsn) as db:
            query = select(BrowsePulseEntry.pulse_id).where(
                BrowsePulseEntry.read_at.is_(None), BrowsePulseEntry.gone_at.is_(None)
            )
            if pulse_ids is not None:
                query = query.where(BrowsePulseEntry.pulse_id.in_(pulse_ids or [""]))
            out: dict[str, int] = {}
            for pid in db.scalars(query).all():
                out[pid] = out.get(pid, 0) + 1
            return out
    except Exception:  # noqa: BLE001 — no feed tables yet
        return {}


def series(dsn: str, pulse_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
    """Per-run counts and numeric aggregates, oldest first (the feed chart)."""
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(BrowsePulseRun)
            .where(BrowsePulseRun.pulse_id == pulse_id)
            .order_by(BrowsePulseRun.run_at.desc())
            .limit(limit)
        ).all()
        return [
            {
                "t": _iso(r.run_at),
                "count": r.count,
                "new": r.new,
                "changed": r.changed,
                "gone": r.gone,
                "alerted": r.alerted,
                "metrics": r.metrics or {},
            }
            for r in reversed(rows)
        ]


# ── Text for the agent ────────────────────────────────────────────────────


def entry_title(data: dict[str, Any], display: Optional[dict[str, Any]] = None) -> str:
    field = (display or {}).get("title")
    for key in ([field] if field else []) + list(TITLE_NAMES) + ["id"]:
        value = data.get(key) if key else None
        if value not in (None, ""):
            return str(value)
    return json.dumps(data, ensure_ascii=False, default=str)[:160]


def entry_link(data: dict[str, Any], display: Optional[dict[str, Any]] = None) -> Optional[str]:
    field = (display or {}).get("link")
    for key in ([field] if field else []) + list(LINK_NAMES) + ["id"]:
        value = data.get(key) if key else None
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


def entry_line(data: dict[str, Any], display: Optional[dict[str, Any]] = None) -> str:
    """``title — url (score 589, …)`` for briefs, alert cards and tool output."""
    title = entry_title(data, display)
    link = entry_link(data, display)
    shown = {(display or {}).get("title"), (display or {}).get("link"), "id"}
    extras = []
    for col in (display or {}).get("columns") or []:
        key = col.get("field")
        if key in shown or col.get("hidden") or col.get("type") in ("link", "image", "text"):
            continue
        if data.get(key) not in (None, ""):
            extras.append(f"{key} {data[key]}")
    if not display:
        extras = [f"{k} {v}" for k, v in numbers(data).items()][:4]
    line = title[:200]
    if link and link != title:
        line += f" — {link}"
    if extras:
        line += f" ({', '.join(extras[:5])})"
    return line


def feed_text(dsn: str, pulse_id: str, **kwargs: Any) -> dict[str, Any]:
    """What ``pulse_feed`` prints: entries as compact dicts the model can read."""
    found = list_entries(dsn, pulse_id, **kwargs)
    display = found["display"]
    out = []
    for e in found["entries"]:
        hist = e["history"]
        trend = {}
        if len(hist) >= 2:
            for key, value in hist[-1].items():
                if key != "t" and isinstance(hist[0].get(key), (int, float)):
                    trend[key] = f"{hist[0][key]:g} → {value:g}"
        out.append(
            {
                "key": e["key"],
                "title": entry_title(e["data"], display),
                "url": entry_link(e["data"], display),
                "data": e["data"],
                "first_seen": e["first_seen_at"],
                "alerted": e["alerted_at"],
                "read": e["read"],
                "saved": e["saved"],
                "gone": bool(e["gone_at"]),
                **({"trend": trend} if trend else {}),
            }
        )
    return {"total": found["total"], "totals": found["totals"], "entries": out}
