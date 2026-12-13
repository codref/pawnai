"""Mirror the Outlook calendar into ``pawn: event`` notes (docs/CONNECTORS.md).

Plain code, no model: the extension returns the window's events (with
attendees and join links for the first ``detail_days``) and this module
upserts them into ``planner.events_dir``.

Rules:

- Key: ``outlook_key`` (Outlook's per-occurrence item id, hashed). A note made
  before the mirror (manual, clip, ``event_upsert``) is adopted when its join
  link or its title + start match.
- Pawn's own fields are never touched: ``## Prep``, notes, snippets,
  ``focus``, ``session_id``.
- An Outlook note in a covered day that Outlook no longer returns gets
  ``cancelled: true`` (never deleted, so prep survives); it is cleared when the
  event shows up again. Days of a week the browser could not read are left
  alone.
- Cancelled or declined events that have no note yet are not created.

The future is a mirror, not memory: these notes are overwritten on every sync
and are not fed to emergence.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional
from urllib.parse import quote
from uuid import uuid4

from pawn_core.vault import VaultNotFound, VaultWriteDenied, dump_frontmatter, parse_frontmatter
from pawn_server.core import planner
from pawn_server.core.connectors import call, result_or_raise
from pawn_server.core.connectors.outlook import (
    attendee_names,
    describe_events,
    in_window,
    normalize_events,
)

logger = logging.getLogger(__name__)

OUTLOOK_ITEM_URL = "https://outlook.cloud.microsoft/calendar/item/{id}"
#: Frontmatter the mirror owns (written on every sync).
_OWNED_EXTRA = ("outlook_key", "outlook_uid", "my_response", "show_as", "all_day", "synced_at")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _window(cfg: Any, days: int, today: str = "") -> tuple[str, str]:
    start = date.fromisoformat(today or planner._today(cfg))
    return start.isoformat(), (start + timedelta(days=max(1, days) - 1)).isoformat()


def fetch_window(
    cfg: Any,
    start_day: str,
    end_day: str,
    *,
    detail_until: str = "",
    device: str = "",
    runner: Optional[Callable[..., dict[str, Any]]] = None,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Read Outlook for ``[start_day, end_day]``; returns normalized events + coverage."""
    args: dict[str, Any] = {"from": start_day, "to": end_day}
    if detail_until:
        args["detail_until"] = detail_until
    view = (runner or call)(
        cfg, "outlook", "calendar.range", args, device=device, timeout_s=timeout_s
    )
    result = result_or_raise(view)
    tz_name = planner._timezone_name(cfg)
    raws = list(result.get("events") or []) + list(result.get("details") or [])
    events = normalize_events(raws, tz_name)
    covered = sorted(
        {str(d) for d in result.get("covered_days") or [] if start_day <= str(d) <= end_day}
    )
    return {
        "events": events,
        "in_window": [e for e in events if in_window(e, start_day, end_day)],
        "covered_days": covered,
        "complete": bool(result.get("complete"))
        and len(covered) >= _days_between(start_day, end_day),
        "method": str(result.get("method") or ""),
        "warnings": [str(w) for w in result.get("warnings") or []][:10],
    }


def _days_between(start_day: str, end_day: str) -> int:
    return (date.fromisoformat(end_day) - date.fromisoformat(start_day)).days + 1


def _norm_title(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def _note_fields(ev: dict[str, Any]) -> dict[str, Any]:
    """Frontmatter values the mirror writes for one Outlook event."""
    start = ev["start"][:10] if ev["all_day"] else ev["start"]
    end = "" if ev["all_day"] else ev["end"]
    fields: dict[str, Any] = {
        "title": planner.idea_filename_title(ev["title"]) or "event",
        "start": start,
        "end": end,
        "source": "outlook",
        "source_url": (
            OUTLOOK_ITEM_URL.format(id=quote(ev["outlook_id"], safe="")) if ev["outlook_id"] else ""
        ),
        "organizer": ev["organizer"],
        "location": ev["location"],
        "fingerprint": ev["key"],
        "outlook_key": ev["key"],
        "outlook_uid": ev["uid"],
        "my_response": ev["my_response"],
        "show_as": ev["show_as"],
        "all_day": ev["all_day"],
    }
    if ev["detailed"]:
        fields["attendees"] = attendee_names(ev)
        fields["meeting_url"] = ev["meeting_url"]
    elif ev["meeting_url"]:
        fields["meeting_url"] = ev["meeting_url"]
    return fields


def _apply(meta: dict[str, Any], fields: dict[str, Any], *, cancelled: bool) -> dict[str, Any]:
    out = dict(meta)
    for key, value in fields.items():
        if key == "attendees":
            if value:
                out[key] = list(value)
            else:
                out.pop(key, None)
        elif key == "all_day":
            if value:
                out[key] = True
            else:
                out.pop(key, None)
        elif value in ("", None):
            if key in ("start", "title", "source", "fingerprint", "outlook_key"):
                continue
            out.pop(key, None)
        else:
            out[key] = value
    if cancelled:
        out["cancelled"] = True
    else:
        out.pop("cancelled", None)
    return out


def _same(old: dict[str, Any], new: dict[str, Any]) -> bool:
    keys = (set(old) | set(new)) - {"synced_at"}
    return all(old.get(k) == new.get(k) for k in keys)


class _Index:
    """Existing event notes, findable by Outlook key, join link, title + start."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.by_key: dict[str, dict[str, Any]] = {}
        self.by_meet: dict[str, dict[str, Any]] = {}
        self.by_title: dict[tuple[str, str], dict[str, Any]] = {}
        for ev in events:
            if ev.get("outlook_key"):
                self.by_key[ev["outlook_key"]] = ev
                continue
            meet = planner.event_identity_url(str(ev.get("meeting_url") or ""))
            if meet:
                self.by_meet.setdefault(meet, ev)
            self.by_title.setdefault((_norm_title(ev.get("title")), ev.get("start") or ""), ev)

    def find(self, ev: dict[str, Any], fields: dict[str, Any]) -> Optional[dict[str, Any]]:
        hit = self.by_key.get(ev["key"])
        if hit is not None:
            return hit
        meet = planner.event_identity_url(ev.get("meeting_url") or "")
        if meet and meet in self.by_meet:
            return self.by_meet.pop(meet)
        return self.by_title.pop((_norm_title(fields["title"]), fields["start"]), None)


def sync(
    cfg: Any,
    *,
    days: Optional[int] = None,
    detail_days: Optional[int] = None,
    device: str = "",
    today: str = "",
    store: Any = None,
    runner: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Mirror today … today+days-1 from Outlook into event notes. Returns a report."""
    section = getattr(getattr(cfg, "connectors", None), "outlook", None)
    days = int(days or getattr(section, "sync_days", 7) or 7)
    detail_days = int(getattr(section, "detail_days", 2) if detail_days is None else detail_days)
    start_day, end_day = _window(cfg, days, today)
    detail_until = ""
    if detail_days > 0:
        detail_until = (date.fromisoformat(start_day) + timedelta(days=detail_days - 1)).isoformat()
    fetched = fetch_window(
        cfg, start_day, end_day, detail_until=detail_until, device=device, runner=runner
    )
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    stamp = _now_iso()
    # Existing notes in the window plus a margin (moved events, adopted notes).
    margin_from = (date.fromisoformat(start_day) - timedelta(days=1)).isoformat()
    margin_to = (date.fromisoformat(end_day) + timedelta(days=7)).isoformat()
    existing = planner.list_events(cfg, date_from=margin_from, date_to=margin_to, store=store)
    index = _Index(existing)
    report: dict[str, Any] = {
        "window": {"from": start_day, "to": end_day},
        "fetched": len(fetched["in_window"]),
        "added": [],
        "updated": [],
        "cancelled": [],
        "restored": [],
        "unchanged": 0,
        "skipped": 0,
        "detailed": sum(1 for e in fetched["in_window"] if e["detailed"]),
        "complete": fetched["complete"],
        "covered_days": fetched["covered_days"],
        "method": fetched["method"],
        "warnings": fetched["warnings"],
        "errors": [],
    }
    seen_paths: set[str] = set()
    written: list[str] = []
    # Every event the browser returned counts as seen, even outside the window
    # (a meeting moved to next month is not cancelled).
    for ev in fetched["events"]:
        fields = _note_fields(ev)
        hit = index.find(ev, fields)
        if hit is None:
            if not in_window(ev, start_day, end_day):
                continue
            if ev["cancelled"] or ev["my_response"] == "declined":
                report["skipped"] += 1
                continue
            try:
                path = _create(cfg, store, ev, fields, stamp)
            except (VaultWriteDenied, planner.PlannerError) as exc:
                report["errors"].append(f"{ev['title']}: {exc}")
                continue
            written.append(path)
            seen_paths.add(path)
            report["added"].append(f"{fields['start']} {fields['title']}")
            continue
        seen_paths.add(str(hit.get("path") or ""))
        try:
            outcome, paths = _update(cfg, store, hit, fields, stamp, cancelled=ev["cancelled"])
        except (VaultWriteDenied, planner.PlannerError) as exc:
            report["errors"].append(f"{ev['title']}: {exc}")
            continue
        written.extend(paths)
        label = f"{fields['start']} {fields['title']}"
        if outcome == "unchanged":
            report["unchanged"] += 1
        elif ev["cancelled"] and not hit.get("cancelled"):
            report["cancelled"].append(label)
        elif hit.get("cancelled") and not ev["cancelled"]:
            report["restored"].append(label)
        else:
            report["updated"].append(label)
    covered = set(fetched["covered_days"])
    for ev in existing:
        path = str(ev.get("path") or "")
        if (
            not ev.get("outlook_key")
            or path in seen_paths
            or ev.get("cancelled")
            or (ev.get("day") or "") not in covered
        ):
            continue
        try:
            _, paths = _update(cfg, store, ev, {}, stamp, cancelled=True)
        except (VaultWriteDenied, planner.PlannerError) as exc:
            report["errors"].append(f"{ev.get('title')}: {exc}")
            continue
        written.extend(paths)
        report["cancelled"].append(f"{ev.get('start')} {ev.get('title')}")
    if written:
        planner.publish_vault_event(sorted(set(written)), source="planner")
    return report


def _create(cfg: Any, store: Any, ev: dict[str, Any], fields: dict[str, Any], stamp: str) -> str:
    short_id = uuid4().hex[:8]
    text = planner.render_event_note(
        event_id=f"evt_{short_id}",
        title=fields["title"],
        start=fields["start"],
        end=fields["end"],
        source="outlook",
        source_url=fields["source_url"],
        attendees=fields.get("attendees"),
        organizer=fields["organizer"],
        location=fields["location"],
        meeting_url=fields.get("meeting_url", ""),
        fingerprint=fields["fingerprint"],
    )
    meta, body = parse_frontmatter(text)
    meta = _apply(meta, {k: fields[k] for k in _OWNED_EXTRA if k in fields}, cancelled=False)
    meta["synced_at"] = stamp
    day = planner.day_from_local(fields["start"]) or planner._today(cfg)
    path = planner._event_path(cfg, day=day, title=fields["title"], short_id=short_id)
    store.write(path, dump_frontmatter(meta, body))
    return path


def _update(
    cfg: Any,
    store: Any,
    existing: dict[str, Any],
    fields: dict[str, Any],
    stamp: str,
    *,
    cancelled: bool,
) -> tuple[str, list[str]]:
    """Rewrite the mirror's fields of one note; returns (outcome, touched paths)."""
    path = str(existing.get("path") or "")
    try:
        text = store.read(path)
    except VaultNotFound as exc:
        raise planner.PlannerError(f"event note vanished: {path}", status_code=404) from exc
    meta, _ = parse_frontmatter(text)
    new_meta = _apply(meta, fields, cancelled=cancelled)
    if _same(meta, new_meta):
        return "unchanged", []
    new_meta["synced_at"] = stamp
    title = planner._meta_str(new_meta.get("title")) or str(existing.get("title") or "event")
    body = str(existing.get("body") or "")
    if title != existing.get("title"):
        body = planner._retitle_body(body, title)
    updated = planner._compose_event_text(new_meta, body, str(existing.get("prep") or ""))
    day = planner.day_from_local(planner._meta_str(new_meta.get("start"))) or planner._today(cfg)
    new_path = planner._path_for_day(cfg, path, str(existing.get("id") or ""), title, day)
    store.write(new_path, updated)
    touched = [new_path]
    if new_path != path:
        try:
            store.delete(path)
        except VaultNotFound:
            pass
        touched.append(path)
    return "updated", touched


def describe_sync(report: dict[str, Any]) -> str:
    """Short diff for the model / CLI."""
    win = report["window"]
    lines = [
        f"Outlook calendar synced for {win['from']} … {win['to']}: "
        f"{report['fetched']} events ({report['detailed']} with attendees/join links)."
    ]
    for key, label in (
        ("added", "Added"),
        ("updated", "Updated"),
        ("restored", "Back on"),
        ("cancelled", "Cancelled"),
    ):
        items = report.get(key) or []
        if items:
            shown = "; ".join(items[:15]) + (" …" if len(items) > 15 else "")
            lines.append(f"{label} ({len(items)}): {shown}")
    if report.get("unchanged"):
        lines.append(f"Unchanged: {report['unchanged']}.")
    if report.get("skipped"):
        lines.append(f"Not added (cancelled or declined): {report['skipped']}.")
    if not report.get("complete"):
        covered = report.get("covered_days") or []
        lines.append(
            "Warning: the browser could not read every day"
            + (f" (read: {', '.join(covered)})" if covered else "")
            + "; notes on unread days were left as they were."
        )
    for warning in report.get("warnings") or []:
        lines.append(f"Note: {warning}")
    for error in report.get("errors") or []:
        lines.append(f"Error: {error}")
    return "\n".join(lines)


def read_agenda(
    cfg: Any,
    start_day: str,
    end_day: str,
    *,
    details: bool = False,
    device: str = "",
    runner: Optional[Callable[..., dict[str, Any]]] = None,
) -> str:
    """Live agenda text for ``outlook_calendar`` (writes nothing)."""
    fetched = fetch_window(
        cfg,
        start_day,
        end_day,
        detail_until=end_day if details else "",
        device=device,
        runner=runner,
    )
    text = describe_events(fetched["in_window"], title=f"Outlook calendar {start_day} … {end_day}:")
    if not fetched["complete"]:
        text += "\n(Some days could not be read; the list may be incomplete.)"
    return text
