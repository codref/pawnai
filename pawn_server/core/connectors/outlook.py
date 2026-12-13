"""Outlook connector: normalize calendar events the extension returns.

The extension sends trimmed copies of new Outlook's own GraphQL results
(``data.calendarEvents.events[]`` for a week, ``data.fullCalendarEvent
.calendarEvent`` for one opened event; see docs/plans/CONNECTORS.md). Field
names follow Outlook's (``Subject``, ``Start`` in UTC, ``ResponseType`` …).
This module turns them into Pawn's event shape in the user's timezone.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_RESPONSES = {
    "Organizer": "organizer",
    "Accept": "accepted",
    "Tentative": "tentative",
    "Decline": "declined",
    "NoResponseReceived": "none",
    "Unknown": "none",
}
_SHOW_AS = {
    "Free": "free",
    "Tentative": "tentative",
    "Busy": "busy",
    "OOF": "away",
    "WorkingElsewhere": "elsewhere",
    "NoData": "",
}
_WS_RE = re.compile(r"\s+")


def _zone(name: str) -> Any:
    try:
        return ZoneInfo(name or "UTC")
    except ZoneInfoNotFoundError:
        return timezone.utc


def _parse_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def local_wall(raw: Any, tz_name: str) -> str:
    """``2026-12-14T08:30:00.000Z`` → ``2026-12-14T09:30`` in *tz_name*."""
    value = _parse_utc(raw)
    if value is None:
        return ""
    return value.astimezone(_zone(tz_name)).strftime("%Y-%m-%dT%H:%M")


def _mailbox(raw: Any) -> dict[str, str]:
    box = (raw or {}).get("Mailbox") if isinstance(raw, dict) else None
    box = box if isinstance(box, dict) else (raw if isinstance(raw, dict) else {})
    return {
        "name": str(box.get("Name") or "").strip(),
        "email": str(box.get("EmailAddress") or "").strip(),
    }


def _people(raw: Any, role: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        who = _mailbox(item)
        if not (who["name"] or who["email"]):
            continue
        out.append(
            {
                **who,
                "role": role,
                "response": _RESPONSES.get(str(item.get("ResponseType") or ""), ""),
            }
        )
    return out


def _text(raw: Any, limit: int) -> str:
    return _WS_RE.sub(" ", str(raw or "")).strip()[:limit]


def event_key(raw: dict[str, Any]) -> str:
    """Upsert key of one occurrence: Outlook's item id (per occurrence), hashed."""
    base = str(raw.get("id") or "").strip()
    if not base:
        base = f"{raw.get('UID') or ''}|{raw.get('Start') or ''}"
    return "outlook:" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]


def normalize_event(raw: dict[str, Any], tz_name: str) -> dict[str, Any]:
    """One Outlook event (list or full) → Pawn's event shape."""
    organizer = _mailbox(raw.get("Organizer"))
    attendees = _people(raw.get("RequiredAttendees"), "required") + _people(
        raw.get("OptionalAttendees"), "optional"
    )
    detailed = any(
        key in raw for key in ("RequiredAttendees", "OptionalAttendees", "OnlineMeetingJoinUrl")
    )
    location = _text(raw.get("Location"), 300)
    if not location:
        names = [
            _text((loc or {}).get("DisplayName"), 200)
            for loc in raw.get("Locations") or []
            if isinstance(loc, dict)
        ]
        location = "; ".join(n for n in names if n)
    join = str(raw.get("OnlineMeetingJoinUrl") or "").strip()
    return {
        "key": event_key(raw),
        "outlook_id": str(raw.get("id") or ""),
        "uid": str(raw.get("UID") or ""),
        "series_id": str(raw.get("SeriesId") or ""),
        "title": _text(raw.get("Subject"), 300) or "(no subject)",
        "start": local_wall(raw.get("Start"), tz_name),
        "end": local_wall(raw.get("End"), tz_name),
        "start_utc": str(raw.get("Start") or ""),
        "all_day": bool(raw.get("IsAllDayEvent")),
        "cancelled": bool(raw.get("IsCancelled")),
        "is_meeting": bool(raw.get("IsMeeting")),
        "is_organizer": bool(raw.get("IsOrganizer")),
        "recurring": bool(raw.get("IsRecurring")),
        "item_type": str(raw.get("CalendarItemType") or ""),
        "my_response": _RESPONSES.get(str(raw.get("ResponseType") or ""), ""),
        "show_as": _SHOW_AS.get(str(raw.get("FreeBusyType") or ""), ""),
        "organizer": organizer["name"] or organizer["email"],
        "organizer_email": organizer["email"],
        "attendees": attendees,
        "location": location,
        "meeting_url": join,
        "online": bool(join) or bool(raw.get("IsOnlineMeeting")),
        "categories": [str(c) for c in raw.get("Categories") or [] if str(c).strip()],
        "private": str(raw.get("Sensitivity") or "") in ("Private", "Confidential"),
        "preview": _text(raw.get("Preview"), 500),
        "body": _text(raw.get("BodyText"), 4000),
        "detailed": detailed,
    }


def normalize_events(raws: list[Any], tz_name: str) -> list[dict[str, Any]]:
    """Normalize, dedupe by key (a detail wins over a list copy), sort by start."""
    by_key: dict[str, dict[str, Any]] = {}
    for raw in raws or []:
        if not isinstance(raw, dict):
            continue
        event = normalize_event(raw, tz_name)
        if not event["start"]:
            continue
        old = by_key.get(event["key"])
        if old is None or (event["detailed"] and not old["detailed"]):
            by_key[event["key"]] = event
    return sorted(by_key.values(), key=lambda e: (e["start"], e["title"]))


def in_window(event: dict[str, Any], start_day: str, end_day: str) -> bool:
    day = str(event.get("start") or "")[:10]
    return bool(day) and start_day <= day <= end_day


def attendee_names(event: dict[str, Any]) -> list[str]:
    return [a["name"] or a["email"] for a in event.get("attendees") or []]


def describe_events(events: list[dict[str, Any]], *, title: str = "") -> str:
    """Compact agenda text for the model."""
    lines: list[str] = [title] if title else []
    if not events:
        lines.append("No events.")
        return "\n".join(lines)
    day = ""
    for ev in events:
        ev_day = ev["start"][:10]
        if ev_day != day:
            day = ev_day
            lines.append(f"\n{day}")
        when = "all day" if ev["all_day"] else f"{ev['start'][11:16]}–{ev['end'][11:16]}"
        flags = []
        if ev["cancelled"]:
            flags.append("CANCELLED")
        if ev["my_response"] and ev["my_response"] not in ("organizer", "accepted"):
            flags.append(f"you: {ev['my_response']}")
        if ev["show_as"] in ("free", "away"):
            flags.append(ev["show_as"])
        extra = f" [{', '.join(flags)}]" if flags else ""
        line = f"- {when} {ev['title']}{extra}"
        if ev["organizer"] and not ev["is_organizer"]:
            line += f" — by {ev['organizer']}"
        if ev["location"]:
            line += f" @ {ev['location']}"
        lines.append(line)
        people = attendee_names(ev)
        if people:
            lines.append(f"  with: {', '.join(people[:12])}" + (" …" if len(people) > 12 else ""))
        if ev["meeting_url"]:
            lines.append(f"  join: {ev['meeting_url']}")
        if ev["preview"]:
            lines.append(f"  note: {ev['preview'][:200]}")
    return "\n".join(lines).strip()
