"""Reminders and call briefings a phone rings by itself (docs/PHONE_BRIDGE.md#alerts).

A push may never reach a phone whose system kills background apps, so a device
with the ``local_alerts`` capability copies what is coming (:func:`upcoming`),
sets its own alarms, and says so when one goes off (:func:`claim`). The server
waits ``assistant_delivery.HEAD_START`` for that before it uses its own
channels, unless a desktop assistant is there to take the alert.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pawn_server.core import assistant_delivery as delivery
from pawn_server.core import drops, event_alerts, planner

logger = logging.getLogger(__name__)

MAX_HOURS = 72
#: A reminder due later than this was moved after the device last looked.
_EARLY = timedelta(minutes=1)


class AlertError(Exception):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _utc(moment: Optional[datetime]) -> datetime:
    return (moment or datetime.now(timezone.utc)).astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reminders(cfg: Any, store: Any, *, now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """Every open reminder, soonest first (and those fired in the last day)."""
    day = _utc(now).date().isoformat()
    found = drops.list_timeline(cfg, store, day=day, reminders=True)["reminders"]
    return [
        {
            "id": d["id"],
            "text": d["text"] or d["title"],
            "at": d["remind_at"],
            "state": d["remind_state"],
            "guess": d["remind_guess"],
        }
        for d in found
    ]


def calls(
    cfg: Any, *, hours: float = 24.0, now: Optional[datetime] = None, store: Any = None
) -> list[dict[str, Any]]:
    """Coming calls with the briefing to show and when to ring."""
    opts = getattr(getattr(cfg, "planner", None), "alerts", None)
    if opts is None or not opts.enabled:
        return []
    moment = _utc(now)
    tz = event_alerts._tz(cfg)
    local = moment.astimezone(tz)
    last = moment + timedelta(hours=hours)
    out = []
    for ev in planner.list_events(
        cfg,
        date_from=local.date().isoformat(),
        date_to=last.astimezone(tz).date().isoformat(),
        store=store,
    ):
        start = event_alerts.timed_start(ev, tz)
        if start is None or not ev.get("id") or not event_alerts._wanted(ev, opts.only):
            continue
        if not moment - event_alerts.GRACE <= start <= last:
            continue
        ring_at = start - event_alerts.ping_lead(ev, opts)
        out.append(
            {
                "id": str(ev["id"]),
                # What the claim is recorded under; a moved event is a new alert.
                "start_key": str(ev["start"]),
                "at": _iso(ring_at),
                "brief": event_alerts.brief_args(cfg, ev, start, max(moment, ring_at)),
            }
        )
    return sorted(out, key=lambda c: c["at"])


def upcoming(
    cfg: Any, store: Any, *, hours: float = 24.0, now: Optional[datetime] = None
) -> dict[str, Any]:
    """``{now, reminders, calls}``. One source failing does not hide the other."""
    out: dict[str, Any] = {"now": _iso(_utc(now)), "reminders": [], "calls": [], "errors": []}
    for name, read in (
        ("reminders", lambda: reminders(cfg, store, now=now)),
        ("calls", lambda: calls(cfg, hours=min(hours, MAX_HOURS), now=now, store=store)),
    ):
        try:
            out[name] = read()
        except Exception as exc:  # noqa: BLE001
            logger.warning("alerts: no %s: %s", name, exc)
            out["errors"].append(name)
    return out


def _taken_by_other(target: Any, device_id: str) -> bool:
    return target is not None and target.id != device_id


def claim_reminder(
    cfg: Any, store: Any, device_id: str, drop_id: str, *, now: Optional[datetime] = None
) -> bool:
    """May ``device_id`` ring this reminder? True also marks it fired."""
    import sqlalchemy as sa  # noqa: PLC0415

    Drop = drops._model()
    stamp = _utc(now).replace(tzinfo=None)
    with drops._db(cfg.db_dsn) as db:
        row = drops._get(db, drop_id)
        db.expunge(row)
    if row.remind_state == "done" or row.remind_at is None:
        return False
    if row.remind_state == "pending" and row.remind_at > stamp + _EARLY:
        return False  # snoozed or moved elsewhere
    if _taken_by_other(delivery.pick_assistant(cfg, "notify", prefer=row.remind_device), device_id):
        return False
    with drops._db(cfg.db_dsn) as db:
        won = db.execute(
            sa.update(Drop)
            .where(Drop.id == drop_id, Drop.remind_state == "pending")
            .values(remind_state="fired", fired_at=stamp, updated_at=stamp)
        ).rowcount
    if won:
        drops._write_frontmatter(store, row, remind_state="fired")
    # Otherwise the server went first through a phone channel that may never
    # arrive: ringing twice is better than not at all.
    return True


def claim_call(
    cfg: Any, device_id: str, event_id: str, start_key: str, *, now: Optional[datetime] = None
) -> bool:
    moment = _utc(now)
    for tool in ("call_brief", "notify"):
        if _taken_by_other(delivery.pick_assistant(cfg, tool), device_id):
            return False
    alert_id = event_alerts.claim(cfg, event_id, start_key, "ping", moment)
    if alert_id is not None:
        event_alerts.finish(cfg, alert_id, moment, channel="device")
        return True
    return event_alerts.channel(cfg, event_id, start_key, "ping") != "assistant"


def claim(
    cfg: Any,
    store: Any,
    device_id: str,
    *,
    kind: str,
    alert_id: str,
    start_key: str = "",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """A device's alarm went off: ``{ring}`` says whether to make noise."""
    if kind == "reminder":
        return {"ring": claim_reminder(cfg, store, device_id, alert_id, now=now)}
    if kind == "call":
        if not start_key:
            raise AlertError("a call needs its start_key")
        return {"ring": claim_call(cfg, device_id, alert_id, start_key, now=now)}
    raise AlertError("kind must be reminder or call")
