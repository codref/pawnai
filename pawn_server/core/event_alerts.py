"""Before a call: write its prep, then ping the user (docs/PLANNER.md "Call alerts").

For every timed planner event the loop does two things, each once:

- ``prep``: ``planner.alerts.prep_minutes`` before the start, queue the
  ``meeting_prep`` job when the note has no ``## Prep`` yet.
- ``ping``: ``ping_minutes`` before (``focus_before`` for starred events), send
  the briefing to a desktop assistant as ``call_brief`` (``notify`` when it does
  not offer that), else to the phone.

``event_alerts`` holds one row per event, start and kind, so a restart or a
second process never pings twice, while a moved event is announced again.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pawn_server.core import assistant_delivery as delivery
from pawn_server.core import planner

logger = logging.getLogger(__name__)

MAX_TRIES = 3
# A ping this long after the start still helps ("it is starting"); later it does not.
GRACE = timedelta(minutes=2)
# A row still ``working`` after this was left by a crash.
STALE = timedelta(minutes=5)


def _db(dsn: str) -> Any:
    from pawn_core.database import _get_session  # noqa: PLC0415

    return _get_session(dsn)


def _model() -> Any:
    from pawn_server.core.portal_models import EventAlert  # noqa: PLC0415

    return EventAlert


def _naive(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


def _tz(cfg: Any) -> Any:
    try:
        return ZoneInfo(planner._timezone_name(cfg))
    except ZoneInfoNotFoundError:
        return timezone.utc


def _parse(value: str, tz: Any) -> Optional[datetime]:
    """An event time (local, with a clock part) as an aware datetime."""
    if "T" not in (value or ""):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)


def timed_start(ev: dict[str, Any], tz: Any) -> Optional[datetime]:
    """When the event starts; None for untimed, all-day, cancelled or declined ones."""
    if ev.get("cancelled") or ev.get("all_day") or ev.get("my_response") == "declined":
        return None
    start = _parse(str(ev.get("start") or ""), tz)
    if start is None:
        return None
    end = _parse(str(ev.get("end") or ""), tz)
    if end is not None and end - start >= timedelta(hours=23):
        return None
    return start


def _wanted(ev: dict[str, Any], only: str) -> bool:
    if only == "starred":
        return bool(ev.get("focus"))
    if only == "people":
        return bool(ev.get("attendees") or ev.get("focus"))
    return True


# ── one alert, once ──────────────────────────────────────────────────────────


def claim(cfg: Any, event_id: str, start: str, kind: str, now: datetime) -> Optional[str]:
    """Take the alert (id), or None when it is done or somebody is on it."""
    import sqlalchemy as sa  # noqa: PLC0415
    from sqlalchemy.exc import IntegrityError  # noqa: PLC0415

    Alert = _model()
    stamp = _naive(now)
    with _db(cfg.db_dsn) as db:
        row = db.query(Alert).filter_by(event_id=event_id, start=start, kind=kind).first()
        known = (row.id, row.state, row.updated_at) if row is not None else None
    if known is None:
        alert_id = str(uuid4())
        try:
            with _db(cfg.db_dsn) as db:
                db.add(Alert(
                    id=alert_id, event_id=event_id, start=start, kind=kind, state="working",
                    tries=0, created_at=stamp, updated_at=stamp,
                ))
        except IntegrityError:  # another process was faster
            return None
        return alert_id
    alert_id, state, updated = known
    if state != "pending" and not (state == "working" and updated < stamp - STALE):
        return None
    with _db(cfg.db_dsn) as db:
        result = db.execute(
            sa.update(Alert)
            .where(Alert.id == alert_id, Alert.state == state, Alert.updated_at == updated)
            .values(state="working", updated_at=stamp)
        )
        return alert_id if result.rowcount == 1 else None


def finish(cfg: Any, alert_id: str, now: datetime, *, channel: str = "", failed: bool = False) -> None:
    """Done through *channel*; else try again later (*failed* counts the try)."""
    with _db(cfg.db_dsn) as db:
        row = db.get(_model(), alert_id)
        if row is None:
            return
        if channel:
            row.state, row.channel = "done", channel
        else:
            row.tries = int(row.tries or 0) + (1 if failed else 0)
            row.state = "failed" if row.tries >= MAX_TRIES else "pending"
        row.updated_at = _naive(now)


def channel(cfg: Any, event_id: str, start: str, kind: str) -> str:
    """How an alert went out ("" = not yet)."""
    with _db(cfg.db_dsn) as db:
        row = db.query(_model()).filter_by(event_id=event_id, start=start, kind=kind).first()
        return str(row.channel or "") if row is not None else ""


# ── the briefing ─────────────────────────────────────────────────────────────


def _commitments(cfg: Any, attendees: list[str]) -> list[str]:
    from pawn_server.core.meeting_prep import _ledger_brief  # noqa: PLC0415

    out: list[str] = []
    section = ""
    for line in _ledger_brief(cfg, attendees).splitlines():
        if line.startswith("**"):
            section = line.strip("* ")
        elif line.startswith("- "):
            out.append(f"{section}: {line[2:]}" if section else line[2:])
    return out


def brief_args(cfg: Any, ev: dict[str, Any], start: datetime, now: datetime) -> dict[str, Any]:
    """Arguments of the ``call_brief`` device command."""
    end = _parse(str(ev.get("end") or ""), start.tzinfo)
    attendees = [str(a) for a in ev.get("attendees") or []]
    args: dict[str, Any] = {
        "event_id": str(ev.get("id") or ""),
        "title": str(ev.get("title") or "").strip() or "Call",
        "start": start.isoformat(),
        "end": end.isoformat() if end else "",
        "minutes": max(0, round((start - now).total_seconds() / 60)),
        "attendees": attendees,
        "topics": [str(t) for t in ev.get("topics") or []],
        "commitments": _commitments(cfg, attendees),
        "prep": str(ev.get("prep") or "").strip(),
        "join_url": str(ev.get("meeting_url") or "").strip(),
    }
    return {k: v for k, v in args.items() if v not in ("", [])}


def plain_text(args: dict[str, Any], start: datetime) -> str:
    """One line for the phone, or for an assistant without ``call_brief``."""
    text = f"{start:%H:%M} · {args['title']}"
    if args.get("attendees"):
        people = args["attendees"]
        more = f" +{len(people) - 3}" if len(people) > 3 else ""
        text += f" · {', '.join(people[:3])}{more}"
    if args.get("join_url"):
        text += f" · {args['join_url']}"
    return text[:500]


def send_ping(
    cfg: Any,
    ev: dict[str, Any],
    start: datetime,
    now: datetime,
    *,
    sleep: Callable[[float], None] = time.sleep,
    phone: Callable[..., None] = delivery.send_to_phone,
) -> str:
    """Deliver one ping; the channel used, or "" when nobody could be told yet."""
    args = brief_args(cfg, ev, start, now)
    text = plain_text(args, start)
    label = f"call alert {args['title']!r}"
    for tool, payload in (("call_brief", args), ("notify", {"title": "Call", "text": text})):
        target = delivery.pick_assistant(cfg, tool)
        if target is None:
            continue
        if delivery.send_to_assistant(cfg, target, tool, payload, label=label, sleep=sleep):
            return "assistant"
        break  # it did not answer: a second try on the same desk only loses time
    if phone is delivery.send_to_phone and not delivery.phone_channels(cfg):
        return ""
    phone(cfg, kind="call", text=text, link=str(ev.get("path") or ""))
    return "phone"


# ── the pass ─────────────────────────────────────────────────────────────────


def ping_lead(ev: dict[str, Any], opts: Any) -> timedelta:
    """How long before the start the user is told."""
    lead = int(ev.get("focus_before") or 0) if ev.get("focus") else 0
    return timedelta(minutes=lead or opts.ping_minutes)


def _phone_goes_first(cfg: Any, ev: dict[str, Any], start: datetime, now: datetime) -> bool:
    """A phone with its own alarm rings this one, unless it stays silent."""
    if now - (start - ping_lead(ev, cfg.planner.alerts)) >= delivery.HEAD_START:
        return False
    return delivery.rings_itself(
        cfg,
        lambda: delivery.pick_assistant(cfg, "call_brief")
        or delivery.pick_assistant(cfg, "notify"),
    )


def due_alerts(cfg: Any, now: datetime, *, store: Any = None) -> list[tuple[str, dict[str, Any], datetime]]:
    """``(kind, event, start)`` for everything inside its window at *now*."""
    opts = cfg.planner.alerts
    tz = _tz(cfg)
    local = now.astimezone(tz)
    events = planner.list_events(
        cfg, date_from=local.date().isoformat(),
        date_to=(local + timedelta(days=1)).date().isoformat(), store=store,
    )
    out: list[tuple[str, dict[str, Any], datetime]] = []
    for ev in events:
        start = timed_start(ev, tz)
        if start is None or not ev.get("id") or not _wanted(ev, opts.only):
            continue
        ping = ping_lead(ev, opts)
        prep = max(timedelta(minutes=opts.prep_minutes), ping)
        if opts.prep_minutes > 0 and start - prep <= now < start and not ev.get("has_prep"):
            out.append(("prep", ev, start))
        if start - ping <= now <= start + GRACE:
            out.append(("ping", ev, start))
    return out


def alerts_pass(
    cfg: Any,
    queue_prep: Callable[[dict[str, Any]], None],
    *,
    store: Any = None,
    now: Optional[datetime] = None,
    **kwargs: Any,
) -> dict[str, int]:
    """Handle what is due. One bad event never stops the others."""
    moment = now or datetime.now(timezone.utc)
    stats = {"prep": 0, "assistant": 0, "phone": 0, "waiting": 0, "failed": 0}
    for kind, ev, start in due_alerts(cfg, moment, store=store):
        if kind == "ping" and _phone_goes_first(cfg, ev, start, moment):
            continue
        alert_id = claim(cfg, str(ev["id"]), str(ev["start"]), kind, moment)
        if alert_id is None:
            continue
        try:
            if kind == "prep":
                queue_prep(ev)
                channel = "prep"
            else:
                channel = send_ping(cfg, ev, start, moment, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("call alert %s for %r failed: %s", kind, ev.get("title"), exc)
            finish(cfg, alert_id, moment, failed=True)
            stats["failed"] += 1
            continue
        finish(cfg, alert_id, moment, channel=channel)
        stats[channel or "waiting"] += 1
    return stats


def purge(cfg: Any, now: datetime, days: int = 30) -> None:
    Alert = _model()
    with _db(cfg.db_dsn) as db:
        db.query(Alert).filter(Alert.created_at < _naive(now) - timedelta(days=days)).delete()


async def run_event_alerts_loop(cfg: Any, registry: Any) -> None:
    """Prep and ping before calls, forever (``planner.alerts``)."""
    opts = getattr(getattr(cfg, "planner", None), "alerts", None)
    if opts is None or not opts.enabled or opts.interval_seconds <= 0:
        return
    from pawn_agent.core import worker_status  # noqa: PLC0415
    from pawn_server.core.jobs import create_meeting_prep_job  # noqa: PLC0415

    loop = asyncio.get_running_loop()

    def queue_prep(ev: dict[str, Any]) -> None:  # called from the worker thread
        asyncio.run_coroutine_threadsafe(
            create_meeting_prep_job(
                cfg, registry=registry, event_id=str(ev["id"]), path=str(ev.get("path") or "")
            ),
            loop,
        ).result(timeout=30)

    worker_status.started("event_alerts", interval_seconds=opts.interval_seconds)
    try:
        await asyncio.to_thread(purge, cfg, datetime.now(timezone.utc))
        while True:
            try:
                stats = await asyncio.to_thread(alerts_pass, cfg, queue_prep)
                if any(stats.values()):
                    logger.info("call alerts: %s", stats)
                worker_status.tick("event_alerts", last_pass=stats)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("call alerts pass failed: %s", exc)
                worker_status.tick("event_alerts", error=str(exc) or type(exc).__name__)
            await asyncio.sleep(opts.interval_seconds)
    finally:
        worker_status.stopped("event_alerts")
