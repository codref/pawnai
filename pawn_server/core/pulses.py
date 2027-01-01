"""Pulses: run a recipe on a schedule and alert when its output changes.

A pulse firing costs no tokens unless its condition is ``llm`` or the recipe
breaks: the device runs the approved script (``browse_run``), this module
compares the JSON with the last run in code and checks the condition.

- ``new``: list entries whose id was never seen (one object: any change).
- ``changed``: new entries plus entries whose fields changed.
- ``code``: a small expression over each new or changed entry, e.g.
  ``num(price) < 200`` or ``num(price) < num(prev.price)``.
- ``llm``: the background model picks the new or changed entries that match
  the pulse's criteria.

The first successful run only records a baseline. Matches become one Item
(kind ``pulse``); ``interrupt`` pulses also notify (Matrix / ntfy).

When the recipe breaks, the background model rewrites the script from the
recipe's own steps and a fresh outline of the start page. A read-only recipe
whose new script returns valid data is used straight away (same origins, so
nothing new is allowed); otherwise the new hash waits for approval. After
``browse.pulses.max_repairs`` failed repairs the pulse pauses with an Item.
See docs/BROWSE.md.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import operator
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import select

from pawn_agent.utils.db import BrowsePulse, BrowsePulseEvent, _get_session

logger = logging.getLogger(__name__)

CONDITION_KINDS = ("new", "changed", "code", "llm")
LIVE = ("active", "paused")
_EVERY_RE = re.compile(r"^\s*(\d+)\s*(s|sec|m|min|h|hr|hour|d|day)s?\s*$", re.I)
_UNIT_S = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600, "hour": 3600}
_UNIT_S.update({"d": 86400, "day": 86400})


class PulseError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── Rows ──────────────────────────────────────────────────────────────────


def pulse_view(row: BrowsePulse) -> dict[str, Any]:
    state = dict(row.state or {})
    return {
        "id": row.id,
        "name": row.name,
        "recipe": row.recipe,
        "sha256": row.sha256,
        "pending_sha256": row.pending_sha256,
        "device": row.device,
        "schedule": (
            f"every {_human_seconds(row.interval_seconds or 0)}"
            if row.schedule_kind == "interval"
            else f"cron {row.cron_expression} ({row.timezone})"
        ),
        "condition_kind": row.condition_kind,
        "condition": row.condition,
        "interrupt": bool(row.interrupt),
        "status": row.status,
        "paused_reason": row.paused_reason,
        "failures": row.failures,
        "repairs": row.repairs,
        "entries": state.get("count"),
        "last_error": state.get("last_error"),
        "next_run_at": row.next_run_at.isoformat() if row.next_run_at else None,
        "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
        "last_alert_at": row.last_alert_at.isoformat() if row.last_alert_at else None,
        "origin_conversation": row.origin_conversation,
        "display": dict(row.display) if row.display else None,
        "run_requested": bool(state.get("run_requested")),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _human_seconds(seconds: int) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def parse_every(text: str) -> int:
    match = _EVERY_RE.match(text or "")
    if not match:
        raise PulseError("every must look like 30m, 2h or 1d")
    return int(match.group(1)) * _UNIT_S[match.group(2).lower()]


def next_run(row: BrowsePulse, after: Optional[datetime] = None) -> datetime:
    from pawn_agent.core.scheduler import calculate_next_run_at  # noqa: PLC0415

    when = calculate_next_run_at(
        schedule_kind=row.schedule_kind,
        timezone_name=row.timezone or "UTC",
        after=(after or _now()).replace(tzinfo=timezone.utc),
        interval_seconds=row.interval_seconds,
        cron_expression=row.cron_expression,
    )
    assert when is not None
    return when.astimezone(timezone.utc).replace(tzinfo=None)


def check_condition(condition_kind: str, condition: Optional[str]) -> None:
    if condition_kind not in CONDITION_KINDS:
        raise PulseError(f"condition must be one of {', '.join(CONDITION_KINDS)}")
    if condition_kind == "code":
        compile_condition(condition or "")
    if condition_kind == "llm" and not (condition or "").strip():
        raise PulseError("an llm condition needs criteria text")


def check_schedule(every: Optional[str], cron: Optional[str], min_interval_s: int) -> Optional[int]:
    """Validate one of *every* / *cron*; returns the interval in seconds (or None)."""
    if bool(every) == bool(cron):
        raise PulseError("give exactly one of every (30m, 1h, 1d) or cron")
    interval = parse_every(every) if every else None
    if interval is not None and interval < min_interval_s:
        raise PulseError(f"pulses run at most every {_human_seconds(min_interval_s)}")
    if cron:
        from croniter import croniter  # type: ignore[import-untyped]  # noqa: PLC0415

        if not croniter.is_valid(cron):
            raise PulseError(f"invalid cron expression {cron!r}")
    return interval


def create_pulse(
    dsn: str,
    *,
    name: str,
    recipe: str,
    sha256: str,
    device: str,
    every: Optional[str] = None,
    cron: Optional[str] = None,
    timezone_name: str = "UTC",
    condition_kind: str = "new",
    condition: Optional[str] = None,
    interrupt: bool = False,
    min_interval_s: int = 300,
    origin_conversation: Optional[str] = None,
) -> dict[str, Any]:
    """Record a proposed pulse. Nothing runs until :func:`approve_pulse`.

    *origin_conversation* is the chat that proposed it: its events go there.
    A chat that proposes the same recipe again while its earlier proposal is
    still waiting (typically after editing the recipe) updates that proposal
    in place instead of adding a second one; the view then has ``replaced``.
    """
    check_condition(condition_kind, condition)
    interval = check_schedule(every, cron, min_interval_s)
    now = _now()
    origin = (origin_conversation or "").strip() or None
    fields = dict(
        name=(name or recipe).strip()[:120],
        sha256=sha256,
        pending_sha256=None,
        device=device,
        schedule_kind="interval" if interval else "cron",
        interval_seconds=interval,
        cron_expression=cron,
        timezone=timezone_name or "UTC",
        condition_kind=condition_kind,
        condition=(condition or "").strip() or None,
        interrupt=bool(interrupt),
    )
    if origin:
        with _get_session(dsn) as db:
            open_row = db.scalars(
                select(BrowsePulse)
                .where(
                    BrowsePulse.origin_conversation == origin,
                    BrowsePulse.recipe == recipe,
                    BrowsePulse.status == "proposed",
                )
                .order_by(BrowsePulse.created_at.desc())
                .limit(1)
            ).first()
            if open_row is not None:
                for key, value in fields.items():
                    setattr(open_row, key, value)
                open_row.updated_at = now
                db.flush()
                return {**pulse_view(open_row), "replaced": True}
    row = BrowsePulse(
        id=uuid.uuid4().hex[:10],
        recipe=recipe,
        **fields,
        status="proposed",
        origin_conversation=origin,
        state={},
        failures=0,
        repairs=0,
        created_at=now,
        updated_at=now,
    )
    with _get_session(dsn) as db:
        db.add(row)
        db.flush()
        return pulse_view(row)


def _get(db: Any, pulse_id: str) -> BrowsePulse:
    row = db.get(BrowsePulse, pulse_id)
    if row is None:
        rows = db.scalars(select(BrowsePulse).where(BrowsePulse.id.like(f"{pulse_id}%"))).all()
        if len(rows) == 1:
            row = rows[0]
    assert row is None or isinstance(row, BrowsePulse)
    if row is None:
        raise PulseError(f"no pulse {pulse_id!r}")
    return row


def get_pulse(dsn: str, pulse_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        return pulse_view(_get(db, pulse_id))


def list_pulses(dsn: str, *, include_rejected: bool = False) -> list[dict[str, Any]]:
    with _get_session(dsn) as db:
        query = select(BrowsePulse).order_by(BrowsePulse.created_at)
        if not include_rejected:
            query = query.where(BrowsePulse.status != "rejected")
        return [pulse_view(r) for r in db.scalars(query).all()]


def approve_pulse(dsn: str, pulse_id: str, *, actor: str = "user") -> dict[str, Any]:
    """Start the pulse, approving its recipe hash (or the pending one).

    Only people approve: the agent's tools never call this.
    """
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if row.status == "rejected":
            raise PulseError(f"pulse {row.id} was rejected")
        changed = bool(row.pending_sha256)
        if row.pending_sha256:
            row.sha256 = row.pending_sha256
            row.pending_sha256 = None
        row.status = "active"
        row.paused_reason = None
        row.failures = 0
        row.approved_at = _now()
        row.next_run_at = _now()
        row.updated_at = _now()
        view = pulse_view(row)
    record_event(
        dsn,
        view,
        "approved",
        f"approved the {'changed recipe' if changed else 'pulse'}; it runs now, then "
        + view["schedule"],
        actor=actor,
    )
    return view


_STATUS_EVENTS = {"active": "resumed", "paused": "paused", "rejected": "rejected"}


def set_status(
    dsn: str,
    pulse_id: str,
    status: str,
    reason: Optional[str] = None,
    *,
    actor: str = "user",
) -> dict:
    """Pause, resume or reject. ``actor="system"`` records no event (callers do)."""
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if status == "active" and row.approved_at is None:
            raise PulseError(f"pulse {row.id} was never approved")
        if status == "active" and row.pending_sha256:
            raise PulseError(f"pulse {row.id} has a changed recipe waiting for approval")
        row.status = status
        row.paused_reason = reason if status == "paused" else None
        if status == "active":
            row.failures = 0
            row.next_run_at = _now()
        row.updated_at = _now()
        view = pulse_view(row)
    if actor != "system" and status in _STATUS_EVENTS:
        record_event(
            dsn,
            view,
            _STATUS_EVENTS[status],
            {"active": "resumed it", "paused": "paused it", "rejected": "rejected it"}[status]
            + (f": {reason}" if reason and status == "paused" else ""),
            actor=actor,
        )
    return view


def delete_pulse(dsn: str, pulse_id: str, *, actor: str = "user") -> None:
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        view = pulse_view(row)
        db.delete(row)
    from pawn_server.core import pulse_feed  # noqa: PLC0415

    pulse_feed.forget(dsn, view["id"])
    from pawn_server.core import pulse_subs  # noqa: PLC0415

    pulse_subs.forget(dsn, view["id"])
    record_event(dsn, view, "deleted", "deleted it (the recipe note stays)", actor=actor)


def list_for_conversation(dsn: str, conversation: str) -> list[dict[str, Any]]:
    """Live and proposed pulses that *conversation* started (rejected ones left out)."""
    if not conversation:
        return []
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(BrowsePulse)
            .where(
                BrowsePulse.origin_conversation == conversation,
                BrowsePulse.status != "rejected",
            )
            .order_by(BrowsePulse.created_at)
        ).all()
        return [pulse_view(r) for r in rows]


# ── Changes from chat or the Pulses tab ───────────────────────────────────

#: Columns an edit may change, and Undo restores. Never the recipe hashes:
#: those only change through approval.
EDITABLE = (
    "name",
    "device",
    "schedule_kind",
    "interval_seconds",
    "cron_expression",
    "condition_kind",
    "condition",
    "interrupt",
    "display",
)


def _snapshot(row: BrowsePulse) -> dict[str, Any]:
    return {key: getattr(row, key) for key in EDITABLE}


def _apply(row: BrowsePulse, values: dict[str, Any]) -> None:
    schedule_before = (row.schedule_kind, row.interval_seconds, row.cron_expression)
    condition_before = (row.condition_kind, row.condition)
    for key, value in values.items():
        setattr(row, key, value)
    if (row.condition_kind, row.condition) != condition_before:
        # A new condition starts fresh: entries alerted under the old one may alert again.
        row.state = {**(row.state or {}), "alerted": []}
    if (
        row.schedule_kind,
        row.interval_seconds,
        row.cron_expression,
    ) != schedule_before and row.status == "active":
        row.next_run_at = next_run(row)
    row.updated_at = _now()


def describe_change(before: dict[str, Any], after: dict[str, Any]) -> str:
    def schedule(v: dict[str, Any]) -> str:
        if v["schedule_kind"] == "interval":
            return f"every {_human_seconds(int(v['interval_seconds'] or 0))}"
        return f"cron {v['cron_expression']}"

    def cond(v: dict[str, Any]) -> str:
        return v["condition_kind"] + (f" ({v['condition']})" if v.get("condition") else "")

    parts = []
    if schedule(before) != schedule(after):
        parts.append(f"schedule {schedule(before)} → {schedule(after)}")
    if cond(before) != cond(after):
        parts.append(f"alert on {cond(before)} → {cond(after)}")
    if bool(before["interrupt"]) != bool(after["interrupt"]):
        parts.append("now interrupts you" if after["interrupt"] else "no longer interrupts you")
    if before["name"] != after["name"]:
        parts.append(f"renamed to {after['name']}")
    if before["device"] != after["device"]:
        parts.append(f"runs on {after['device'] or 'the default browser'}")
    if (before.get("display") or {}) != (after.get("display") or {}):
        parts.append(_describe_display(before.get("display"), after.get("display")))
    return "; ".join(parts)


def _describe_display(before: Optional[dict], after: Optional[dict]) -> str:
    before, after = before or {}, after or {}
    bits = []
    if before.get("title") != after.get("title") or before.get("link") != after.get("link"):
        bits.append(
            f"title {after.get('title')}"
            + (f" linking {after['link']}" if after.get("link") else "")
        )

    def cols(d: dict) -> list:
        return [c.get("field") for c in d.get("columns") or [] if not c.get("hidden")]

    if cols(before) != cols(after):
        bits.append("columns " + ", ".join(cols(after)))
    if before.get("sort") != after.get("sort") and after.get("sort"):
        sort = after["sort"]
        bits.append(f"sorted by {sort.get('field')}" + (" desc" if sort.get("desc") else ""))
    if before.get("view") != after.get("view"):
        bits.append(f"shown as {after.get('view')}")
    if before.get("charts") != after.get("charts"):
        bits.append(
            "charts "
            + (", ".join(f"{c['kind']} {c['y']}" for c in after.get("charts") or []) or "off")
        )
    return "display: " + ("; ".join(bits) or "changed")


def update_pulse(
    dsn: str,
    pulse_id: str,
    *,
    every: Optional[str] = None,
    cron: Optional[str] = None,
    condition_kind: Optional[str] = None,
    condition: Optional[str] = None,
    interrupt: Optional[bool] = None,
    name: Optional[str] = None,
    device: Optional[str] = None,
    display: Optional[Any] = None,
    min_interval_s: int = 300,
    actor: str = "agent",
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Change how a pulse runs or alerts. Returns ``(view, edited event or None)``.

    None of these widen what the browser may do (that is the recipe hash, which
    only changes through approval), so the agent applies them itself; each
    change is an ``edited`` event the user can undo.
    """
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if row.status == "rejected":
            raise PulseError(f"pulse {row.id} was rejected")
        values: dict[str, Any] = {}
        if every or cron:
            interval = check_schedule(every, cron, min_interval_s)
            values.update(
                schedule_kind="interval" if interval else "cron",
                interval_seconds=interval,
                cron_expression=cron or None,
            )
        if condition_kind is not None or condition is not None:
            kind = condition_kind or row.condition_kind
            text = condition if condition is not None else row.condition
            if kind in ("new", "changed"):
                text = None
            check_condition(kind, text)
            values.update(condition_kind=kind, condition=(text or "").strip() or None)
        if interrupt is not None:
            values["interrupt"] = bool(interrupt)
        if name is not None and name.strip():
            values["name"] = name.strip()[:120]
        if device is not None:
            values["device"] = device.strip()
        if display is not None:
            from pawn_server.core import pulse_feed  # noqa: PLC0415

            try:
                values["display"] = pulse_feed.clean_display(display)
            except pulse_feed.DisplayError as exc:
                raise PulseError(str(exc)) from exc
        before = _snapshot(row)
        _apply(row, values)
        after = _snapshot(row)
        view = pulse_view(row)
    if before == after:
        return view, None
    event = record_event(
        dsn,
        view,
        "edited",
        describe_change(before, after),
        actor=actor,
        data={"before": before, "after": after},
    )
    return view, event


def undo_event(dsn: str, event_id: str, *, actor: str = "user") -> dict[str, Any]:
    """Put back what an ``edited`` event changed. Returns the pulse view."""
    with _get_session(dsn) as db:
        event = db.get(BrowsePulseEvent, event_id)
        if event is None:
            raise PulseError(f"no pulse event {event_id!r}")
        data = dict(event.data or {})
        if event.kind != "edited" or "before" not in data:
            raise PulseError("only changes can be undone")
        if data.get("undone"):
            raise PulseError("that change was already undone")
        row = _get(db, event.pulse_id)
        current = _snapshot(row)
        _apply(row, {k: v for k, v in data["before"].items() if k in EDITABLE})
        event.data = {**data, "undone": True}
        view = pulse_view(row)
        restored = _snapshot(row)
    record_event(
        dsn,
        view,
        "undone",
        "undid: " + (describe_change(current, restored) or "nothing to change"),
        actor=actor,
        data={"event_id": event_id},
    )
    return view


def request_run(dsn: str, pulse_id: str, *, actor: str = "user") -> dict[str, Any]:
    """Run an active pulse at the next tick of the pulse loop (no waiting here)."""
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if row.status != "active":
            raise PulseError(f"pulse {row.id} is {row.status}; only active pulses run")
        row.state = {
            **(row.state or {}),
            "run_requested": {"actor": actor, "at": _now().isoformat()},
        }
        row.next_run_at = _now()
        row.updated_at = _now()
        return pulse_view(row)


def link_conversation(dsn: str, pulse_id: str, conversation: str) -> dict[str, Any]:
    """Give a pulse without a chat (CLI, Matrix) this one, unless it has one."""
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if not row.origin_conversation:
            row.origin_conversation = conversation
            row.updated_at = _now()
        return pulse_view(row)


# ── Events ────────────────────────────────────────────────────────────────

EVENT_KEEP = 200
#: Kinds that post a card in the origin chat when the system does them. The
#: agent's own changes ride on its answer; the user's show on the card they
#: clicked (and reach the agent next turn).
POSTED = {
    "alert",
    "repaired",
    "repair_pending",
    "recipe_changed",
    "paused",
    "offline",
    "needs_human",
    "run",
}


def event_view(row: BrowsePulseEvent) -> dict[str, Any]:
    return {
        "id": row.id,
        "pulse_id": row.pulse_id,
        "kind": row.kind,
        "actor": row.actor,
        "text": row.text,
        "item_id": row.item_id,
        "data": row.data or {},
        "conversation": row.conversation,
        "delivered": row.delivered_at is not None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def record_event(
    dsn: str,
    pulse: dict[str, Any],
    kind: str,
    text: str,
    *,
    actor: str = "system",
    item_id: Optional[str] = None,
    data: Optional[dict[str, Any]] = None,
    post: Optional[bool] = None,
    tell_agent: bool = True,
) -> Optional[dict[str, Any]]:
    """Log what happened to *pulse*; post a chat card for system events. Never raises.

    The agent's own events count as delivered (it did them); so do events with
    ``tell_agent=False`` (routine runs). ``post`` defaults to system events of a
    :data:`POSTED` kind.
    """
    now = _now()
    try:
        with _get_session(dsn) as db:
            row = BrowsePulseEvent(
                id=uuid.uuid4().hex[:12],
                pulse_id=pulse["id"],
                kind=kind,
                actor=actor,
                text=(text or "")[:2000],
                item_id=item_id,
                data=data or None,
                conversation=pulse.get("origin_conversation"),
                delivered_at=now if (actor == "agent" or not tell_agent) else None,
                created_at=now,
            )
            db.add(row)
            db.flush()
            view = event_view(row)
            if kind == "run":
                _prune(db, pulse["id"])
    except Exception as exc:  # noqa: BLE001 — events are a log; never break the pulse
        logger.warning("pulse %s event %s not recorded: %s", pulse.get("id"), kind, exc)
        return None
    if post if post is not None else (actor == "system" and kind in POSTED):
        post_card(dsn, pulse, view)
    return view


def _prune(db: Any, pulse_id: str) -> None:
    ids = db.scalars(
        select(BrowsePulseEvent.id)
        .where(BrowsePulseEvent.pulse_id == pulse_id)
        .order_by(BrowsePulseEvent.created_at.desc())
        .offset(EVENT_KEEP)
    ).all()
    for old in ids:
        db.delete(db.get(BrowsePulseEvent, old))


def list_events(
    dsn: str,
    *,
    pulse_id: Optional[str] = None,
    conversation: Optional[str] = None,
    since: Optional[datetime] = None,
    actor: Optional[str] = None,
    undelivered: bool = False,
    limit: int = 50,
) -> list[dict[str, Any]]:
    with _get_session(dsn) as db:
        query = select(BrowsePulseEvent)
        if pulse_id:
            query = query.where(BrowsePulseEvent.pulse_id == pulse_id)
        if conversation:
            query = query.where(BrowsePulseEvent.conversation == conversation)
        if since is not None:
            query = query.where(BrowsePulseEvent.created_at >= since)
        if actor:
            query = query.where(BrowsePulseEvent.actor == actor)
        if undelivered:
            query = query.where(BrowsePulseEvent.delivered_at.is_(None))
        rows = db.scalars(query.order_by(BrowsePulseEvent.created_at.desc()).limit(limit)).all()
        return [event_view(r) for r in rows]


def get_event(dsn: str, event_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        row = db.get(BrowsePulseEvent, event_id)
        if row is None:
            raise PulseError(f"no pulse event {event_id!r}")
        return event_view(row)


def _card_line(pulse: dict[str, Any], event: dict[str, Any]) -> str:
    label = {
        "alert": "alert",
        "repaired": "repaired",
        "repair_pending": "repair waits for you",
        "recipe_changed": "recipe changed",
        "paused": "paused",
        "offline": "browser offline",
        "run": "ran",
    }.get(event["kind"], event["kind"])
    return f"**Pulse {pulse['name']}** · {label}: {event['text']}"


def post_card(dsn: str, pulse: dict[str, Any], event: dict[str, Any]) -> Optional[str]:
    """Append a pulse card to the portal chat that started *pulse*, if there is one."""
    conversation = pulse.get("origin_conversation")
    if not conversation:
        return None
    try:
        from sqlalchemy import func  # noqa: PLC0415

        from pawn_server.core.portal_models import PortalChat, PortalMessage  # noqa: PLC0415

        with _get_session(dsn) as db:
            chat = db.scalar(select(PortalChat).where(PortalChat.conversation_key == conversation))
            if chat is None:
                return None
            last = db.scalar(
                select(func.max(PortalMessage.seq)).where(PortalMessage.chat_id == chat.id)
            )
            now = _now()
            msg = PortalMessage(
                id=uuid.uuid4().hex,
                chat_id=chat.id,
                seq=(last + 1) if last is not None else 0,
                role="assistant",
                content=_card_line(pulse, event),
                context={
                    "pulse": {
                        "id": pulse["id"],
                        "name": pulse["name"],
                        "event_id": event["id"],
                        "kind": event["kind"],
                        "item_id": event.get("item_id"),
                    }
                },
                created_at=now,
            )
            db.add(msg)
            chat.last_message_at = now
            chat.updated_at = now
            db.flush()
            return msg.id
    except Exception as exc:  # noqa: BLE001 — no portal tables, or a DB hiccup
        logger.info("pulse card for %s not posted: %s", pulse.get("id"), exc)
        return None


_ACTOR_WORDS = {"user": "the user", "agent": "you", "system": "Pawn"}


def conversation_brief(dsn: str, conversation: str, *, limit: int = 12) -> str:
    """The "Pulses from this chat" block for the next agent turn, or "".

    Lists the conversation's pulses, then what happened since the agent last
    heard (alerts, repairs, the user's approvals and undos), and marks those
    events delivered so each is told once.
    """
    pulses = list_for_conversation(dsn, conversation)
    if not pulses:
        return ""
    lines = [
        "Pulses started in this conversation. Manage them with pulse_show / pulse_update "
        "(pause, resume, run now, schedule, condition, interrupt); approving a recipe is "
        "only the user's; ask before deleting.",
    ]
    for p in pulses[:limit]:
        bits = [f"- `{p['id']}` {p['name']}: {p['status']}", p["schedule"]]
        bits.append(
            "alert on " + p["condition_kind"] + (f" ({p['condition']})" if p["condition"] else "")
        )
        if p["interrupt"]:
            bits.append("interrupts")
        if p["last_run_at"]:
            bits.append(f"last run {p['last_run_at'][:16]}")
        if p["last_alert_at"]:
            bits.append(f"last alert {p['last_alert_at'][:16]}")
        if p["pending_sha256"]:
            bits.append("a changed recipe waits for the user's approval")
        if p["paused_reason"]:
            bits.append(f"paused: {p['paused_reason']}")
        lines.append(" · ".join(bits))
    names = {p["id"]: p["name"] for p in pulses}
    fresh = list(reversed(list_events(dsn, conversation=conversation, undelivered=True)))
    if fresh:
        lines.append("")
        lines.append("Since your last turn:")
        displays = {p["id"]: p.get("display") for p in pulses}
        for ev in fresh:
            who = _ACTOR_WORDS.get(ev["actor"], ev["actor"])
            name = names.get(ev["pulse_id"], ev["pulse_id"])
            item = f" (inbox item {ev['item_id'][:8]})" if ev.get("item_id") else ""
            lines.append(f"- {name}, {ev['kind']} by {who}: {ev['text'][:400]}{item}")
            lines.extend(_entry_lines(ev, displays.get(ev["pulse_id"])))
        _mark_delivered(dsn, [ev["id"] for ev in fresh])
    return "\n".join(lines)


def _entry_lines(event: dict[str, Any], display: Optional[dict[str, Any]]) -> list[str]:
    """The entries an alert matched, one ``title — url (score …)`` line each."""
    entries = (event.get("data") or {}).get("entries") or []
    if event.get("kind") != "alert" or not entries:
        return []
    from pawn_server.core.pulse_feed import entry_line  # noqa: PLC0415

    out = [f"    - {entry_line(e, display)}" for e in entries[:10] if isinstance(e, dict)]
    more = int((event.get("data") or {}).get("matches") or len(entries)) - len(out)
    if more > 0:
        out.append(f"    - … {more} more (pulse_feed --pulse {event['pulse_id']} --status alerted)")
    return out


def _mark_delivered(dsn: str, ids: list[str]) -> None:
    if not ids:
        return
    with _get_session(dsn) as db:
        for row in db.scalars(select(BrowsePulseEvent).where(BrowsePulseEvent.id.in_(ids))):
            row.delivered_at = _now()


def pulse_detail(cfg: Any, pulse_id: str, *, sample: int = 50) -> dict[str, Any]:
    """Everything the tab and ``pulse_show`` need about one pulse."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, pulse_id)
        view = pulse_view(row)
        state = dict(row.state or {})
    entries = list((state.get("last") or {}).values())[:sample]
    recipe: dict[str, Any] = {"slug": view["recipe"]}
    try:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
        from pawn_server.core.browser.recipes import load_recipe, recipe_path  # noqa: PLC0415

        loaded = load_recipe(cfg, vault_store_from_config(cfg), view["recipe"])
        schema = (
            loaded.schema.get("items") if loaded.schema.get("type") == "array" else loaded.schema
        )
        recipe.update(
            name=loaded.name,
            path=recipe_path(cfg, loaded.slug),
            start_url=loaded.start_url,
            origins=loaded.origins,
            read_only=loaded.read_only,
            id_field=loaded.id_field,
            steps=loaded.steps,
            sha256=loaded.sha256,
            approved=loaded.sha256 == view["sha256"],
            fields=sorted(((schema or {}).get("properties") or {}).keys()),
        )
    except Exception as exc:  # noqa: BLE001 — the note may be gone
        recipe["error"] = str(exc)
    return {
        **view,
        "recipe_info": recipe,
        "sample": [{k: v for k, v in e.items() if k != "_page"} for e in entries],
        "events": list_events(cfg.db_dsn, pulse_id=view["id"], limit=60),
    }


def is_approved(dsn: str, recipe: str, sha256: str) -> bool:
    """True when some approved pulse runs this exact recipe hash."""
    with _get_session(dsn) as db:
        return (
            db.scalar(
                select(BrowsePulse.id).where(
                    BrowsePulse.recipe == recipe,
                    BrowsePulse.sha256 == sha256,
                    BrowsePulse.status.in_(LIVE),
                    BrowsePulse.approved_at.is_not(None),
                )
            )
            is not None
        )


def due_pulses(dsn: str, now: Optional[datetime] = None, limit: int = 10) -> list[str]:
    with _get_session(dsn) as db:
        return list(
            db.scalars(
                select(BrowsePulse.id)
                .where(BrowsePulse.status == "active", BrowsePulse.next_run_at <= (now or _now()))
                .order_by(BrowsePulse.next_run_at)
                .limit(limit)
            ).all()
        )


# ── Comparing runs ────────────────────────────────────────────────────────


def _key(entry: Any, id_field: str) -> str:
    return str(entry.get(id_field)) if isinstance(entry, dict) else ""


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def diff(
    output: Any, state: dict[str, Any], id_field: str
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Return ``(new, changed)``; ``changed`` pairs are ``(entry, previous)``.

    One object counts as a single entry keyed ``_page``.
    """
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    field = id_field if isinstance(output, list) else "_page"
    last: dict[str, Any] = dict(state.get("last") or {})
    seen = set(state.get("seen") or [])
    new: list[dict[str, Any]] = []
    changed: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for entry in entries:
        key = _key(entry, field)
        if not key:
            continue
        previous = last.get(key)
        if key not in seen and previous is None:
            new.append(entry)
        elif previous is not None and _digest(previous) != _digest(entry):
            changed.append((entry, previous))
    return new, changed


def next_state(output: Any, state: dict[str, Any], id_field: str, keep: int = 2000) -> dict:
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    field = id_field if isinstance(output, list) else "_page"
    last = {_key(e, field): e for e in entries if _key(e, field)}
    seen = list(dict.fromkeys([*(state.get("seen") or []), *last]))[-keep:]
    return {**state, "last": last, "seen": seen, "count": len(last), "baseline": True}


# ── Conditions ────────────────────────────────────────────────────────────


def num(value: Any) -> float:
    """A number out of text like '€ 1.299,00', '$1,299.99', '12 GB' (nan if none)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"-?\d[\d.,']*", str(value or ""))
    if not match:
        return float("nan")
    raw = match.group(0).replace("'", "")
    if "," in raw and "." in raw:
        decimal = "," if raw.rfind(",") > raw.rfind(".") else "."
        raw = raw.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in raw:
        head, _, tail = raw.rpartition(",")
        raw = raw.replace(",", "") if len(tail) == 3 and head else raw.replace(",", ".")
    elif raw.count(".") > 1 or (raw.count(".") == 1 and len(raw.rpartition(".")[2]) == 3):
        raw = raw.replace(".", "")
    try:
        return float(raw.rstrip("."))
    except ValueError:
        return float("nan")


class _Fields:
    """Attribute access over a dict (``prev.price``); missing keys are None."""

    def __init__(self, data: Optional[dict[str, Any]]) -> None:
        self._data = data or {}

    def get(self, name: str) -> Any:
        return self._data.get(name)


_FUNCS: dict[str, Callable[..., Any]] = {
    "num": num,
    "len": lambda v: len(v) if v is not None else 0,
    "lower": lambda v: str(v or "").lower(),
    "contains": lambda a, b: str(b or "").lower() in str(a or "").lower(),
}
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def compile_condition(text: str) -> ast.Expression:
    """Parse a ``code`` condition, allowing only simple, safe expressions."""
    try:
        tree = ast.parse((text or "").strip(), mode="eval")
    except SyntaxError as exc:
        raise PulseError(f"condition is not a valid expression: {exc.msg}") from exc
    allowed = (
        ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
        ast.BinOp, ast.Compare, ast.Name, ast.Load, ast.Constant, ast.Attribute,
        ast.Call, ast.List, ast.Tuple, *_BINOPS, *_CMPOPS,
    )  # fmt: skip
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise PulseError(f"conditions cannot use {type(node).__name__}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in _FUNCS
        ):
            raise PulseError(f"conditions may only call {', '.join(_FUNCS)}")
        if isinstance(node, ast.Attribute) and not (
            isinstance(node.value, ast.Name) and node.value.id in ("prev", "item")
        ):
            raise PulseError("only prev.<field> and item.<field> may use dots")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PulseError("fields cannot start with _")
    return tree


def evaluate(tree: ast.Expression, entry: dict[str, Any], prev: Optional[dict]) -> bool:
    item, before = _Fields(entry), _Fields(prev)

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            return item.get(node.id)
        if isinstance(node, ast.Attribute):
            source = before if node.value.id == "prev" else item  # type: ignore[attr-defined]
            return source.get(node.attr)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.BoolOp):
            values = (ev(v) for v in node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.UnaryOp):
            value = ev(node.operand)
            return (not value) if isinstance(node.op, ast.Not) else -value
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp)
                if not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])  # type: ignore[attr-defined]
        raise PulseError(f"unsupported {type(node).__name__}")

    try:
        return bool(ev(tree))
    except Exception:  # noqa: BLE001 — a missing field or bad value means "no match"
        return False


def examples_block(examples: list[dict[str, Any]]) -> str:
    """Earlier verdicts on this pulse's alerts, for the ``llm`` prompt."""
    if not examples:
        return ""
    lines = [
        "Earlier alerts from this watch and what the user did with them "
        "(kept = wanted, dropped = should not have alerted):"
    ]
    for ex in examples:
        lines.append(f"- {'kept' if ex['verdict'] == 'accept' else 'dropped'}: {ex['entry']}")
    return "\n".join(lines) + "\n\n"


def llm_matches(
    cfg: Any,
    criteria: str,
    candidates: list[tuple[dict[str, Any], Optional[dict]]],
    key: str,
    examples: Optional[list[dict[str, Any]]] = None,
) -> list[tuple[dict[str, Any], str]]:
    """Ask the background model which candidates match *criteria*.

    *examples* are the user's verdicts on earlier alerts (``pulse_examples``).
    """
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    rows: list[dict[str, Any]] = [
        {"key": _key(e, key) or str(i), "entry": e, **({"before": p} if p else {})}
        for i, (e, p) in enumerate(candidates)
    ]
    prompt = (
        "You watch a web page for the user. Below are entries that are new or changed "
        "since the last check. Pick the ones that match the user's criteria.\n\n"
        f"Criteria: {criteria}\n\n"
        + examples_block(examples or [])
        + "Entries (JSON):\n"
        + json.dumps(rows, ensure_ascii=False, default=str)[:30000]
        + '\n\nAnswer with JSON only: {"matches": [{"key": "...", "why": "one short '
        'sentence"}]}. Use an empty list when nothing matches. Never invent keys.'
    )
    raw = complete_text(cfg, [{"role": "user", "content": prompt}], session="pulse-condition")
    picked = parse_json_object(raw).get("matches") or []
    by_key: dict[str, dict[str, Any]] = {str(r["key"]): r["entry"] for r in rows}
    out: list[tuple[dict[str, Any], str]] = []
    for match in picked if isinstance(picked, list) else []:
        if isinstance(match, dict) and str(match.get("key")) in by_key:
            out.append((by_key[str(match["key"])], str(match.get("why") or "")[:300]))
    return out


def find_matches(
    cfg: Any,
    kind: str,
    condition: Optional[str],
    new: list[dict[str, Any]],
    changed: list[tuple[dict[str, Any], dict[str, Any]]],
    id_field: str,
    pulse_id: Optional[str] = None,
) -> list[tuple[dict[str, Any], str]]:
    """Entries that should alert, each with a short reason."""
    if kind == "new":
        return [(e, "new") for e in new]
    if kind == "changed":
        return [(e, "new") for e in new] + [(e, "changed") for e, _ in changed]
    candidates: list[tuple[dict[str, Any], Optional[dict]]] = [(e, None) for e in new]
    candidates += [(e, p) for e, p in changed]
    if not candidates:
        return []
    if kind == "code":
        tree = compile_condition(condition or "")
        return [
            (e, "new" if p is None else "changed") for e, p in candidates if evaluate(tree, e, p)
        ]
    examples: list[dict[str, Any]] = []
    if pulse_id:
        from pawn_agent.core.emergence.labels import pulse_examples  # noqa: PLC0415

        examples = pulse_examples(cfg.db_dsn, pulse_id)
    return llm_matches(cfg, condition or "", candidates, id_field, examples)


def only_new_matches(
    output: Any,
    state: dict[str, Any],
    id_field: str,
    new: list[dict[str, Any]],
    changed: list[tuple[dict[str, Any], dict[str, Any]]],
    matches: list[tuple[dict[str, Any], str]],
) -> tuple[list[tuple[dict[str, Any], str]], list[str]]:
    """Alert once when an entry starts matching, not on every later change.

    ``state["alerted"]`` holds the keys that matched and were alerted. A key
    leaves it when the entry disappears or changes without matching, so it can
    alert again the next time it crosses. Returns ``(matches, alerted)``.
    """
    field = id_field if isinstance(output, list) else "_page"
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    current = {_key(e, field) for e in entries}
    looked_at = {_key(e, field) for e in new} | {_key(e, field) for e, _ in changed}
    matched = {_key(e, field) for e, _ in matches}
    before = set(state.get("alerted") or [])
    fresh = [(e, why) for e, why in matches if _key(e, field) not in before]
    alerted = ((before & current) - (looked_at - matched)) | matched
    return fresh, sorted(alerted)


def condition_fields(kind: str, condition: Optional[str]) -> list[str]:
    """Entry fields a ``code`` condition reads, in the order it reads them."""
    if kind != "code" or not condition:
        return []
    found: list[tuple[int, str]] = []
    for node in ast.walk(compile_condition(condition)):
        if isinstance(node, ast.Name) and node.id not in (*_FUNCS, "prev", "item"):
            found.append((node.col_offset, node.id))
        elif isinstance(node, ast.Attribute):
            found.append((node.col_offset, node.attr))
    names = [n for _, n in sorted(found) if n not in ("True", "False", "None")]
    return list(dict.fromkeys(names))


# ── Alerts ────────────────────────────────────────────────────────────────


def _short_url(value: Any) -> str:
    text = re.sub(r"^https?://(www\.)?", "", str(value))
    return text if len(text) <= 60 else text[:57] + "…"


def _entry_label(entry: dict[str, Any], fields: tuple[str, ...] = ()) -> str:
    for field in ("title", "name", "summary", "text", "id"):
        value = entry.get(field)
        if value not in (None, ""):
            label = str(value)
            break
    else:
        label = json.dumps({k: v for k, v in entry.items() if k != "_page"}, default=str)
    keys = list(dict.fromkeys([*fields, "price", "status", "severity", "score", "date"]))
    extras = [
        f"{k}: {entry[k]}"
        for k in keys
        if entry.get(k) not in (None, "") and str(entry[k]) not in label
    ]
    if not extras and entry.get("url"):
        extras.append(_short_url(entry["url"]))
    return label[:160] + (f" ({', '.join(extras)[:160]})" if extras else "")


def make_item(
    cfg: Any, pulse: dict[str, Any], matches: list[tuple[dict[str, Any], str]], url: str
) -> dict[str, Any]:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    count = len(matches)
    fields = tuple(condition_fields(pulse["condition_kind"], pulse["condition"]))
    head = _entry_label(matches[0][0], fields)
    text = f"{pulse['name']}: {head}" + (f" (+{count - 1} more)" if count > 1 else "")
    lines = [
        f"- {_entry_label(e, fields)} — {why}"
        + (f" — {e['url']}" if isinstance(e.get("url"), str) else "")
        for e, why in matches[:20]
    ]
    if count > 20:
        lines.append(f"- … and {count - 20} more")
    keys = ",".join(sorted(_digest(e) for e, _ in matches))
    item = itemdb.insert_item(
        cfg.db_dsn,
        source_kind="pulse",
        source_ref=pulse["id"],
        kind="pulse",
        text=text[:500],
        context="\n".join(lines),
        reason=f"Pulse {pulse['name']} ({pulse['condition_kind']}) on {url}",
        fingerprint=hashlib.sha256(f"{pulse['id']}:{keys}".encode()).hexdigest(),
        interrupt=bool(pulse["interrupt"]),
        status="new",
        payload={
            "pulse_id": pulse["id"],
            "recipe": pulse["recipe"],
            "url": url,
            "matches": [e for e, _ in matches[:50]],
        },
    )
    item["_event"] = record_event(
        cfg.db_dsn,
        pulse,
        "alert",
        text[len(pulse["name"]) + 2 :] if text.startswith(f"{pulse['name']}: ") else text,
        item_id=item["id"],
        data={
            "matches": count,
            "url": url,
            "entries": [{k: v for k, v in e.items() if k != "_page"} for e, _ in matches[:20]],
            "why": [why for _, why in matches[:20]],
        },
    )
    return item


def proposal_item(
    cfg: Any,
    pulse: dict[str, Any],
    text: str,
    reason: str,
    *,
    kind: str = "proposed",
    actor: str = "agent",
) -> Optional[dict]:
    """An inbox item the user can approve (kind ``pulse_proposal``).

    Also logs *kind* (``proposed`` by the agent, or ``recipe_changed`` /
    ``repair_pending`` by the system, which posts a card in the origin chat).
    """
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    sha = pulse.get("pending_sha256") or pulse["sha256"]
    item: Optional[dict] = None
    try:
        # One open proposal per pulse: an older one for another hash is stale
        # (it could no longer be approved); one for this hash is refreshed.
        for old in itemdb.list_items(
            cfg.db_dsn,
            statuses=list(itemdb.OPEN_STATUSES),
            kind="pulse_proposal",
            source_kind="pulse",
            source_ref=pulse["id"],
        ):
            if item is None and (old.get("payload") or {}).get("sha256") == sha:
                item = itemdb.update_item(cfg.db_dsn, old["id"], text=text[:500], reason=reason)
            else:
                itemdb.update_item(cfg.db_dsn, old["id"], status="dismissed")
    except Exception as exc:  # noqa: BLE001 — no coworker tables
        logger.info("pulse proposal items not checked: %s", exc)
    try:
        item = item or itemdb.insert_item(
            cfg.db_dsn,
            source_kind="pulse",
            source_ref=pulse["id"],
            kind="pulse_proposal",
            text=text[:500],
            reason=reason,
            fingerprint=hashlib.sha256(f"{pulse['id']}:{sha}".encode()).hexdigest(),
            interrupt=False,
            status="new",
            payload={"pulse_id": pulse["id"], "recipe": pulse["recipe"], "sha256": sha},
        )
    except Exception as exc:  # noqa: BLE001 — approval still works from the CLI
        logger.info("pulse proposal item skipped: %s", exc)
    record_event(
        cfg.db_dsn,
        pulse,
        kind,
        f"{text} {reason}".strip(),
        actor=actor,
        item_id=item["id"] if item else None,
        data={"sha256": sha},
    )
    return item


def info_item(
    cfg: Any,
    pulse: dict[str, Any],
    text: str,
    reason: str,
    *,
    kind: str = "notice",
    payload: Optional[dict[str, Any]] = None,
) -> None:
    """A pulse notice in the Inbox (repair, pause, offline), logged as *kind*."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    item: Optional[dict] = None
    try:
        item = itemdb.insert_item(
            cfg.db_dsn,
            source_kind="pulse",
            source_ref=pulse["id"],
            kind="pulse",
            text=text[:500],
            reason=reason,
            fingerprint=hashlib.sha256(
                f"{pulse['id']}:{text}:{_now():%Y%m%d}".encode()
            ).hexdigest(),
            interrupt=False,
            status="new",
            payload={"pulse_id": pulse["id"], "recipe": pulse["recipe"], **(payload or {})},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("pulse item failed: %s", exc)
    record_event(
        cfg.db_dsn,
        pulse,
        kind,
        f"{text}. {reason}".strip(),
        item_id=item["id"] if item else None,
    )


# ── Firing ────────────────────────────────────────────────────────────────

RunCommand = Callable[..., dict[str, Any]]


def _start_url(cfg: Any, slug: str) -> str:
    """The recipe's start page ("" when the note cannot be read): it decides
    whether the run needs the Tor browser."""
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser.recipes import load_recipe  # noqa: PLC0415

    try:
        return str(load_recipe(cfg, vault_store_from_config(cfg), slug).start_url)
    except Exception:  # noqa: BLE001 — the browser reports the broken recipe
        return ""


def _run_budget(cfg: Any, device: str) -> int:
    """Seconds for one recipe run; a page over Tor gets its browser's budget."""
    from pawn_server.core.browser.routing import (  # noqa: PLC0415
        command_timeout_s,
        is_tor_device,
    )

    budget = float(cfg.browse.pulses.run_timeout_s)
    return int(
        max(budget, command_timeout_s(cfg, device)) if is_tor_device(cfg, device) else budget
    )


def _device_for(cfg: Any, pulse_device: str, tool: str = "browse_run", url: str = "") -> str:
    """The device id for this run (``server`` / ``my-browser`` / ``any`` / a name).

    Raises ``CommandError`` when no such browser is online; callers treat that
    as an offline run.
    """
    from pawn_server.core.browser.routing import resolve_browser  # noqa: PLC0415

    return resolve_browser(cfg, pulse_device, tool, url)


def _save(dsn: str, pulse_id: str, **fields: Any) -> dict[str, Any]:
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        for key, value in fields.items():
            setattr(row, key, value)
        row.updated_at = _now()
        return pulse_view(row)


def _state(dsn: str, pulse_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        return dict(_get(db, pulse_id).state or {})


async def fire_pulse(
    cfg: Any, pulse_id: str, *, run: Optional[RunCommand] = None
) -> dict[str, Any]:
    """Run one pulse now. Returns ``{"outcome": …}`` (never raises for run errors)."""
    from pawn_server.core import device_commands  # noqa: PLC0415

    run = run or device_commands.run_command
    pulse = await asyncio.to_thread(get_pulse, cfg.db_dsn, pulse_id)
    state = await asyncio.to_thread(_state, cfg.db_dsn, pulse["id"])
    requested = state.pop("run_requested", None)
    if requested:
        await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], state=state)
    outcome = await _fire(cfg, pulse, state, run)
    await asyncio.to_thread(_log_run, cfg.db_dsn, pulse, outcome, requested)
    return outcome


def _run_text(outcome: dict[str, Any]) -> str:
    kind = outcome.get("outcome")
    if kind == "baseline":
        return f"recorded a baseline of {outcome.get('new', 0)} entries; alerts start next run"
    if kind == "quiet":
        return (
            f"nothing to alert ({outcome.get('new', 0)} new, "
            f"{outcome.get('changed', 0)} changed)"
        )
    if kind == "alert":
        return f"{outcome.get('matches')} matches, see the alert"
    return f"{kind}: {outcome.get('message') or ''}".strip(": ")


def _log_run(
    dsn: str, pulse: dict[str, Any], outcome: dict[str, Any], requested: Optional[dict]
) -> None:
    """Every run goes to the history. A requested run is told to the agent next
    turn, but posts no chat message: the chat's pulse dock shows it (an alert,
    if any, has its own card)."""
    record_event(
        dsn,
        pulse,
        "run",
        _run_text(outcome),
        data={**{k: v for k, v in outcome.items() if k != "item"}, "requested": requested},
        post=False,
        tell_agent=bool(requested),
    )


async def _fire(
    cfg: Any, pulse: dict[str, Any], state: dict[str, Any], run: RunCommand
) -> dict[str, Any]:
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.recipes import load_recipe, shape_error  # noqa: PLC0415

    settings = cfg.browse.pulses
    started = _now()
    with _get_session(cfg.db_dsn) as db:
        upcoming = next_run(_get(db, pulse["id"]), started)
    await asyncio.to_thread(
        _save, cfg.db_dsn, pulse["id"], last_run_at=started, next_run_at=upcoming
    )

    try:
        start_url = await asyncio.to_thread(_start_url, cfg, pulse["recipe"])
        device = _device_for(cfg, pulse["device"], url=start_url)
        budget = _run_budget(cfg, device)
        view = await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_run",
            {
                "recipe": pulse["recipe"],
                "sha256": pulse["sha256"],
                "timeout_s": budget,
            },
            device=device,
            timeout_s=float(budget) + 15,
            fresh_s=float(cfg.devices.presence_fresh_s),
        )
    except device_commands.CommandError as exc:
        view = {"status": "error", "result": {"code": "device_offline", "message": str(exc)}}

    result = view.get("result") or {}
    status = view.get("status")
    if status in ("expired", "delivered") or result.get("code") in (
        "device_offline",
        "browse_not_running",
    ):
        offline = int(state.get("offline") or 0) + 1
        await asyncio.to_thread(
            _save,
            cfg.db_dsn,
            pulse["id"],
            state={**state, "offline": offline, "last_error": result.get("message") or status},
        )
        if offline == int(settings.offline_alert_after):
            info_item(
                cfg,
                pulse,
                f"Pulse {pulse['name']} could not reach its browser",
                f"{offline} runs in a row: {result.get('message') or status}",
                kind="offline",
            )
        return {"outcome": "offline", "message": result.get("message") or status}

    error: Optional[str] = None
    recipe: Any = None
    code = result.get("code") or ""
    output = result.get("output")
    if status != "ok":
        error = result.get("message") or f"the browser answered {status}"
    else:
        recipe = await asyncio.to_thread(_load, cfg, pulse["recipe"], load_recipe)
        error = shape_error(
            output, recipe.id_field if recipe else "id", recipe.schema if recipe else None
        )
    if code == "recipe_changed":
        return await _recipe_changed(cfg, pulse, state, error or "")
    if code == "needs_human":
        return await _needs_human(cfg, pulse, state, error or "", load_recipe)
    if error:
        return await _failed(cfg, pulse, state, error)

    id_field = recipe.id_field if recipe else "id"
    baseline = bool(state.get("baseline"))
    new, changed = diff(output, state, id_field)
    matches: list[tuple[dict[str, Any], str]] = []
    if baseline and (new or changed):
        try:
            matches = await asyncio.to_thread(
                find_matches,
                cfg,
                pulse["condition_kind"],
                pulse["condition"],
                new,
                changed,
                id_field,
                pulse["id"],
            )
        except Exception as exc:  # noqa: BLE001 — keep the state; try again next time
            logger.warning("pulse %s condition failed: %s", pulse["id"], exc)
            return {"outcome": "condition_failed", "message": str(exc)}
    alerted: list[str] = []
    if pulse["condition_kind"] in ("code", "llm"):
        matches, alerted = only_new_matches(output, state, id_field, new, changed, matches)
    fresh = next_state(output, state, id_field)
    fresh.update(offline=0, last_error=None)
    if pulse["condition_kind"] in ("code", "llm"):
        fresh["alerted"] = alerted
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], state=fresh, failures=0, repairs=0)
    from pawn_server.core import pulse_feed  # noqa: PLC0415

    match_field = id_field if isinstance(output, list) else "_page"
    await asyncio.to_thread(
        pulse_feed.ingest,
        cfg.db_dsn,
        pulse["id"],
        output,
        id_field,
        alerted=[_key(e, match_field) for e, _ in matches],
        schema=recipe.schema if recipe is not None else None,
    )
    if recipe is not None and not recipe.schema:
        # Recipes saved before schemas existed learn one from their first good run.
        await asyncio.to_thread(_learn_schema, cfg, recipe, output)
    if not matches:
        return {
            "outcome": "baseline" if not baseline else "quiet",
            "new": len(new),
            "changed": len(changed),
        }
    url = str(result.get("url") or "")
    item = await asyncio.to_thread(make_item, cfg, pulse, matches, url)
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], last_alert_at=_now())
    if pulse["interrupt"]:
        from pawn_server.core.notify import notify  # noqa: PLC0415

        await notify(cfg, kind="pulse", text=item["text"], link=url, item_id=item["id"])
    from pawn_server.core import pulse_subs  # noqa: PLC0415

    try:
        current = await asyncio.to_thread(get_pulse, cfg.db_dsn, pulse["id"])
        await pulse_subs.deliver_alert(
            cfg,
            current,
            [{k: v for k, v in e.items() if k != "_page"} for e, _ in matches],
            event=item.get("_event"),
            item_id=item["id"],
        )
    except Exception as exc:  # noqa: BLE001 — subscribers never break the pulse
        logger.warning("pulse %s subscribers not reached: %s", pulse["id"], exc)
    return {"outcome": "alert", "matches": len(matches), "item": item["short_id"]}


def _load(cfg: Any, slug: str, loader: Callable[..., Any]) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    try:
        return loader(cfg, vault_store_from_config(cfg), slug)
    except Exception:  # noqa: BLE001
        return None


def _learn_schema(cfg: Any, recipe: Any, output: Any) -> None:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser.recipes import infer_schema, save_recipe  # noqa: PLC0415

    schema = infer_schema(output)
    if not schema:
        return
    recipe.schema = schema
    try:
        save_recipe(cfg, vault_store_from_config(cfg), recipe)
    except Exception as exc:  # noqa: BLE001 — the check just stays off
        logger.info("pulse recipe %s: schema not saved: %s", recipe.slug, exc)


async def _recipe_changed(cfg: Any, pulse: dict, state: dict, message: str) -> dict[str, Any]:
    """The note was edited: hold the pulse until the new hash is approved."""
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser.recipes import load_recipe  # noqa: PLC0415

    recipe = await asyncio.to_thread(
        load_recipe, cfg, vault_store_from_config(cfg), pulse["recipe"]
    )
    updated = await asyncio.to_thread(
        _save,
        cfg.db_dsn,
        pulse["id"],
        status="paused",
        pending_sha256=recipe.sha256,
        paused_reason="the recipe note changed; approve the new version",
        state={**state, "last_error": message},
    )
    proposal_item(
        cfg,
        updated,
        f"Approve the edited recipe for pulse {pulse['name']}?",
        f"Recipe {pulse['recipe']} changed (new hash {recipe.sha256[:12]}).",
        kind="recipe_changed",
        actor="system",
    )
    return {"outcome": "recipe_changed"}


async def _needs_human(
    cfg: Any, pulse: dict, state: dict, error: str, load_recipe: Any
) -> dict[str, Any]:
    """A login or bot check: no repair (a new script cannot sign in). One Item a
    day with the page to open in the portal Browser tab (payload ``needs_human``)."""
    state = {**state, "last_error": error[:1000], "offline": 0}
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], state=state)
    recipe = await asyncio.to_thread(_load, cfg, pulse["recipe"], load_recipe)
    url = recipe.start_url if recipe else ""
    found = re.search(r"https?://\S+", error)
    info_item(
        cfg,
        pulse,
        f"Pawn needs you to log in for pulse {pulse['name']}",
        f"{error[:400]}. Open it in the portal Browser tab and sign in; the next run uses that login.",
        kind="needs_human",
        payload={"needs_human": True, "url": url, "login_url": found.group(0) if found else url},
    )
    return {"outcome": "needs_human", "message": error}


async def _failed(cfg: Any, pulse: dict, state: dict, error: str) -> dict[str, Any]:
    failures = pulse["failures"] + 1
    state = {**state, "last_error": error[:1000], "offline": 0}
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], failures=failures, state=state)
    settings = cfg.browse.pulses
    if pulse["repairs"] < int(settings.max_repairs):
        try:
            return await repair_pulse(cfg, pulse["id"], error)
        except Exception as exc:  # noqa: BLE001
            logger.warning("pulse %s repair failed: %s", pulse["id"], exc)
            error = f"{error}; repair failed: {exc}"
    if failures >= int(settings.pause_after_failures):
        await asyncio.to_thread(
            set_status, cfg.db_dsn, pulse["id"], "paused", error[:500], actor="system"
        )
        info_item(
            cfg,
            pulse,
            f"Pulse {pulse['name']} is paused: its recipe stopped working",
            error[:500],
            kind="paused",
        )
        return {"outcome": "paused", "message": error}
    return {"outcome": "failed", "message": error}


# ── Repair ────────────────────────────────────────────────────────────────

_JS_BLOCK = re.compile(r"```(?:js|javascript)[^\n]*\n(.*?)\n```", re.S)


def repair_prompt(recipe: Any, error: str, outline: str) -> str:
    return "\n".join(
        [
            "A saved browser recipe stopped working. Write a new script for it.",
            "",
            f"Recipe: {recipe.name}",
            f"Start page: {recipe.start_url}",
            "What it does (the user's own steps):",
            recipe.steps or "(not described)",
            "",
            f"It must return JSON: a list of objects, each with a stable {recipe.id_field!r} "
            "field (or one object).",
            *(
                [
                    "It must fit this JSON Schema (same field names and types as before):",
                    json.dumps(recipe.schema, ensure_ascii=False),
                ]
                if recipe.schema
                else []
            ),
            "",
            f"Error from the last run: {error}",
            "",
            "Old script:",
            "```js",
            recipe.script,
            "```",
            "",
            "Outline of the start page now (refs are not usable in scripts; use CSS "
            "selectors, text or roles with page.$$eval / page.locator / page.evaluate):",
            outline[:15000],
            "",
            "Rules: the script is the body of an async function with `page` already on "
            "the start page. Use only `page` (no context, newPage, browse.*, fetch to other "
            "sites). Answer with one ```js block and nothing else.",
        ]
    )


async def repair_pulse(
    cfg: Any, pulse_id: str, error: str, *, run: Optional[RunCommand] = None
) -> dict[str, Any]:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.background_llm import complete_text  # noqa: PLC0415
    from pawn_server.core.browser.recipes import (  # noqa: PLC0415
        RecipeError,
        check_script,
        load_recipe,
        save_recipe,
        shape_error,
    )
    from pawn_server.core.browser.routing import command_timeout_s  # noqa: PLC0415

    run = run or device_commands.run_command
    pulse = await asyncio.to_thread(get_pulse, cfg.db_dsn, pulse_id)
    store = vault_store_from_config(cfg)
    recipe = await asyncio.to_thread(load_recipe, cfg, store, pulse["recipe"])
    device = _device_for(cfg, pulse["device"], url=recipe.start_url)
    timeout = command_timeout_s(cfg, device)
    budget = _run_budget(cfg, device)
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], repairs=pulse["repairs"] + 1)

    outline_view = await asyncio.to_thread(
        run,
        cfg.db_dsn,
        "browse_read",
        {"op": "open", "url": recipe.start_url, "text": False},
        device=device,
        timeout_s=timeout,
    )
    tab = (outline_view.get("result") or {}).get("tab")
    outline = ""
    if outline_view.get("status") == "ok" and tab:
        snap = await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_read",
            {"op": "snapshot", "tab": tab, "max_chars": 15000},
            device=device,
            timeout_s=timeout,
        )
        outline = str((snap.get("result") or {}).get("text") or "")
        await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_read",
            {"op": "close", "tab": tab},
            device=device,
            timeout_s=timeout,
        )
    raw = await asyncio.to_thread(
        complete_text,
        cfg,
        [{"role": "user", "content": repair_prompt(recipe, error, outline)}],
        session=f"pulse-repair-{pulse['id']}",
    )
    match = _JS_BLOCK.search(raw or "")
    if not match:
        raise PulseError("the model did not return a script")
    new_script = match.group(1).strip()
    try:
        check_script(new_script)
    except RecipeError as exc:
        raise PulseError(f"the repaired script is not allowed: {exc}") from exc
    recipe.script = new_script
    recipe.extra["repaired"] = _now().strftime("%Y-%m-%dT%H:%M:%SZ")
    await asyncio.to_thread(save_recipe, cfg, store, recipe)
    view = await asyncio.to_thread(
        run,
        cfg.db_dsn,
        "browse_run",
        {
            "recipe": recipe.slug,
            "sha256": recipe.sha256,
            "dry_run": True,
            "timeout_s": budget,
        },
        device=device,
        timeout_s=float(budget) + 15,
    )
    result = view.get("result") or {}
    problem = (
        shape_error(result.get("output"), recipe.id_field, recipe.schema)
        if view.get("status") == "ok"
        else (result.get("message") or "dry run failed")
    )
    if problem:
        raise PulseError(f"the repaired script does not work either: {problem}")
    if recipe.read_only:
        # Same origins, read-only tab: the repair cannot do anything the
        # approved recipe could not, so it runs without a new approval.
        updated = await asyncio.to_thread(
            _save, cfg.db_dsn, pulse["id"], sha256=recipe.sha256, pending_sha256=None, failures=0
        )
        info_item(
            cfg,
            updated,
            f"Pawn repaired the recipe for pulse {pulse['name']}",
            f"Last error: {error[:300]}. The new script returned valid data.",
            kind="repaired",
        )
        return {"outcome": "repaired"}
    updated = await asyncio.to_thread(
        _save,
        cfg.db_dsn,
        pulse["id"],
        status="paused",
        pending_sha256=recipe.sha256,
        paused_reason="repaired script waits for approval",
    )
    proposal_item(
        cfg,
        updated,
        f"Approve the repaired recipe for pulse {pulse['name']}?",
        f"Last error: {error[:300]}. The recipe can act on pages, so it needs you.",
        kind="repair_pending",
        actor="system",
    )
    return {"outcome": "repair_pending"}


# ── Loop ──────────────────────────────────────────────────────────────────


async def run_pulse_tick(cfg: Any) -> int:
    fired = 0
    for pulse_id in await asyncio.to_thread(due_pulses, cfg.db_dsn):
        try:
            outcome = await fire_pulse(cfg, pulse_id)
            logger.info("pulse %s: %s", pulse_id, outcome)
        except Exception:  # noqa: BLE001 — one broken pulse must not stop the others
            logger.exception("pulse %s failed", pulse_id)
        fired += 1
    from pawn_server.core import pulse_subs  # noqa: PLC0415

    try:
        await pulse_subs.run_digests(cfg)
    except Exception:  # noqa: BLE001
        logger.exception("pulse digests failed")
    return fired


async def start_pulse_loop(cfg: Any) -> None:
    """Fire due pulses every ``browse.pulses.poll_s`` seconds, forever."""
    poll = max(5.0, float(cfg.browse.pulses.poll_s))
    while True:
        try:
            await run_pulse_tick(cfg)
        except Exception:  # noqa: BLE001
            logger.exception("pulse tick failed")
        await asyncio.sleep(poll)
