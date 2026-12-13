"""Site connectors run by the Pawn browser extension (docs/CONNECTORS.md).

The extension lends the user's own browser (their Microsoft 365 sign-in) as a
device offering the ``connector`` tool. A connector call is one device
command ``{connector, op, args}``; the extension reads the data the page
itself receives (Outlook's data worker replies, Copilot's chat hub frames) and
answers with JSON. Tokens never leave the browser: the page script forwards
only allowlisted result shapes.

This module validates calls, picks the browser and turns results into text
for the model. Domain code lives in :mod:`.outlook`, :mod:`.copilot` and
:mod:`.calendar_sync`.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

#: Platform the extension registers with (``devices.platform``).
EXTENSION_PLATFORM = "pawn-extension"

#: Operations each connector understands.
OPS: dict[str, tuple[str, ...]] = {
    "outlook": ("health", "calendar.range", "calendar.event"),
    "copilot": ("health", "ask"),
}

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CONVERSATION_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")
_RANGE_MAX_DAYS = 28
#: How far from today a calendar range may reach. The extension pages Outlook
#: one week at a time, so a wrong year (2025 for 2026) would page for minutes.
_RANGE_PAST_DAYS = 62
_RANGE_AHEAD_DAYS = 182
_TEXT_MAX = 8000


class ConnectorError(ValueError):
    """A connector call that cannot be made (bad args, no browser, off)."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _day(raw: Any, key: str) -> str:
    text = str(raw or "").strip()
    if not _DAY_RE.match(text):
        raise ConnectorError(f"{key} must be YYYY-MM-DD")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ConnectorError(f"{key} is not a real date") from exc
    return text


def validate_call(raw: dict[str, Any], *, today: Optional[date] = None) -> dict[str, Any]:
    """Check a ``connector`` command's args; returns the clean copy."""
    if not isinstance(raw, dict):
        raise ConnectorError("args must be an object")
    unknown = sorted(set(raw) - {"connector", "op", "args"})
    if unknown:
        raise ConnectorError(f"Unexpected args for connector: {', '.join(unknown)}")
    connector = str(raw.get("connector") or "").strip().lower()
    if connector not in OPS:
        raise ConnectorError(f"connector must be one of {', '.join(OPS)}")
    op = str(raw.get("op") or "").strip()
    if op not in OPS[connector]:
        raise ConnectorError(f"{connector} has no op {op!r} ({', '.join(OPS[connector])})")
    args = raw.get("args") or {}
    if not isinstance(args, dict):
        raise ConnectorError("args.args must be an object")
    clean: dict[str, Any] = {}
    if (connector, op) == ("outlook", "calendar.range"):
        start = _day(args.get("from"), "from")
        end = _day(args.get("to"), "to")
        if end < start:
            raise ConnectorError("to must not be before from")
        if (date.fromisoformat(end) - date.fromisoformat(start)).days >= _RANGE_MAX_DAYS:
            raise ConnectorError(f"a range covers at most {_RANGE_MAX_DAYS} days")
        now = today or date.today()
        earliest = now - timedelta(days=_RANGE_PAST_DAYS)
        latest = now + timedelta(days=_RANGE_AHEAD_DAYS)
        if date.fromisoformat(end) < earliest or date.fromisoformat(start) > latest:
            raise ConnectorError(
                f"today is {now.isoformat()}: a calendar range must fall between "
                f"{earliest.isoformat()} and {latest.isoformat()} (check the year)"
            )
        if date.fromisoformat(start) < earliest:
            start = earliest.isoformat()
        if date.fromisoformat(end) > latest:
            end = latest.isoformat()
        clean = {"from": start, "to": end}
        if args.get("detail_until"):
            clean["detail_until"] = _day(args.get("detail_until"), "detail_until")
    elif (connector, op) == ("outlook", "calendar.event"):
        event_id = str(args.get("id") or "").strip()
        if not event_id or len(event_id) > 400:
            raise ConnectorError("calendar.event needs an id (at most 400 characters)")
        clean = {"id": event_id}
    elif (connector, op) == ("copilot", "ask"):
        text = str(args.get("text") or "").strip()
        if not text:
            raise ConnectorError("ask needs text")
        if len(text) > _TEXT_MAX:
            raise ConnectorError(f"text is longer than {_TEXT_MAX} characters")
        clean = {"text": text, "new_chat": bool(args.get("new_chat"))}
        conversation = str(args.get("conversation_id") or "").strip()
        if conversation:
            if not _CONVERSATION_RE.match(conversation):
                raise ConnectorError("conversation_id looks wrong")
            clean["conversation_id"] = conversation
        if args.get("timeout_s") is not None:
            try:
                clean["timeout_s"] = max(10, min(int(float(args["timeout_s"])), 600))
            except (TypeError, ValueError) as exc:
                raise ConnectorError("timeout_s must be a number") from exc
    return {"connector": connector, "op": op, "args": clean}


# ── Device choice ─────────────────────────────────────────────────────────────


def _naive_utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def pick_device(cfg: Any, wanted: str = "") -> str:
    """The extension device that runs connectors now (id).

    ``auto`` (default) takes the freshest present device offering
    ``connector``; a name or id picks that one. Raises :class:`ConnectorError`
    when no browser is lending connectors, rather than queueing a command
    nobody will take.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import Device, _get_session  # noqa: PLC0415

    section = getattr(cfg, "connectors", None)
    if section is not None and not getattr(section, "enabled", True):
        raise ConnectorError("Connectors are turned off (connectors.enabled).", status_code=409)
    choice = (wanted or str(getattr(section, "device", "") or "auto")).strip() or "auto"
    fresh_s = float(getattr(getattr(cfg, "devices", None), "presence_fresh_s", 600.0))
    now = _naive_utc_now()
    with _get_session(cfg.db_dsn) as db:
        rows = [
            r for r in db.scalars(select(Device)).all() if "connector" in (r.capabilities or [])
        ]
        for row in rows:
            db.expunge(row)
    if choice != "auto":
        named = [r for r in rows if choice in (r.id, r.name)]
        if not named:
            raise ConnectorError(f"No browser named {choice!r} offers connectors.", status_code=404)
        rows = named

    def fresh(row: Any) -> bool:
        if row.presence_at is None:
            return False
        state = str((row.presence or {}).get("state") or "active")
        return state != "away" and (now - row.presence_at).total_seconds() <= fresh_s

    present = [r for r in rows if fresh(r)]
    if not present:
        raise ConnectorError(
            "No browser is lending Pawn its connectors right now. Open Chrome with the Pawn "
            "extension and turn on 'Lend this browser to Pawn' in its settings.",
            status_code=409,
        )
    return max(present, key=lambda r: r.presence_at or datetime.min).id


def call(
    cfg: Any,
    connector: str,
    op: str,
    args: Optional[dict[str, Any]] = None,
    *,
    device: str = "",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run one connector operation on the user's browser; returns the command view."""
    from pawn_server.core import device_commands  # noqa: PLC0415

    target = pick_device(cfg, device)
    return device_commands.run_command(
        cfg.db_dsn,
        "connector",
        {"connector": connector, "op": op, "args": dict(args or {})},
        device=target,
        timeout_s=timeout_s,
        fresh_s=float(getattr(getattr(cfg, "devices", None), "presence_fresh_s", 600.0)),
    )


def result_or_raise(view: dict[str, Any]) -> dict[str, Any]:
    """The result of a finished call, or :class:`ConnectorError` with the reason."""
    status = view.get("status")
    result = dict(view.get("result") or {})
    if status == "ok":
        return result
    message = str(result.get("message") or result.get("error") or "").strip()
    if status in ("expired", "delivered"):
        raise ConnectorError(
            "The browser did not answer in time"
            + (f" ({message})" if message else "")
            + ". Is Chrome open with the Pawn extension?",
            status_code=504,
        )
    raise ConnectorError(message or f"connector {status}", status_code=502)


def describe_view(view: dict[str, Any]) -> str:
    """Readable text of a raw ``connector`` command (device API / history)."""
    args = view.get("args") or {}
    name = f"{args.get('connector')}.{args.get('op')}"
    try:
        result = result_or_raise(view)
    except ConnectorError as exc:
        return f"Error: {name}: {exc}"
    if args.get("connector") == "copilot" and args.get("op") == "ask":
        from pawn_server.core.connectors.copilot import describe_answer  # noqa: PLC0415

        return describe_answer(result)
    keys = ", ".join(sorted(result)) or "nothing"
    return f"{name}: ok ({keys})"
