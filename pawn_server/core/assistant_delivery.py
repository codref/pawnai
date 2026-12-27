"""Get one alert in front of the user: a desktop assistant, else the phone.

Shared by the reminders loop (``drops.py``) and the call alerts
(``event_alerts.py``).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ACK_WAIT_S = 15.0
FRESH_S = 600.0
#: How long a device that rings its own alarms (``local_alerts``) goes first.
HEAD_START = timedelta(seconds=45)
#: …if it was seen this recently.
_LOCAL_SEEN = timedelta(hours=24)


def pick_assistant(cfg: Any, tool: str, *, prefer: Optional[str] = None) -> Optional[Any]:
    """A fresh assistant that offers *tool*: *prefer* first, else a desktop."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import Device  # noqa: PLC0415
    from pawn_core.database import _get_session  # noqa: PLC0415
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        rows = list(db.scalars(select(Device)).all())
        for r in rows:
            db.expunge(r)
    now = dc._now()
    fresh = [
        r for r in rows if tool in (r.capabilities or []) and dc._is_fresh(r, FRESH_S, now)
    ]
    for r in fresh:
        if prefer and r.id == prefer:
            return r
    desktops = [r for r in fresh if (r.kind or "phone") == "desktop"]
    return dc.pick_auto(desktops, tool=tool, fresh_s=FRESH_S) if desktops else None


def rings_itself(cfg: Any, pick: Callable[[], Optional[Any]]) -> bool:
    """Would this alert go to a phone that also has it on its own alarms?
    ``pick`` is the :func:`pick_assistant` choice (None = the phone channels),
    asked only when there is such a phone."""
    from sqlalchemy import select  # noqa: PLC0415
    from sqlalchemy.exc import SQLAlchemyError  # noqa: PLC0415

    from pawn_agent.utils.db import Device  # noqa: PLC0415
    from pawn_core.database import _get_session  # noqa: PLC0415
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    since = dc._now() - _LOCAL_SEEN
    try:
        with _get_session(cfg.db_dsn) as db:
            rows = db.execute(select(Device.capabilities, Device.last_seen)).all()
    except SQLAlchemyError as exc:
        logger.info("alerts: no device list: %s", exc)
        return False
    if not any("local_alerts" in (caps or []) and seen and seen >= since for caps, seen in rows):
        return False
    target = pick()
    return target is None or "local_alerts" in (target.capabilities or [])


def send_to_assistant(
    cfg: Any,
    target: Any,
    tool: str,
    args: dict[str, Any],
    *,
    label: str,
    sleep: Callable[[float], None],
) -> bool:
    """Queue *tool* on *target* and wait until it takes it."""
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    try:
        _dev, command_id, push_error = dc.queue_command(
            cfg.db_dsn, tool, args, device=target.id, ttl_s=ACK_WAIT_S + 30
        )
    except dc.CommandError as exc:
        logger.info("%s: assistant %s refused: %s", label, target.id, exc)
        return False
    if push_error:
        logger.info("%s: push to %s failed: %s", label, target.id, push_error)
    waited = 0.0
    while waited < ACK_WAIT_S:
        view = dc.get_command(cfg.db_dsn, command_id) or {}
        status = view.get("status")
        if status in ("delivered", "ok"):
            return True
        if status in ("error", "denied", "expired"):
            return False
        sleep(1.0)
        waited += 1.0
    # Withdraw it before falling back to the phone, or an assistant that
    # reconnects would alert a second time. If one took it just now, it is done.
    if dc.withdraw_command(cfg.db_dsn, command_id):
        return False
    return (dc.get_command(cfg.db_dsn, command_id) or {}).get("status") in ("delivered", "ok")


def phone_channels(cfg: Any) -> bool:
    """Is any phone channel (ntfy, Matrix) configured?"""
    notify_cfg = getattr(getattr(cfg, "coworker", None), "notify", None)
    ntfy = bool(getattr(notify_cfg, "ntfy_url", "") and getattr(notify_cfg, "topic", ""))
    target = getattr(getattr(cfg, "coworker", None), "matrix_target", None) or "matrix"
    matrix = bool(getattr(cfg, "queue_producers", None)) and target in (cfg.queue_producers or {})
    return ntfy or matrix


def send_to_phone(cfg: Any, *, kind: str, text: str, link: str = "") -> None:
    """Notify the phone from a worker thread. Raises when no channel took it."""
    from pawn_server.core.notify import notify  # noqa: PLC0415

    if not asyncio.run(notify(cfg, kind=kind, text=text, link=link)):
        raise RuntimeError("no phone channel took it")  # notify() only records channel errors
