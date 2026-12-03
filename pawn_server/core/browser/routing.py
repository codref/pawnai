"""Which browser runs a browse command: ``server``, ``my-browser``, ``any``.

- ``server``: Pawn's own headless browser (``browse.server.device_name``).
- ``my-browser``: the user's desktop browser, through ``pawnai-assistant``
  (a desktop device offering the tool, other than the server browser). Only
  while it reports fresh presence: a command for an absent desktop would just
  wait and expire.
- ``any``: the server browser when it is up, otherwise the user's desktop.
- ``auto`` / a device name or id: as ``device_commands.resolve_device``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from pawn_agent.utils.db import Device, _get_session

#: ``platform`` the server browser registers with (see :mod:`.worker`).
SERVER_PLATFORM = "pawn-server"
ALIASES = ("server", "my-browser", "any")


def _fresh(row: Device, fresh_s: float, now: datetime) -> bool:
    if row.presence_at is None:
        return False
    state = str((row.presence or {}).get("state") or "active")
    return state != "away" and (now - row.presence_at).total_seconds() <= fresh_s


def resolve_browser(cfg: Any, wanted: str, tool: str) -> str:
    """Turn ``server`` / ``my-browser`` / ``any`` into a device id.

    Anything else is returned unchanged for ``run_command`` to resolve.
    """
    from pawn_server.core.device_commands import CommandError  # noqa: PLC0415

    choice = (wanted or "").strip() or str(cfg.browse.default_device or "server")
    if choice not in ALIASES:
        return choice
    server_name = str(cfg.browse.server.device_name or "server")
    if choice == "server":
        return server_name
    fresh_s = float(getattr(cfg.devices, "presence_fresh_s", 600.0))
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with _get_session(cfg.db_dsn) as db:
        rows = [
            r
            for r in db.scalars(select(Device).where(Device.kind == "desktop")).all()
            if tool in (r.capabilities or []) and _fresh(r, fresh_s, now)
        ]
        server = [r for r in rows if r.platform == SERVER_PLATFORM or r.name == server_name]
        desktops = sorted(
            (r for r in rows if r not in server),
            key=lambda r: (
                str((r.presence or {}).get("state") or "active") == "active",
                r.presence_at or datetime.min,
            ),
            reverse=True,
        )
        if choice == "any" and server:
            return str(server[0].id)
        if desktops:
            return str(desktops[0].id)
    if choice == "any":
        raise CommandError("No browser is online: neither the server browser nor your desktop.")
    raise CommandError(
        "Your desktop browser is not connected: run pawn-assistant with Browse and turn on "
        "'Lend my browser to Pawn'.",
        status_code=404,
    )


BROWSE_TOOLS = ("browse_read", "browse_act")


def device_for_tab(cfg: Any, tab: str, *, lookback: int = 300) -> str | None:
    """The device whose browser opened ``tab`` (tab ids belong to one browser).

    Later commands on a tab go there even when the agent forgets ``--device``.
    """
    from pawn_agent.utils.db import DeviceCommand  # noqa: PLC0415

    tab = str(tab).strip()
    if not tab:
        return None
    try:
        with _get_session(cfg.db_dsn) as db:
            rows = db.scalars(
                select(DeviceCommand)
                .where(DeviceCommand.tool.in_(BROWSE_TOOLS), DeviceCommand.status == "ok")
                .order_by(DeviceCommand.created_at.desc())
                .limit(lookback)
            ).all()
            for row in rows:
                result = row.result or {}
                if result.get("op") == "open" and str(result.get("tab") or "") == tab:
                    return str(row.device_id)
    except Exception:  # noqa: BLE001 — a routing hint; the default browser still works
        return None
    return None


def pick_browser(cfg: Any, wanted: str, tool: str, tab: str | None = None) -> str:
    """:func:`resolve_browser`, but a tab's own browser wins when no device was given."""
    if tab and not (wanted or "").strip():
        owner = device_for_tab(cfg, tab)
        if owner:
            return owner
    return resolve_browser(cfg, wanted, tool)


def browser_line(cfg: Any, view: dict[str, Any], tool: str) -> str:
    """'Browser: …' for an open result, naming other browsers that are online."""
    name = str(view.get("device") or "")
    server_name = str(cfg.browse.server.device_name or "server")
    if name == server_name:
        line = f"Browser: {name} (Pawn's server browser, no user logins)"
        try:
            mine = resolve_browser(cfg, "my-browser", tool)
            with _get_session(cfg.db_dsn) as db:
                row = db.get(Device, mine)
                other = row.name if row else mine
        except Exception:  # noqa: BLE001 — nobody else online
            return line
        return f"{line}. Also online: {other}, the user's browser (--device {other})"
    return f"Browser: {name} (the user's own browser)"
