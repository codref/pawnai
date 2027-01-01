"""Which browser runs a browse command: ``server``, ``my-browser``, ``any``.

- ``server``: Pawn's own headless browser (``browse.server.device_name``).
- ``my-browser``: the user's desktop browser, through ``pawnai-assistant``
  (a desktop device offering the tool, other than the server browser). Only
  while it reports fresh presence: a command for an absent desktop would just
  wait and expire.
- ``any``: the server browser when it is up, otherwise the user's desktop.
- ``tor``: the Tor browser (``browse.tor.device_name``). ``.onion`` pages always
  go there; the clear web only when it is asked for by name.
- ``auto`` / a device name or id: as ``device_commands.resolve_device``.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from pawn_agent.utils.db import Device, _get_session

#: ``platform`` the server browsers register with (see :mod:`.worker`).
SERVER_PLATFORM = "pawn-server"
TOR_PLATFORM = "pawn-tor"
ALIASES = ("server", "my-browser", "any")


def _fresh(row: Device, fresh_s: float, now: datetime) -> bool:
    if row.presence_at is None:
        return False
    state = str((row.presence or {}).get("state") or "active")
    return state != "away" and (now - row.presence_at).total_seconds() <= fresh_s


def tor_name(cfg: Any) -> str:
    return str(getattr(getattr(cfg.browse, "tor", None), "device_name", "") or "tor")


def _tor_browser(cfg: Any) -> str:
    from pawn_server.core.device_commands import CommandError  # noqa: PLC0415

    if not getattr(getattr(cfg.browse, "tor", None), "enabled", False):
        raise CommandError(
            "Tor browsing is off: run `pawn-server browser setup --tor`, set "
            "browse.tor.enabled: true and restart pawn-server."
        )
    return tor_name(cfg)


def _platform(cfg: Any, device: str) -> str:
    """``platform`` of a device given by id or name ("" when unknown)."""
    try:
        with _get_session(cfg.db_dsn) as db:
            row = db.scalars(
                select(Device).where((Device.id == device) | (Device.name == device))
            ).first()
            return str(row.platform or "") if row else ""
    except Exception:  # noqa: BLE001 — no database: only names are known
        return ""


def site_url(cfg: Any, name: str) -> str:
    """URL of a named onion site (``browse.tor.sites``, edited only by the user)."""
    from pawn_server.core.device_commands import CommandError  # noqa: PLC0415

    sites = dict(getattr(getattr(cfg.browse, "tor", None), "sites", None) or {})
    key = re.sub(r"[\W_]+", "", (name or "").lower())
    for label, url in sites.items():
        if key and re.sub(r"[\W_]+", "", label.lower()) == key:
            return str(url)
    known = ", ".join(sorted(sites)) or "none yet; the user adds them in Settings → Tor"
    raise CommandError(f"No onion site named {name!r}. Known sites: {known}.")


def is_tor_device(cfg: Any, device: str) -> bool:
    device = (device or "").strip()
    if not device or device in ALIASES:
        return False
    return device == tor_name(cfg) or _platform(cfg, device) == TOR_PLATFORM


def command_timeout_s(cfg: Any, device: str) -> float:
    """Round trip budget of the browser *device* (a :func:`resolve_browser` result)."""
    if is_tor_device(cfg, device):
        return min(float(cfg.browse.tor.command_timeout_s), 135.0)
    return float(cfg.browse.command_timeout_s)


def resolve_browser(cfg: Any, wanted: str, tool: str, url: str = "") -> str:
    """Turn ``server`` / ``my-browser`` / ``any`` into a device id.

    With an onion *url* the Tor browser is the only one that can open it: it
    is used unless a different browser was named, which is an error, never a
    silent switch. Anything else is returned unchanged for ``run_command``.
    """
    from pawn_core.onion import is_onion_url  # noqa: PLC0415
    from pawn_server.core.device_commands import CommandError  # noqa: PLC0415

    named = (wanted or "").strip()
    if url and is_onion_url(url):
        if named in ("", "server", "any", "auto") or is_tor_device(cfg, named):
            return _tor_browser(cfg)
        raise CommandError(
            f"{named} cannot open .onion pages; only Pawn's Tor browser can "
            f"(leave --device out, or use --device {tor_name(cfg)})."
        )
    choice = named or str(cfg.browse.default_device or "server")
    if choice == tor_name(cfg):
        return _tor_browser(cfg)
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
            if tool in (r.capabilities or [])
            and _fresh(r, fresh_s, now)
            and r.platform != TOR_PLATFORM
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


#: Tab numbers up to this are read as "the Nth tab I opened", never as an id.
_MAX_ORDINAL = 50


def _turn_key(conversation: str) -> str:
    """Conversation plus run id, or "" outside an agent turn.

    The run id is process-wide in the server, so on its own it could name
    another chat's turn; the conversation is fixed on the tool.
    """
    from pawn_agent.core.turn_guard import parent_run_id  # noqa: PLC0415

    run_id = parent_run_id()
    return f"{conversation}|{run_id}" if run_id else ""


def remember_open(cfg: Any, view: dict[str, Any], conversation: str = "") -> None:
    """Note on a finished ``open`` command which turn opened the tab."""
    from pawn_agent.utils.db import DeviceCommand  # noqa: PLC0415

    turn = _turn_key(conversation)
    if not turn or view.get("status") != "ok" or not view.get("id"):
        return
    try:
        with _get_session(cfg.db_dsn) as db:
            row = db.get(DeviceCommand, view["id"])
            if row is not None:
                row.result = {**(row.result or {}), "turn": turn}
    except Exception:  # noqa: BLE001 — only the shorthand needs it; ids still work
        return


def resolve_tab(cfg: Any, tab: str | None, conversation: str = "") -> str:
    """The real tab id behind ``--tab``.

    A model that writes open, read and close in one step cannot know the id
    yet, so it leaves ``--tab`` out, or writes ``last``, ``1`` or ``2``. Those
    mean the latest / Nth tab this turn opened. Anything else, and any number
    that is a known tab id, is returned unchanged.
    """
    from pawn_agent.utils.db import DeviceCommand  # noqa: PLC0415

    wanted = str(tab or "").strip()
    latest = wanted.lower() in ("", "last")
    if not latest and not (wanted.isdigit() and int(wanted) <= _MAX_ORDINAL):
        return wanted
    turn = _turn_key(conversation)
    if not turn or (not latest and device_for_tab(cfg, wanted)):
        return wanted
    opened: list[str] = []
    closed: set[str] = set()
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=2)
    try:
        with _get_session(cfg.db_dsn) as db:
            rows = db.scalars(
                select(DeviceCommand)
                .where(
                    DeviceCommand.tool.in_(BROWSE_TOOLS),
                    DeviceCommand.status == "ok",
                    DeviceCommand.created_at >= since,
                )
                .order_by(DeviceCommand.created_at)
            ).all()
            for row in rows:
                result = row.result or {}
                found = str(result.get("tab") or "")
                if result.get("op") == "open" and result.get("turn") == turn and found:
                    opened.append(found)
                elif result.get("op") == "close":
                    closed.add(found)
    except Exception:  # noqa: BLE001 — the browser then reports the unknown tab
        return wanted
    still_open = [t for t in opened if t not in closed]
    if latest:
        return still_open[-1] if still_open else ""
    index = max(int(wanted), 1) - 1
    if index < len(opened) and opened[index] not in closed:
        return opened[index]
    # "--tab 1" again after tab 1 was closed: the one tab left is the one meant.
    return still_open[0] if len(still_open) == 1 else wanted


def pick_browser(cfg: Any, wanted: str, tool: str, tab: str | None = None, url: str = "") -> str:
    """:func:`resolve_browser`, but a tab's own browser wins when no device was given."""
    if tab and not (wanted or "").strip():
        owner = device_for_tab(cfg, tab)
        if owner:
            return owner
    return resolve_browser(cfg, wanted, tool, url)


def browser_line(cfg: Any, view: dict[str, Any], tool: str) -> str:
    """'Browser: …' for an open result, naming other browsers that are online."""
    name = str(view.get("device") or "")
    server_name = str(cfg.browse.server.device_name or "server")
    if name == tor_name(cfg):
        return f"Browser: {name} (Pawn's Tor browser on the server; slower than the clear web)"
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
