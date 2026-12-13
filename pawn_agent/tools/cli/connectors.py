"""Site connector CliTools (docs/CONNECTORS.md).

The first positional argument picks the tool:

- ``copilot_ask`` (ask): one question to Microsoft 365 Copilot in the user's
  browser. Follow-ups in the same Pawn chat continue its Copilot thread;
  ``--new-chat`` starts a fresh one.
- ``outlook_calendar`` (calendar): read the Outlook calendar now and print it
  (writes nothing).
- ``calendar_sync`` (sync): mirror the Outlook calendar into the Day view's
  event notes and print what changed.
- ``connectors_status`` (status): which browser lends connectors and whether
  Outlook / Copilot are signed in there.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _ask(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core.connectors import copilot  # noqa: PLC0415

    text = ns.text or ""
    if ns.text_file:
        from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415

        text = read_content_file(ns.text_file)
    text = text.strip()
    if not text:
        return fail("copilot_ask needs --text '…' (or --text-file @q)")
    result = copilot.ask(
        cfg,
        text,
        conversation=ns.conversation or "",
        new_chat=bool(ns.new_chat),
        device=ns.device or "",
    )
    print_out(copilot.describe_answer(result))
    return 0


def _days(cfg: Any, ns: argparse.Namespace) -> tuple[str, str]:
    from pawn_server.core import planner  # noqa: PLC0415

    start = ns.date_from or planner._today(cfg)
    try:
        start_d = date.fromisoformat(start)
        end_d = (
            date.fromisoformat(ns.date_to)
            if ns.date_to
            else start_d + timedelta(days=max(1, int(ns.days or 1)) - 1)
        )
    except ValueError as exc:
        raise ValueError("--from / --to must be YYYY-MM-DD") from exc
    return start_d.isoformat(), end_d.isoformat()


def _calendar(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core.connectors import calendar_sync  # noqa: PLC0415

    start, end = _days(cfg, ns)
    print_out(
        calendar_sync.read_agenda(cfg, start, end, details=bool(ns.details), device=ns.device or "")
    )
    return 0


def _sync(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core.connectors import calendar_sync  # noqa: PLC0415

    # --from / --to pick the window (e.g. tomorrow only); without them the
    # window starts today and spans --days (default connectors.outlook.sync_days).
    days = int(ns.days) if ns.days else None
    start = ""
    if ns.date_from or ns.date_to:
        start, end = _days(cfg, ns)
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
        if days < 1:
            raise ValueError("--to is before --from")
    report = calendar_sync.sync(
        cfg,
        days=days,
        today=start,
        detail_days=int(ns.detail_days) if ns.detail_days is not None else None,
        device=ns.device or "",
    )
    print_out(calendar_sync.describe_sync(report))
    return 0 if not report["errors"] else 1


def _status(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import connectors  # noqa: PLC0415

    device = connectors.pick_device(cfg, ns.device or "")
    lines = [f"Connectors run in browser device {device}."]
    for name in ("outlook", "copilot"):
        try:
            view = connectors.call(cfg, name, "health", {}, device=device, timeout_s=40)
            health = connectors.result_or_raise(view)
        except connectors.ConnectorError as exc:
            lines.append(f"- {name}: error: {exc}")
            continue
        state = "signed in" if health.get("signed_in") else "NOT signed in"
        extra = ", ".join(
            f"{k}: {v}"
            for k, v in health.items()
            if k not in ("signed_in",) and v not in ("", None)
        )
        lines.append(f"- {name}: {state}" + (f" ({extra})" if extra else ""))
    print_out("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="connectors", description=__doc__)
    parser.add_argument("command", choices=["ask", "calendar", "sync", "status"])
    parser.add_argument("--text", default="", help="ask: the question for Copilot")
    parser.add_argument("--text-file", default="", help="ask: read the question from a file")
    parser.add_argument("--new-chat", action="store_true", help="ask: start a fresh Copilot thread")
    parser.add_argument(
        "--from", dest="date_from", default="", help="calendar/sync: first day (default today)"
    )
    parser.add_argument("--to", dest="date_to", default="", help="calendar/sync: last day")
    parser.add_argument(
        "--days", default="", help="calendar/sync: number of days from --from/today"
    )
    parser.add_argument("--details", action="store_true", help="calendar: attendees + join links")
    parser.add_argument("--detail-days", default=None, help="sync: days that get attendees")
    parser.add_argument("--device", default="", help="browser device name (default: auto)")
    parser.add_argument("--conversation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=None)
    ns = parser.parse_args(argv)
    from pawn_server.core.connectors import ConnectorError  # noqa: PLC0415

    try:
        cfg = load_agent_config(ns.config)
        handler = {"ask": _ask, "calendar": _calendar, "sync": _sync, "status": _status}
        return handler[ns.command](cfg, ns)
    except ConnectorError as exc:
        return fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
