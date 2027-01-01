"""browser_read — read web pages through a browser device (docs/BROWSE.md).

Registered as three CliTools whose argv fixes the first positional OP:
``browser_open`` (open), ``browser_read`` (text / --snapshot) and
``browser_close`` (close). Runs as a ``browse_read`` device command, by
default on Pawn's own headless server browser (``browse.default_device``).
Tabs are read-only and limited to the page's own host plus ``--allow``;
``browser_open --interactive`` instead opens a tab that accepts input
(a ``browse_act`` open) for ``browser_act``.
"""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def main(argv: list[str] | None = None) -> int:
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.routing import (  # noqa: PLC0415
        browser_line,
        command_timeout_s,
        pick_browser,
        remember_open,
        resolve_tab,
        site_url,
    )

    parser = argparse.ArgumentParser(prog="browser_read", description="Read a web page.")
    parser.add_argument("op", choices=["open", "text", "close"])
    parser.add_argument("--url", default=None, help="open: the page to open")
    parser.add_argument(
        "--site", default=None, help="open: a named onion site from the user's list"
    )
    parser.add_argument(
        "--allow", default=None, help="open: extra hosts the tab may visit (comma separated)"
    )
    parser.add_argument("--no-text", action="store_true", help="open: skip the page text")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="open: a tab that accepts clicks and typing (browser_act); returns the outline",
    )
    parser.add_argument(
        "--tab",
        default=None,
        help="text/close: tab id from browser_open; default: the last tab this turn opened",
    )
    parser.add_argument(
        "--snapshot", action="store_true", help="text: the page outline (links, buttons, refs)"
    )
    parser.add_argument("--max-chars", type=int, default=None, help="Characters to return")
    parser.add_argument(
        "--device",
        default=None,
        help="open: server (default), my-browser (the user's desktop browser), any, or a "
        "device name; .onion pages use tor by themselves; later calls go to the tab's "
        "own browser",
    )
    parser.add_argument("--conversation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_agent_config(args.config)
        op = "snapshot" if args.op == "text" and args.snapshot else args.op
        tool_args: dict = {"op": op}
        if op == "open":
            if args.site:
                args.url = site_url(cfg, args.site)
            if not args.url:
                return fail("browser_open needs --url (or --site NAME)")
            tool_args["url"] = args.url
            if args.allow:
                tool_args["allowed_origins"] = [
                    h.strip() for h in args.allow.split(",") if h.strip()
                ]
            if args.no_text:
                tool_args["text"] = False
        else:
            tab = resolve_tab(cfg, args.tab, args.conversation)
            if not tab:
                return fail(f"browser_{args.op if args.op != 'text' else 'read'} needs --tab")
            tool_args["tab"] = tab
        if args.max_chars and op != "close":
            tool_args["max_chars"] = args.max_chars
        tool = "browse_read"
        if op == "open" and args.interactive:
            tool = "browse_act"
            tool_args.pop("text", None)
            tool_args["after"] = "none" if args.no_text else "snapshot"
        device = pick_browser(
            cfg, args.device or "", tool, tool_args.get("tab"), str(tool_args.get("url") or "")
        )
        view = device_commands.run_command(
            cfg.db_dsn,
            tool,
            tool_args,
            device=device,
            timeout_s=command_timeout_s(cfg, device),
            fresh_s=float(cfg.devices.presence_fresh_s),
        )
        text = device_commands.describe(view)
        if op == "open" and view["status"] == "ok":
            remember_open(cfg, view, args.conversation)
            text = f"{browser_line(cfg, view, tool)}\n{text}"
        print_out(text)
        return 0 if view["status"] == "ok" else 1
    except device_commands.CommandError as exc:
        return fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
