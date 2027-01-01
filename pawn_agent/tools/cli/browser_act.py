"""browser_act — click, fill, type or scroll in a browser tab (docs/BROWSE.md).

Acts on a tab opened with ``browser_open --interactive`` (read-only tabs
refuse input). Sends one ``browse_act`` device command and prints the page
outline afterwards, so the next step can use its refs (``e12``).
"""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out

#: (flag, op, what the flag's value becomes)
_ACTIONS = (
    ("click", "click", "target"),
    ("fill", "fill", "target"),
    ("type", "type", "text"),
    ("press", "press", "key"),
    ("select", "select", "target"),
    ("scroll", "scroll", "to"),
    ("goto", "goto", "url"),
)


def build_args(ns: argparse.Namespace) -> dict:
    """Turn the CLI flags into ``browse_act`` args (one action per call)."""
    chosen = [(op, field, getattr(ns, flag)) for flag, op, field in _ACTIONS if getattr(ns, flag)]
    if ns.back:
        chosen.append(("back", "", None))
    if ns.wait_text or ns.wait_ms:
        chosen.append(("wait", "", None))
    if len(chosen) != 1:
        raise ValueError(
            "give exactly one action: --click, --fill, --type, --press, --select, "
            "--scroll, --goto, --back or --wait-text/--wait-ms"
        )
    op, field, value = chosen[0]
    out: dict = {"op": op, "tab": ns.tab, "after": ns.after}
    if field:
        out[field] = value
    if op in ("fill", "select"):
        if ns.value is None:
            raise ValueError(f"--{op} needs --value")
        out["value"] = ns.value
    if op in ("type", "press") and ns.target:
        out["target"] = ns.target
    if op in ("fill", "type") and ns.submit:
        out["submit"] = True
    if op == "wait":
        if ns.wait_text:
            out["text"] = ns.wait_text
        if ns.wait_ms:
            out["ms"] = ns.wait_ms
    if ns.max_chars:
        out["max_chars"] = ns.max_chars
    return out


def main(argv: list[str] | None = None) -> int:
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.routing import (  # noqa: PLC0415
        command_timeout_s,
        pick_browser,
        resolve_tab,
    )

    parser = argparse.ArgumentParser(prog="browser_act", description="Act in a browser tab.")
    parser.add_argument(
        "--tab",
        default=None,
        help="Tab id from browser_open --interactive; default: the last tab this turn opened",
    )
    parser.add_argument("--click", default=None, help="Click this ref (e12) or selector")
    parser.add_argument("--fill", default=None, help="Replace the value of this field (ref)")
    parser.add_argument("--type", default=None, help="Type this text key by key")
    parser.add_argument("--press", default=None, help="Press a key: Enter, Escape, PageDown…")
    parser.add_argument("--select", default=None, help="Pick an option in this <select> (ref)")
    parser.add_argument("--scroll", default=None, choices=["up", "down", "top", "bottom"])
    parser.add_argument("--goto", default=None, help="Load this URL in the tab")
    parser.add_argument("--back", action="store_true", help="Go back one page")
    parser.add_argument("--wait-text", default=None, help="Wait until this text appears")
    parser.add_argument("--wait-ms", type=int, default=None, help="Wait this long (max 15000)")
    parser.add_argument("--value", default=None, help="Value for --fill / --select")
    parser.add_argument("--target", default=None, help="Field for --type / --press")
    parser.add_argument("--submit", action="store_true", help="Press Enter after --fill/--type")
    parser.add_argument("--after", default="snapshot", choices=["snapshot", "text", "none"])
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument(
        "--device", default=None, help="Normally omitted: the tab's own browser is used"
    )
    parser.add_argument("--conversation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=None)
    ns = parser.parse_args(argv)
    try:
        tool_args = build_args(ns)
    except ValueError as exc:
        return fail(str(exc))
    try:
        cfg = load_agent_config(ns.config)
        tool_args["tab"] = resolve_tab(cfg, ns.tab, ns.conversation)
        if not tool_args["tab"]:
            return fail("browser_act needs --tab")
        device = pick_browser(cfg, ns.device or "", "browse_act", tool_args.get("tab"))
        view = device_commands.run_command(
            cfg.db_dsn,
            "browse_act",
            tool_args,
            device=device,
            timeout_s=command_timeout_s(cfg, device),
            fresh_s=float(cfg.devices.presence_fresh_s),
        )
        print_out(device_commands.describe(view))
        return 0 if view["status"] == "ok" else 1
    except device_commands.CommandError as exc:
        return fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
