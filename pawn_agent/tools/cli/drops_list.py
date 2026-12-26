"""drops_list — read the user's drops (quick notes and reminders)."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _fmt(d: dict, tz: object) -> str:
    when = ""
    if d.get("captured_at"):
        when = datetime.fromisoformat(d["captured_at"]).astimezone(tz).strftime("%Y-%m-%d %H:%M")
    line = f"- {when} `{d['id'][:8]}`"
    if d.get("title"):
        line += f" [{d['title']}]"
    line += f": {' '.join((d.get('text') or '').split())[:400]}"
    if d.get("remind_at"):
        due = datetime.fromisoformat(d["remind_at"]).astimezone(tz).strftime("%Y-%m-%d %H:%M")
        line += f" — reminder {due} ({d.get('remind_state') or 'off'})"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drops_list",
        description="List the user's drops: quick notes and reminders from voice, chat, portal.",
    )
    parser.add_argument("--since", default="", help="First day YYYY-MM-DD (default: 7 days ago)")
    parser.add_argument("--days", type=int, default=0, help="How many days from --since (max 31)")
    parser.add_argument("--query", default="", help="Only drops whose text or title contains this")
    parser.add_argument(
        "--reminders",
        action="store_true",
        help="Only reminders: every pending or failed one (any day) and those fired in the last day",
    )
    parser.add_argument("--thread", default="", help="Only drops in this thread (id or title)")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        from pawn_agent.tools.drops_impl import _tz  # noqa: PLC0415
        from pawn_core import vault_config  # noqa: PLC0415
        from pawn_server.core.drops import list_timeline  # noqa: PLC0415

        cfg = load_agent_config(args.config)
        store = vault_config.vault_store_from_config(cfg)
        tz = _tz(cfg)
        today = datetime.now(tz).date()
        since = date.fromisoformat(args.since) if args.since else today - timedelta(days=7)
        days = args.days or max(1, (today - since).days + 1)
        data = list_timeline(
            cfg, store, day=since.isoformat(), days=min(days, 31), reminders=args.reminders
        )
        rows = data["reminders"] if args.reminders else data["drops"]
        threads = {t["id"]: t["title"] for t in data["threads"]}
        if args.thread:
            want = args.thread.lower()
            rows = [
                d
                for d in rows
                if d.get("thread_id")
                and (
                    d["thread_id"] == args.thread
                    or want in (threads.get(d["thread_id"]) or "").lower()
                )
            ]
        if args.query:
            q = args.query.lower()
            rows = [d for d in rows if q in f"{d.get('title') or ''} {d.get('text') or ''}".lower()]
        rows = rows[: max(1, args.limit)]
        if not rows:
            print_out("No drops match.")
            return 0
        scope = "Reminders" if args.reminders else f"Drops {since.isoformat()} +{days}d"
        print_out("\n".join([f"{scope}: {len(rows)}", *(_fmt(d, tz) for d in rows)]))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
