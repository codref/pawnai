"""web_history — the user's browsing history (Trail, docs/BROWSER_COMPANION.md#trail).

Subcommands:

* ``search``: pages the user visited, by words in title / URL / text and by
  meaning over the text of pages they stayed on; filters by date and domain;
* ``show``: one page with its visits and the readable text Pawn kept.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _day(value: str, *, end: bool = False) -> Optional[datetime]:
    """YYYY-MM-DD (whole day, UTC) or a full ISO timestamp."""
    if not value:
        return None
    from pawn_server.core.web_trail import parse_time  # noqa: PLC0415

    if len(value) == 10:
        start = datetime.fromisoformat(value)
        return start + timedelta(days=1) if end else start
    got = parse_time(value)
    if got is None:
        raise ValueError(f"not a date: {value!r} (use YYYY-MM-DD)")
    return got


def _when(iso: Optional[str]) -> str:
    return (iso or "")[:16].replace("T", " ")


def _minutes(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    return f"{round(seconds / 60)} min"


def _line(page: dict[str, Any]) -> str:
    bits = [
        f"[{page['id']}] {page['title']}",
        page["domain"],
        f"last {_when(page.get('last_seen'))}",
        f"{page['visit_count']} visit(s), {_minutes(page['dwell_total_s'])} in front",
    ]
    out = "- " + " · ".join(b for b in bits if b) + f"\n  {page['open_url']}"
    if page.get("snippet"):
        out += f"\n  {page['snippet']}"
    return out


def search(
    cfg: Any, query: str, *, since: str, until: str, domain: str, limit: int
) -> str:
    from pawn_server.core import web_trail  # noqa: PLC0415

    pages = web_trail.search(
        cfg,
        query,
        date_from=_day(since),
        date_to=_day(until, end=True),
        domain=domain,
        limit=limit,
    )
    if not pages:
        return f"No visited pages match {query!r}."
    return f"{len(pages)} visited page(s), best first:\n" + "\n".join(_line(p) for p in pages)


def show(cfg: Any, page_id: str, url: str, *, max_chars: int) -> str:
    from pawn_server.core import web_trail  # noqa: PLC0415

    page = web_trail.get_page(cfg, page_id, url=url)
    parts = [_line(page), f"First seen {_when(page.get('first_seen'))}"]
    if page["visits"]:
        parts.append(
            "Visits:\n"
            + "\n".join(
                f"- {_when(v['visited_at'])} · {_minutes(v['dwell_s'])}"
                + (f" · from {v['referrer']}" if v.get("referrer") else "")
                for v in page["visits"][:10]
            )
        )
    text = page.get("text") or ""
    if text:
        parts.append(
            "Page text (as read when the user stayed on it):\n"
            + text[:max_chars]
            + ("\n[… cut; pass --max-chars for more]" if len(text) > max_chars else "")
        )
    else:
        parts.append("No text kept for this page (the user did not stay on it long enough).")
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="web_history", description="The user's browsing history.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_search = sub.add_parser("search", help="Find pages the user visited")
    p_search.add_argument("--query", default="")
    p_search.add_argument("--since", default="", help="YYYY-MM-DD")
    p_search.add_argument("--until", default="", help="YYYY-MM-DD (inclusive)")
    p_search.add_argument("--domain", default="")
    p_search.add_argument("--limit", type=int, default=10)
    p_show = sub.add_parser("show", help="One visited page with its text")
    p_show.add_argument("--id", default="")
    p_show.add_argument("--url", default="")
    p_show.add_argument("--max-chars", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        cfg = load_agent_config(args.config)
        if args.cmd == "search":
            print_out(
                search(
                    cfg,
                    args.query,
                    since=args.since,
                    until=args.until,
                    domain=args.domain,
                    limit=max(1, min(50, args.limit)),
                )
            )
        else:
            if not args.id and not args.url:
                return fail("pass --id ID (from web_history_search) or --url URL")
            print_out(show(cfg, args.id, args.url, max_chars=max(500, args.max_chars)))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
