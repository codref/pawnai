"""chats_search — find what was said in earlier chats."""

from __future__ import annotations

import argparse

from pawn_agent.tools.chats_impl import chats_search_impl
from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chats_search", description="Search the messages of all chats with the user."
    )
    parser.add_argument("query", nargs="*", help="Words that must all appear")
    parser.add_argument("--query", dest="query_opt", default=None, help="Same, as a flag")
    parser.add_argument("--since", default=None, help="YYYY-MM-DD: only from this day on")
    parser.add_argument("--until", default=None, help="YYYY-MM-DD: only up to this day")
    parser.add_argument("--limit", type=int, default=10, help="Messages to show (max 30)")
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        query = args.query_opt or " ".join(args.query)
        cfg = load_agent_config(args.config)
        print_out(
            chats_search_impl(cfg, query, since=args.since, until=args.until, limit=args.limit)
        )
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
