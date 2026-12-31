"""annotations_search — passages the user marked and what they wrote beside them.

Covers notes made on the e-reader (docs/READER.md), in the portal's reader and
with the browser companion.
"""

from __future__ import annotations

import argparse
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _line(note: dict[str, Any]) -> str:
    out = f"- [{note['id']}] {(note['created_at'] or '')[:10]} · {note['title'] or note['url']}"
    if note.get("where"):
        out += f", {note['where']}"
    out += f"\n  {note['url']}"
    if note["quote"]:
        quote = " ".join(note["quote"].split())
        out += f"\n  Marked: “{quote[:500]}”"
    if note["body_md"]:
        out += f"\n  The user wrote: {' '.join(note['body_md'].split())[:800]}"
    return out


def run(cfg: Any, query: str, *, limit: int) -> str:
    from pawn_server.core import annotation_flow  # noqa: PLC0415

    notes = annotation_flow.search(cfg, query, limit=limit)
    if not notes:
        return f"No annotations match {query!r}." if query else "No annotations yet."
    return f"{len(notes)} annotation(s):\n" + "\n".join(_line(n) for n in notes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="annotations_search", description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--query", default="", help="words or topic; empty lists the newest")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        cfg = load_agent_config(args.config)
        print_out(run(cfg, args.query, limit=max(1, min(50, args.limit))))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
