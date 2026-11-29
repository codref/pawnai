"""note_drop — drop one short text onto the Pawn timeline."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.drops_impl import SOURCES, ingest_drop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="note_drop",
        description="Save a quick drop (a thought, comment or reminder) to Pawn memory.",
    )
    parser.add_argument("--text", required=True, help="The text to drop (kept unchanged)")
    parser.add_argument("--source", default="chat", choices=SOURCES, help="Where it came from")
    parser.add_argument("--device", default=None, help="Assistant device id, if any")
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Also run task/decision extraction on this drop",
    )
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        cfg = load_agent_config(args.config)
        receipt = ingest_drop(
            cfg, args.text, source=args.source, device=args.device, extract=args.extract
        )
        verb = "Already dropped at" if receipt["duplicate"] else "Dropped"
        print_out(f"{verb} {receipt['note_key']}")
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
