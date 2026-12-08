"""session_rename — set the display title of one diarization session."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.delete_session import rename_session_impl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="session_rename",
        description=(
            "Set the display title of one diarization session (the id never "
            "changes). An empty --title restores the automatic analysis title."
        ),
    )
    parser.add_argument("--session-id", required=True, help="Diarization session identifier")
    parser.add_argument("--title", required=True, help="New title ('' resets to automatic)")
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        cfg = load_agent_config(args.config)
        print_out(rename_session_impl(cfg, args.session_id, args.title))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
