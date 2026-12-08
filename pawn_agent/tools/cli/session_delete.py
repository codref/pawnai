"""session_delete — move one diarization session to the trash (or purge it)."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.delete_session import delete_session_impl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="session_delete",
        description=(
            "Move one diarization session to the trash (hidden everywhere, "
            "restorable for sessions.trash_days, then deleted for good). "
            "--permanent deletes it now: transcript, analyses, items, vault "
            "transcript note and audio. "
            "Requires --confirm to exactly match --session-id. "
            "Ask the user to confirm the exact session name in chat first. "
            "Never invent session ids."
        ),
    )
    parser.add_argument(
        "--session-id",
        required=True,
        help="Diarization session identifier to delete",
    )
    parser.add_argument(
        "--confirm",
        required=True,
        help="Must exactly equal --session-id (confirmation gate)",
    )
    parser.add_argument(
        "--permanent",
        action="store_true",
        help="Delete for good now instead of moving to the trash",
    )
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        cfg = load_agent_config(args.config)
        print_out(
            delete_session_impl(
                cfg,
                session_id=args.session_id,
                confirm=args.confirm,
                permanent=args.permanent,
            )
        )
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
