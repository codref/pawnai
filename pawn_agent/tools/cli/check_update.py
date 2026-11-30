"""check_update — add, tick, move, drop or reopen a Day checklist check."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.day_plan_impl import check_update_impl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_update",
        description=(
            "Day checklist checks (planner_day '## Checks'). "
            "--add TEXT [--date] creates one; --id X --action done|move|drop|reopen "
            "changes one (move/reopen take --date, default next working day; "
            "drop mutes it)."
        ),
    )
    parser.add_argument("--id", default="", help="Check short_id (from planner_day)")
    parser.add_argument("--action", default="", help="done | move | drop | reopen")
    parser.add_argument("--date", default="", help="YYYY-MM-DD for --add / move / reopen")
    parser.add_argument("--add", default="", help="Text of a new check")
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    try:
        cfg = load_agent_config(args.config)
        out = check_update_impl(
            cfg,
            item_id=args.id.strip(),
            action=args.action,
            date=args.date or None,
            add=args.add,
        )
        if out.startswith("Error:"):
            return fail(out[len("Error:") :].strip())
        print_out(out)
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
