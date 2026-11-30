"""task_commit — turn a coworker item into a tracked commitment or decision."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="task_commit",
        description=(
            "Create a tracked task from a coworker item: an emergence subject linked "
            "to the item's evidence, milestone checks on the Day tab, item status task."
        ),
    )
    parser.add_argument("--item", required=True, help="Item id or short_id")
    parser.add_argument("--title", required=True, help="Imperative title, <= 10 words")
    parser.add_argument("--outcome", default="", help="The outcome wanted")
    parser.add_argument("--owner", default="", help="Who owns it")
    parser.add_argument("--due", default="", help="By when (free text or YYYY-MM-DD)")
    parser.add_argument("--done-when", default="", help="What 'done' looks like")
    parser.add_argument("--kind", default="", help="commitment | decision (default from the item)")
    parser.add_argument(
        "--milestone",
        action="append",
        default=[],
        help="YYYY-MM-DD:text — a Day check (repeatable)",
    )
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    milestones: list[tuple[str, str]] = []
    for raw in args.milestone:
        day, _, text = raw.partition(":")
        day = day.strip()
        if len(day) != 10 or day[4] != "-" or day[7] != "-":
            return fail(f"--milestone must be YYYY-MM-DD:text, got {raw!r}")
        milestones.append((day, text.strip()))
    try:
        from pawn_agent.core.coworker.tasks import commit_task  # noqa: PLC0415

        cfg = load_agent_config(args.config)
        out = commit_task(
            cfg,
            args.item.strip(),
            title=args.title,
            outcome=args.outcome,
            owner=args.owner,
            due=args.due,
            done_when=args.done_when,
            kind=args.kind.strip(),
            milestones=milestones,
        )
        subject = out["subject"]
        days = ", ".join(str((c.get("payload") or {}).get("check_day")) for c in out["checks"])
        print_out(
            f"Tracked {subject['kind']} “{subject['title']}” (subject {subject['id']})"
            + (f"; checks on {days}" if days else "")
            + "."
        )
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
