"""about_me — what Pawn knows about the user (show, remember, forget)."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="about_me", description="Show or change what Pawn knows about the user."
    )
    parser.add_argument("--show", action="store_true", help="Print the whole note")
    parser.add_argument("--remember", default=None, help="One lasting fact about the user")
    parser.add_argument("--quote", default=None, help="The user's own words that say it")
    parser.add_argument("--section", default="", help="Section of the note")
    parser.add_argument("--forget", default=None, help="The fact to remove")
    parser.add_argument("--conversation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    from pawn_agent.core import about_me, turn_guard  # noqa: PLC0415

    try:
        cfg = load_agent_config(args.config)
        if args.remember or args.forget:
            refusal = turn_guard.refuse_memory_write(cfg, args.conversation)
            if refusal:
                return fail(refusal)
        origin = {
            "source": "tool",
            "conversation": args.conversation or None,
            "run_id": turn_guard.parent_run_id() or None,
        }
        if args.forget:
            gone = about_me.forget(cfg, args.forget, **origin)
            print_out(f"Forgotten: {gone[0]['old_text']}" if gone else "Nothing changed.")
            return 0
        if args.remember:
            words = turn_guard.user_words(cfg, args.conversation)
            if not turn_guard.said(args.quote or "", words):
                return fail(
                    "--quote must be copied word for word from the user's recent messages; "
                    "only what they said about themselves can be saved"
                )
            op = {
                "op": "add",
                "text": args.remember,
                "section": args.section,
                "quote": args.quote,
            }
            done = about_me.apply_ops(cfg, [op], **origin)
            print_out(
                f"Remembered: {done[0]['text']}"
                if done
                else "Not saved: already there, or the user removed it before."
            )
            return 0
        print_out(about_me.read_note(cfg) or "Nothing is known about the user yet.")
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
