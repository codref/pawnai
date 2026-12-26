"""self_write — write in the agent's own space."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.cli._content import read_content_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="self_write", description="Write in your own notes.")
    parser.add_argument("--entry", default=None, help="A short entry")
    parser.add_argument("--entry-file", default=None, help="An entry from a @note block")
    parser.add_argument("--carry", default=None, help="Replace the carried part (short)")
    parser.add_argument("--carry-file", default=None, help="Same, from a @note block")
    parser.add_argument("--conversation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    from pawn_agent.core import self_space, turn_guard  # noqa: PLC0415

    try:
        cfg = load_agent_config(args.config)
        refusal = turn_guard.refuse_memory_write(cfg, args.conversation)
        if refusal:
            return fail(refusal)
        entry = read_content_file(args.entry_file) if args.entry_file else (args.entry or "")
        carry = read_content_file(args.carry_file) if args.carry_file else args.carry
        print_out(self_space.write(cfg, entry=entry, carry=carry, by="chat"))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
