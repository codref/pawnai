"""self_read — open the agent's own space."""

from __future__ import annotations

import argparse
import re

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="self_read", description="Read your own notes.")
    parser.add_argument("--month", default=None, help="YYYY-MM: older entries of that month")
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    args = parser.parse_args(argv)

    from pawn_agent.core import self_space  # noqa: PLC0415

    try:
        cfg = load_agent_config(args.config)
        if not self_space.enabled(cfg):
            return fail("the user paused this space (Settings → Agent)")
        if args.month:
            if not re.fullmatch(r"\d{4}-\d{2}", args.month):
                return fail("--month must look like 2026-12")
            from pawn_core.vault import VaultNotFound  # noqa: PLC0415
            from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

            try:
                store = vault_store_from_config(cfg)
                print_out(store.read(self_space.archive_key(cfg, args.month)))
            except VaultNotFound:
                print_out(f"Nothing kept from {args.month}.")
            return 0
        print_out(self_space.read(cfg) or "Your space is empty.")
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
