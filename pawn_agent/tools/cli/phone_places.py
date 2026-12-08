"""phone_places — parking spots, named places and movement from the phone's sensor recording."""

from __future__ import annotations

import argparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out
from pawn_agent.tools.phone_impl import phone_places_impl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="phone_places",
        description="Parking spots, named places and movement the phone shared, with a map block.",
    )
    parser.add_argument("--kind", default="all", help="all, parking, place or trace (default: all)")
    parser.add_argument("--since", default="", help="24h, 7d, 30m or an ISO date (default 24h; 30d for parking/place)")
    parser.add_argument("--until", default="", help="End of the range: 2h (ago) or an ISO date (default: now)")
    parser.add_argument("--label", default="", help="Named place to look for (with --kind place)")
    parser.add_argument("--device", default="", help="Device name or id (default: the phone that shares places)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_agent_config(args.config)
        print_out(
            phone_places_impl(
                cfg, kind=args.kind, since=args.since, until=args.until, label=args.label, device=args.device
            )
        )
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
