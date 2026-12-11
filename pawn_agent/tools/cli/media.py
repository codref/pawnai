"""media — play library audio on the user's voice assistant (docs/LIBRARY.md).

Subcommands:

* ``play``: resolve what to play (``--latest``, ``--collection``, ``--id``,
  ``--query``, ``--shelf``, or nothing = resume / Listen queue) and queue it
  on the assistant. Articles without audio are narrated and join the queue
  when ready. Prints the one sentence to say back.
* ``find``: the same resolution without playing: what would play, so the
  model can offer a short choice first.
* ``control``: pause | resume | stop | next | prev | seek.
* ``now``: what the assistant is playing.

The device: ``--device`` (id, name or ``auto``); in a voice chat the
conversation key ``voice:{device_id}:…`` (fixed via ``--conversation``)
picks the assistant the user is talking to.
"""

from __future__ import annotations

import argparse
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def device_for(device: str, conversation: str) -> str:
    """Explicit ``--device`` first, then the voice conversation's device, else auto."""
    if device:
        return device
    if conversation.startswith("voice:"):
        parts = conversation.split(":")
        if len(parts) >= 3 and parts[1]:
            return parts[1]
    return "auto"


def _target(args: argparse.Namespace) -> dict[str, Any]:
    target: dict[str, Any] = {}
    if args.id:
        target["item_id"] = args.id
    elif args.collection:
        target["collection"] = args.collection
    elif args.query:
        target["query"] = args.query
    elif args.latest:
        target["latest"] = True
    elif args.shelf:
        target["shelf"] = args.shelf
    if args.kind:
        target["kind"] = args.kind
    if args.shuffle:
        target["shuffle"] = True
    if args.limit:
        target["limit"] = args.limit
    return target


def _choices(result: dict[str, Any]) -> str:
    lines = []
    for n, item in enumerate(result.get("items") or [], 1):
        mins = f", {round((item.get('seconds') or 0) / 60)} min" if item.get("seconds") else ""
        audio = "" if item["audio"] else ", not narrated yet"
        col = f", in {item['collection']}" if item.get("collection") else ""
        lines.append(f"{n}. [{item['id']}] {item['title']} ({item['kind']}{col}{mins}{audio})")
    return "\n".join(lines)


def play(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import media  # noqa: PLC0415

    device = device_for(args.device, args.conversation)
    info = media.now_playing(cfg, device)
    result = media.resolve(
        cfg, _target(args), device_id=info["device_id"], lang=args.lang, narrate=True
    )
    if result["queue"]:
        media.queue_play(
            cfg,
            result["queue"],
            device=info["device_id"],
            mode="append" if args.append else "replace",
        )
    out = [f"Say: {result['say']}"]
    if result["queue"]:
        out.append(f"Queued {len(result['queue'])} on {info['device']}.")
    if len(result.get("items") or []) > 1:
        out.append("Matched:\n" + _choices(result))
    return "\n".join(out)


def find(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import media  # noqa: PLC0415

    result = media.resolve(cfg, _target(args), lang=args.lang, narrate=False)
    if not result["items"]:
        return f"Nothing playable for {result['what']!r}."
    return f"{len(result['items'])} match(es) for {result['what']!r}:\n" + _choices(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="media", description="Library playback on assistants.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("play", "find"):
        p = sub.add_parser(name)
        p.add_argument("--id", default="")
        p.add_argument("--collection", default="")
        p.add_argument("--query", default="")
        p.add_argument("--latest", action="store_true")
        p.add_argument("--shelf", default="", choices=["", "listen", "music", "podcasts", "unread", "all"])
        p.add_argument("--kind", default="", choices=["", "article", "audio"])
        p.add_argument("--shuffle", action="store_true")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--lang", default="en")
        p.add_argument("--append", action="store_true", help="Add to the queue, keep playing")
        p.add_argument("--device", default="")
        p.add_argument("--conversation", default="")
    p_ctl = sub.add_parser("control")
    p_ctl.add_argument(
        "--op", required=True, choices=["pause", "resume", "stop", "next", "prev", "seek"]
    )
    p_ctl.add_argument("--seconds", default="", help="seek: absolute, or +N / -N")
    p_ctl.add_argument("--device", default="")
    p_ctl.add_argument("--conversation", default="")
    p_now = sub.add_parser("now")
    p_now.add_argument("--device", default="")
    p_now.add_argument("--conversation", default="")
    args = parser.parse_args(argv)
    try:
        from pawn_server.core import media  # noqa: PLC0415

        cfg = load_agent_config(args.config)
        if args.cmd == "play":
            print_out(play(cfg, args))
        elif args.cmd == "find":
            print_out(find(cfg, args))
        elif args.cmd == "control":
            device = device_for(args.device, args.conversation)
            name = media.control(cfg, args.op, seconds=args.seconds, device=device)
            print_out(f"Sent {args.op} to {name}.")
        else:
            info = media.now_playing(cfg, device_for(args.device, args.conversation))
            print_out(media.describe_state(info))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
