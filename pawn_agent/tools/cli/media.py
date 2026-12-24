"""media — play library audio in the portal or on a voice assistant (docs/LIBRARY.md).

Subcommands:

* ``play``: resolve what to play (``--latest``, ``--collection``, ``--id``,
  ``--playlist``, ``--query``, ``--shelf``, or nothing = continue what was
  playing) and queue it. Articles without audio are narrated and join the queue
  when ready. Prints the one sentence to say back.
* ``find``: the same resolution without playing: what would play, so the
  model can offer a short choice first.
* ``control``: pause | resume | stop | next | prev | seek.
* ``now``: what is playing, where, and what comes next.

Where it plays: ``--device`` (``portal``, an id, a name or ``auto``); in a
voice chat the conversation key ``voice:{device_id}:…`` (fixed via
``--conversation``) picks the assistant the user is talking to; otherwise the
portal when one is open (docs/LIBRARY.md#player).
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


def route(cfg: Any, device: str, conversation: str) -> tuple[str, Any]:
    """``("portal", {id, name})`` or ``("device", id_or_name)``."""
    from pawn_server.core import player  # noqa: PLC0415

    picked = device_for(device, conversation)
    if picked.lower() != "auto" and picked.lower() != "portal":
        return "device", picked
    try:
        if picked == "auto" and player.holder_device(cfg):
            return "device", player.holder_device(cfg)
        portal = player.active_portal(cfg)
    except Exception:  # noqa: BLE001 — no shared queue: assistants still work
        portal = None
    if portal:
        return "portal", portal
    if picked.lower() == "portal":
        raise ValueError("No portal is open. Name a device, or open the portal first.")
    return "device", "auto"


def _target(args: argparse.Namespace) -> dict[str, Any]:
    target: dict[str, Any] = {}
    if args.id:
        target["item_id"] = args.id
    elif getattr(args, "playlist", ""):
        target["playlist"] = args.playlist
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


def _play_portal(cfg: Any, args: argparse.Namespace, portal: dict[str, str]) -> str:
    from pawn_server.core import media, player  # noqa: PLC0415

    target = _target(args)
    queue = player.state(cfg)
    if not (set(target) - {"kind", "shuffle", "limit"}) and queue["entries"]:
        player.control(cfg, "play", by="agent")
        player.claim(cfg, portal["id"], portal["name"], by="agent")
        title = queue["entries"][max(0, queue["index"])]["title"]
        return f"Say: Resuming {title}.\nPlaying in the portal ({portal['name']})."
    result = media.resolve(cfg, target, lang=args.lang, narrate=False)
    for pending in result["pending"]:
        media.request_narration(cfg, pending["item_id"], device_id="portal", lang=args.lang)
    ids = [q["item_id"] for q in result["queue"]]
    out = [f"Say: {result['say']}"]
    if ids:
        player.edit(
            cfg, "add" if args.append else "replace", item_ids=ids, play=not args.append, by="agent"
        )
        if not args.append:
            player.claim(cfg, portal["id"], portal["name"], by="agent")
        verb = "Added" if args.append else "Playing"
        out.append(f"{verb} {len(ids)} in the portal ({portal['name']}).")
    if len(result.get("items") or []) > 1:
        out.append("Matched:\n" + _choices(result))
    return "\n".join(out)


def play(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import media  # noqa: PLC0415

    kind, where = route(cfg, args.device, args.conversation)
    if kind == "portal":
        return _play_portal(cfg, args, where)
    info = media.now_playing(cfg, where)
    result = media.resolve(
        cfg,
        _target(args),
        device_id=info["device_id"],
        lang=args.lang,
        narrate=True,
        append=args.append,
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
    from pawn_server.core import media, playlists  # noqa: PLC0415

    result = media.resolve(cfg, _target(args), lang=args.lang, narrate=False)
    out = []
    wanted = getattr(args, "playlist", "") or args.collection or args.query
    listed = playlists.match(cfg, wanted) if wanted else None
    if listed:
        out.append(
            f"Playlist: {listed['name']} ({listed['count']} tracks); play it with --playlist."
        )
    if result["items"]:
        out.append(f"{len(result['items'])} match(es) for {result['what']!r}:\n" + _choices(result))
    return "\n".join(out) or f"Nothing playable for {result['what']!r}."


def control(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import media, player  # noqa: PLC0415

    kind, where = route(cfg, args.device, args.conversation)
    if kind == "portal":
        op = "play" if args.op == "resume" else args.op
        player.control(cfg, op, seconds=args.seconds, by="agent")
        return f"Sent {args.op} to the portal ({where['name']})."
    name = media.control(cfg, args.op, seconds=args.seconds, device=where)
    return f"Sent {args.op} to {name}."


def now(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import media, player  # noqa: PLC0415

    picked = device_for(args.device, args.conversation)
    queue: dict[str, Any] = {}
    try:
        queue = player.state(cfg)
    except Exception:  # noqa: BLE001
        pass
    if picked in ("auto", "portal") and queue.get("entries"):
        at = max(0, queue["index"])
        entry = queue["entries"][at]
        holder = queue.get("holder") or {}
        pos = int(queue["position_s"])
        lines = [
            f"{holder.get('name') or 'Nobody'}: {queue['state']} — {entry['title']}"
            f" [{entry['item_id']}] at {pos // 60}:{pos % 60:02d}"
            f" (track {at + 1} of {len(queue['entries'])})"
        ]
        upcoming = [e["title"] for e in queue["entries"][at + 1 : at + 4]]
        if upcoming:
            lines.append("Next: " + ", ".join(upcoming))
        return "\n".join(lines)
    return media.describe_state(media.now_playing(cfg, "auto" if picked == "portal" else picked))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="media", description="Library playback on assistants.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("play", "find"):
        p = sub.add_parser(name)
        p.add_argument("--id", default="")
        p.add_argument("--playlist", default="")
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
            print_out(control(cfg, args))
        else:
            print_out(now(cfg, args))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
