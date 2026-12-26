"""playlists — the user's library playlists (docs/LIBRARY.md#playlists).

``list`` | ``show`` | ``create`` | ``add`` | ``remove`` | ``rename``. A
playlist is named or given by id; tracks are library item ids (from
``library_search`` or ``media_find``). Deleting a playlist is the portal's.
Playing one is ``media play --playlist``.
"""

from __future__ import annotations

import argparse
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _ids(raw: str) -> list[str]:
    return [i.strip() for i in raw.replace(" ", ",").split(",") if i.strip()]


def _find(cfg: Any, name: str) -> dict[str, Any]:
    from pawn_server.core import playlists  # noqa: PLC0415

    found = playlists.match(cfg, name)
    if found is None:
        names = ", ".join(p["name"] for p in playlists.list_playlists(cfg)) or "none yet"
        raise ValueError(f"no playlist like {name!r} (there are: {names})")
    return found


def _show(found: dict[str, Any]) -> str:
    lines = [f"{found['name']} [{found['id']}]: {found['count']} tracks"]
    for n, entry in enumerate(found["entries"], 1):
        item = entry["item"]
        artist = f" — {item['artist']}" if item.get("artist") else ""
        lines.append(f"{n}. [{item['id']}] {item['title']}{artist}")
    return "\n".join(lines)


def run(cfg: Any, args: argparse.Namespace) -> str:
    from pawn_server.core import playlists  # noqa: PLC0415

    if args.cmd == "list":
        rows = playlists.list_playlists(cfg)
        if not rows:
            return "No playlists yet."
        return "\n".join(
            f"[{r['id']}] {r['name']}: {r['count']} tracks, {round(r['seconds'] / 60)} min"
            for r in rows
        )
    if args.cmd == "create":
        made = playlists.create(cfg, args.name, item_ids=_ids(args.items))
        return "Created.\n" + _show(made)
    found = _find(cfg, args.playlist)
    if args.cmd == "show":
        return _show(playlists.get(cfg, found["id"]))
    if args.cmd == "add":
        return "Added.\n" + _show(playlists.add(cfg, found["id"], _ids(args.items)))
    if args.cmd == "remove":
        drop = set(_ids(args.items))
        entries = playlists.get(cfg, found["id"])["entries"]
        gone = [e["entry_id"] for e in entries if e["item"]["id"] in drop]
        if not gone:
            raise ValueError("none of those tracks are in the playlist")
        return "Removed.\n" + _show(playlists.remove(cfg, found["id"], gone))
    renamed = playlists.update(cfg, found["id"], name=args.name)
    return f"Renamed {found['name']!r} to {renamed['name']!r}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="playlists", description="Library playlists.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("list", "show", "create", "add", "remove", "rename"):
        p = sub.add_parser(name)
        p.add_argument("--playlist", default="")
        p.add_argument("--name", default="")
        p.add_argument("--items", default="")
    args = parser.parse_args(argv)
    try:
        print_out(run(load_agent_config(args.config), args))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
