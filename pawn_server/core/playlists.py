"""Library playlists (docs/LIBRARY.md#playlists).

An ordered list of library items; the same item may appear twice, and in as
many playlists as wanted (collections stay one per item). Database only. The
portal, voice (``media.resolve``) and the agent's ``library_playlist`` tool
all come through here.
"""

from __future__ import annotations

import difflib
import uuid
from typing import Any, Iterable, Optional

from pawn_agent.utils.db import (
    LibraryItem,
    LibraryPlaylist,
    LibraryPlaylistEntry,
    _get_session,
)
from pawn_server.core import library
from pawn_server.core.library import LibraryError, _now

MAX_ENTRIES = 2000


def _get(db: Any, playlist_id: str) -> LibraryPlaylist:
    row = db.get(LibraryPlaylist, playlist_id)
    if row is None:
        raise LibraryError(f"no playlist {playlist_id}", status_code=404)
    return row


def _clean_name(db: Any, name: str, *, own: str = "") -> str:
    name = " ".join(str(name or "").split())[:80]
    if not name:
        raise LibraryError("a playlist needs a name")
    for other in db.query(LibraryPlaylist).all():
        if other.id != own and other.name.lower() == name.lower():
            raise LibraryError(f"there is already a playlist named {other.name!r}", status_code=409)
    return name


def _entries(db: Any, playlist_id: str) -> list[tuple[LibraryPlaylistEntry, LibraryItem]]:
    rows = (
        db.query(LibraryPlaylistEntry, LibraryItem)
        .join(LibraryItem, LibraryItem.id == LibraryPlaylistEntry.item_id)
        .filter(LibraryPlaylistEntry.playlist_id == playlist_id)
        .order_by(LibraryPlaylistEntry.position, LibraryPlaylistEntry.added_at)
        .all()
    )
    return [(e, i) for e, i in rows]


def _summary(db: Any, row: LibraryPlaylist) -> dict[str, Any]:
    pairs = _entries(db, row.id)
    cover = next((i.id for _, i in pairs if (i.media_meta or {}).get("cover")), "")
    return {
        "id": row.id,
        "name": row.name,
        "color": row.color or "",
        "position": row.position,
        "count": len(pairs),
        "seconds": round(sum(float(i.audio_seconds or 0.0) for _, i in pairs), 1),
        "cover_item_id": cover,
        "item_ids": [i.id for _, i in pairs],
    }


def list_playlists(cfg: Any) -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        rows = (
            db.query(LibraryPlaylist)
            .order_by(LibraryPlaylist.position, LibraryPlaylist.name)
            .all()
        )
        return [_summary(db, r) for r in rows]


def get(cfg: Any, playlist_id: str) -> dict[str, Any]:
    """The playlist and its entries, each with the item's view."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, playlist_id)
        entries = [
            {"entry_id": e.id, "item": library.item_view(i)} for e, i in _entries(db, row.id)
        ]
        return {**_summary(db, row), "entries": entries}


def views(cfg: Any, playlist_id: str) -> list[dict[str, Any]]:
    """Item views in playlist order (repeats kept)."""
    return [e["item"] for e in get(cfg, playlist_id)["entries"]]


def match(cfg: Any, name: str, *, fuzzy: bool = True) -> Optional[dict[str, Any]]:
    """The playlist called (about) ``name``, as voice and the agent say it."""
    want = " ".join(str(name or "").lower().split())
    if not want:
        return None
    rows = list_playlists(cfg)
    by_name = {r["name"].lower(): r for r in rows}
    for row in rows:
        if row["id"] == name:
            return row
    if want in by_name:
        return by_name[want]
    if not fuzzy:
        return None
    for key, row in by_name.items():
        if want in key or key in want:
            return row
    close = difflib.get_close_matches(want, list(by_name), n=1, cutoff=0.6)
    return by_name[close[0]] if close else None


def create(cfg: Any, name: str, *, color: str = "", item_ids: Iterable[str] = ()) -> dict[str, Any]:
    ids = list(item_ids)
    with _get_session(cfg.db_dsn) as db:
        clean = _clean_name(db, name)
        top = max([r.position for r in db.query(LibraryPlaylist).all()] or [0.0])
        row = LibraryPlaylist(
            id=uuid.uuid4().hex[:12],
            name=clean,
            color=color[:20] or None,
            position=top + 1,
            created_at=_now(),
            updated_at=_now(),
        )
        db.add(row)
        db.flush()
        playlist_id = row.id
        if ids:
            _insert(db, row, ids, after=None)
    return get(cfg, playlist_id)


def update(
    cfg: Any,
    playlist_id: str,
    *,
    name: Optional[str] = None,
    color: Optional[str] = None,
    position: Optional[float] = None,
) -> dict[str, Any]:
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, playlist_id)
        if name is not None:
            row.name = _clean_name(db, name, own=row.id)
        if color is not None:
            row.color = color[:20] or None
        if position is not None:
            row.position = float(position)
        row.updated_at = _now()
        db.flush()
        return _summary(db, row)


def delete(cfg: Any, playlist_id: str) -> dict[str, Any]:
    """Delete the list; its items stay in the library."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, playlist_id)
        db.query(LibraryPlaylistEntry).filter(
            LibraryPlaylistEntry.playlist_id == row.id
        ).delete(synchronize_session=False)
        db.delete(row)
    return {"deleted": playlist_id}


def _renumber(db: Any, ordered: list[LibraryPlaylistEntry]) -> None:
    for n, entry in enumerate(ordered, 1):
        entry.position = float(n)
    db.flush()


def _insert(
    db: Any, row: LibraryPlaylist, item_ids: list[str], *, after: Optional[str]
) -> list[str]:
    """Insert ``item_ids`` after entry ``after`` (None = end, "" = start)."""
    have = [e for e, _ in _entries(db, row.id)]
    if len(have) + len(item_ids) > MAX_ENTRIES:
        raise LibraryError(f"a playlist holds at most {MAX_ENTRIES} tracks")
    fresh = []
    for item_id in item_ids:
        if db.get(LibraryItem, item_id) is None:
            raise LibraryError(f"no library item {item_id}", status_code=404)
        entry = LibraryPlaylistEntry(
            id=uuid.uuid4().hex[:12],
            playlist_id=row.id,
            item_id=item_id,
            position=0.0,
            added_at=_now(),
        )
        db.add(entry)
        fresh.append(entry)
    at = len(have)
    if after == "":
        at = 0
    elif after is not None:
        at = next((n + 1 for n, e in enumerate(have) if e.id == after), len(have))
    _renumber(db, have[:at] + fresh + have[at:])
    row.updated_at = _now()
    return [e.id for e in fresh]


def add(
    cfg: Any, playlist_id: str, item_ids: Iterable[str], *, after: Optional[str] = None
) -> dict[str, Any]:
    ids = list(item_ids)
    if not ids:
        raise LibraryError("nothing to add")
    with _get_session(cfg.db_dsn) as db:
        added = _insert(db, _get(db, playlist_id), ids, after=after)
    return {**get(cfg, playlist_id), "added": added}


def remove(cfg: Any, playlist_id: str, entry_ids: Iterable[str]) -> dict[str, Any]:
    drop = set(entry_ids)
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, playlist_id)
        have = [e for e, _ in _entries(db, row.id)]
        gone = [e for e in have if e.id in drop]
        for entry in gone:
            db.delete(entry)
        _renumber(db, [e for e in have if e.id not in drop])
        row.updated_at = _now()
    return {**get(cfg, playlist_id), "removed": len(gone)}


def move(cfg: Any, playlist_id: str, entry_id: str, *, after: str = "") -> dict[str, Any]:
    """Move an entry after entry ``after`` ("" = to the top)."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, playlist_id)
        have = [e for e, _ in _entries(db, row.id)]
        moving = next((e for e in have if e.id == entry_id), None)
        if moving is None:
            raise LibraryError("that track is not in the playlist", status_code=404)
        rest = [e for e in have if e.id != entry_id]
        at = next((n + 1 for n, e in enumerate(rest) if e.id == after), 0) if after else 0
        _renumber(db, rest[:at] + [moving] + rest[at:])
        row.updated_at = _now()
    return get(cfg, playlist_id)


def repoint(db: Any, keep_id: str, others: Iterable[str]) -> None:
    """A duplicate merge: entries of the folded items now point at the kept one."""
    ids = list(others)
    if ids:
        db.query(LibraryPlaylistEntry).filter(LibraryPlaylistEntry.item_id.in_(ids)).update(
            {LibraryPlaylistEntry.item_id: keep_id}, synchronize_session=False
        )


def forget(db: Any, item_id: str) -> None:
    """An item is being deleted (SQLite does not cascade by itself)."""
    db.query(LibraryPlaylistEntry).filter(LibraryPlaylistEntry.item_id == item_id).delete(
        synchronize_session=False
    )
