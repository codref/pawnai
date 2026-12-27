"""The shared play queue (docs/LIBRARY.md#player).

One row (``player_queue``) says what is queued, where playback is and which
client *holds* it, that is, makes the sound: a portal (a per-tab id) or a
voice assistant (``device:{id}``). Every client reads the same row, so a
track started on one device continues on another.

``rev`` changes with queue edits (a stale edit is refused), ``command_seq``
with transport commands the holder must obey. The holder's position reports
change neither.

A device is *driven* over its command stream (``media_play`` /
``media_control``) unless it *follows* the queue itself, that is, has its own
stream open (``/v1/devices/{id}/player/stream``): then the row is all it needs,
and sending commands too would run everything twice.
"""

from __future__ import annotations

import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

from sqlalchemy.exc import IntegrityError

from pawn_agent.utils.db import LibraryItem, PlayerQueue, _get_session
from pawn_server.core import library

logger = logging.getLogger(__name__)

ROW = "main"
MAX_ENTRIES = 500
REPEATS = ("off", "all", "one")
EDITS = ("replace", "next", "add", "remove", "move", "clear", "clear_played", "shuffle", "repeat")
CONTROLS = ("play", "pause", "stop", "next", "prev", "seek", "jump")
#: A portal that has not been seen on the stream for this long is gone.
CLIENT_TTL_S = 20.0
DEVICE_PREFIX = "device:"


class PlayerError(Exception):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> str:
    return value.isoformat() + "Z" if value else ""


def _ensure(cfg: Any) -> None:
    with _get_session(cfg.db_dsn) as db:
        if db.get(PlayerQueue, ROW) is not None:
            return
    try:
        with _get_session(cfg.db_dsn) as db:
            db.add(PlayerQueue(id=ROW, entries=[], clients={}))
    except IntegrityError:
        pass  # another process made it


def _locked(db: Any) -> PlayerQueue:
    return db.query(PlayerQueue).filter(PlayerQueue.id == ROW).with_for_update().one()


def _key() -> str:
    return uuid.uuid4().hex[:8]


def _index(entries: list[dict[str, str]], key: Optional[str]) -> int:
    return next((n for n, e in enumerate(entries) if e["key"] == key), -1)


def _prune(db: Any, row: PlayerQueue) -> None:
    """Drop entries whose item was deleted."""
    entries = list(row.entries or [])
    if not entries:
        return
    ids = {e["item_id"] for e in entries}
    have = {r[0] for r in db.query(LibraryItem.id).filter(LibraryItem.id.in_(ids)).all()}
    if have >= ids:
        return
    at = _index(entries, row.current_key)
    kept = [e for e in entries if e["item_id"] in have]
    if at >= 0 and entries[at]["item_id"] not in have:
        after = [e for e in entries[at:] if e["item_id"] in have]
        nxt = after[0] if after else (kept[-1] if kept else None)
        row.current_key = nxt["key"] if nxt else None
        row.position_s = 0.0
        row.command_seq += 1
    row.entries = kept
    row.rev += 1


def _live(clients: Optional[dict[str, Any]], now: Optional[datetime] = None) -> dict[str, Any]:
    cut = _iso((now or _now()) - timedelta(seconds=CLIENT_TTL_S))
    return {k: v for k, v in (clients or {}).items() if str(v.get("seen") or "") >= cut}


def _payload(cfg: Any, db: Any, row: PlayerQueue) -> dict[str, Any]:
    from pawn_server.core import media  # noqa: PLC0415

    entries = list(row.entries or [])
    ids = {e["item_id"] for e in entries}
    items = {
        r.id: library.item_view(r)
        for r in (db.query(LibraryItem).filter(LibraryItem.id.in_(ids)).all() if ids else [])
    }
    out = []
    for e in entries:
        v = items.get(e["item_id"])
        if v is None:
            continue
        out.append(
            {
                "key": e["key"],
                "item_id": v["id"],
                "title": v["title"],
                "artist": v["artist"] or v["author"],
                "album": v["album"],
                "collection": v["collection"],
                "kind": v["kind"],
                "podcast": bool(v["podcast"]),
                "chapters": (v["podcast"] or {}).get("chapters") or [],
                "seconds": v["audio_seconds"],
                "audio": bool(v["audio_path"]),
                "narration_status": v["narration_status"],
                "resume_s": v["play_position_s"] or 0.0,
                "cover_url": media.cover_path(cfg, v["id"]) if v["cover"] else "",
            }
        )
    holder = {"id": row.holder_id, "name": row.holder_name or ""} if row.holder_id else None
    return {
        "rev": row.rev,
        "command_seq": row.command_seq,
        "changed_by": row.changed_by or "",
        "entries": out,
        "index": _index(out, row.current_key),
        "current_key": row.current_key or "",
        "position_s": round(row.position_s or 0.0, 1),
        "state": row.state,
        "shuffle": bool(row.shuffle),
        "repeat": row.repeat,
        "holder": holder,
        "updated_at": _iso(row.updated_at),
    }


def state(cfg: Any) -> dict[str, Any]:
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        _prune(db, row)
        db.flush()
        return _payload(cfg, db, row)


def touch(cfg: Any, client_id: str, name: str = "") -> None:
    """A portal is listening (called by the stream)."""
    if not client_id:
        return
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        clients = _live(row.clients)
        was = clients.get(client_id) or {}
        clients[client_id] = {
            "name": name[:60] or was.get("name") or "portal",
            "seen": _iso(_now()),
            "active": was.get("active") or "",
        }
        row.clients = clients


def leave(cfg: Any, client_id: str) -> None:
    """A client closed its stream: it is gone now, not after the TTL."""
    if not client_id:
        return
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        clients = dict(row.clients or {})
        if clients.pop(client_id, None) is not None:
            row.clients = clients


def follows(cfg: Any, device_id: str) -> bool:
    """Does this device have the queue stream open (so needs no commands)?"""
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        return DEVICE_PREFIX + device_id in _live(db.get(PlayerQueue, ROW).clients)


def _mark_active(row: PlayerQueue, client_id: str) -> None:
    clients = dict(row.clients or {})
    if client_id in clients:
        clients[client_id] = {**clients[client_id], "active": _iso(_now())}
        row.clients = clients


def active_portal(cfg: Any) -> Optional[dict[str, str]]:
    """The portal to hand an agent's "play" to: the holder when it is a live
    portal, else the most recently used one. ``None`` when no portal is open."""
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PlayerQueue, ROW)
        live = {k: v for k, v in _live(row.clients).items() if not k.startswith(DEVICE_PREFIX)}
        if not live:
            return None
        if row.holder_id in live:
            pick = row.holder_id
        else:
            pick = max(live, key=lambda k: (live[k].get("active") or "", live[k]["seen"]))
        return {"id": str(pick), "name": str(live[pick]["name"])}


def holder_device(cfg: Any) -> str:
    """Device id when a voice assistant holds the queue, else ""."""
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        holder = db.get(PlayerQueue, ROW).holder_id or ""
    return holder[len(DEVICE_PREFIX) :] if holder.startswith(DEVICE_PREFIX) else ""


def _new_entries(db: Any, item_ids: Iterable[str]) -> list[dict[str, str]]:
    ids = [str(i) for i in item_ids]
    have = (
        {r[0] for r in db.query(LibraryItem.id).filter(LibraryItem.id.in_(ids)).all()}
        if ids
        else set()
    )
    missing = [i for i in ids if i not in have]
    if missing:
        raise PlayerError(f"no library item {missing[0]}", status_code=404)
    return [{"key": _key(), "item_id": i} for i in ids]


def _shuffle(row: PlayerQueue, on: bool, *, fresh: bool = False) -> None:
    """What was already heard stays in front. ``fresh``: nothing was (a new
    queue), so the current track goes first and all the others follow."""
    entries = list(row.entries or [])
    if on:
        row.original = [e["key"] for e in entries]
        at = _index(entries, row.current_key)
        head = entries[at : at + 1] if fresh else entries[: at + 1]
        tail = [e for e in entries if e not in head]
        random.shuffle(tail)
        row.entries = head + tail
    elif row.original:
        order = {k: n for n, k in enumerate(row.original)}
        row.entries = sorted(entries, key=lambda e: order.get(e["key"], len(order)))
        row.original = None
    row.shuffle = on


def edit(
    cfg: Any,
    op: str,
    *,
    rev: Optional[int] = None,
    by: str = "",
    item_ids: Iterable[str] = (),
    keys: Iterable[str] = (),
    key: str = "",
    before: str = "",
    index: int = 0,
    play: bool = False,
    value: str = "",
    position_s: float = 0.0,
    take: Optional[tuple[str, str]] = None,
) -> dict[str, Any]:
    """Change the queue. ``rev`` (the one the client saw) guards against
    overwriting another client's change; the agent passes none.

    ``take`` is ``(holder id, name)``: that client takes the queue over in the
    same step, so the previous holder never starts what was meant for this
    one. ``position_s`` is where a ``replace`` starts."""
    if op not in EDITS:
        raise PlayerError(f"unknown operation {op!r}")
    _ensure(cfg)
    appended: list[str] = []
    device = stopped = previous = ""
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        _prune(db, row)
        if rev is not None and rev != row.rev:
            raise PlayerError("the queue changed on another device", status_code=409)
        entries = list(row.entries or [])
        at = _index(entries, row.current_key)
        transport = False
        if op == "replace":
            fresh = _new_entries(db, list(item_ids)[:MAX_ENTRIES])
            start = min(max(0, int(index)), max(0, len(fresh) - 1))
            row.entries = fresh
            row.original = None
            row.current_key = fresh[start]["key"] if fresh else None
            row.position_s = max(0.0, float(position_s or 0.0)) if fresh else 0.0
            row.state = "playing" if play and fresh else "paused"
            if row.shuffle and fresh:
                _shuffle(row, True, fresh=True)
            transport = True
        elif op in ("add", "next"):
            fresh = _new_entries(db, item_ids)
            if len(entries) + len(fresh) > MAX_ENTRIES:
                raise PlayerError(f"the queue holds at most {MAX_ENTRIES} tracks")
            where = at + 1 if op == "next" and at >= 0 else len(entries)
            row.entries = entries[:where] + fresh + entries[where:]
            if row.original is not None:
                row.original = list(row.original) + [e["key"] for e in fresh]
            if at < 0 and fresh:
                row.current_key = fresh[0]["key"]
                row.position_s = 0.0
            if play and fresh:
                row.state = "playing"
                transport = True
            appended = [e["item_id"] for e in fresh]
        elif op == "remove":
            drop = set(keys)
            kept = [e for e in entries if e["key"] not in drop]
            if row.current_key in drop:
                after = [e for e in entries[at:] if e["key"] not in drop]
                nxt = after[0] if after else (kept[-1] if kept else None)
                row.current_key = nxt["key"] if nxt else None
                row.position_s = 0.0
                transport = True
            row.entries = kept
        elif op == "move":
            moving = next((e for e in entries if e["key"] == key), None)
            if moving is None:
                raise PlayerError("that track is no longer queued", status_code=409)
            rest = [e for e in entries if e["key"] != key]
            where = _index(rest, before) if before else len(rest)
            rest.insert(where if where >= 0 else len(rest), moving)
            row.entries = rest
        elif op == "clear":
            if (row.holder_id or "").startswith(DEVICE_PREFIX):
                stopped = row.holder_id[len(DEVICE_PREFIX) :]
            row.entries, row.original, row.current_key = [], None, None
            row.position_s, row.state = 0.0, "paused"
            row.holder_id = row.holder_name = None
            transport = True
        elif op == "clear_played":
            if at > 0:
                row.entries = entries[at:]
        elif op == "shuffle":
            _shuffle(row, value in ("1", "true", "on"))
        elif op == "repeat":
            if value not in REPEATS:
                raise PlayerError(f"repeat must be one of {', '.join(REPEATS)}")
            row.repeat = value
        if not row.entries:
            row.state = "paused"
        elif take:
            if row.holder_id and row.holder_id != take[0]:
                previous = row.holder_id
            row.holder_id, row.holder_name = take[0], take[1][:60]
            transport = True
        row.rev += 1
        if transport:
            row.command_seq += 1
        row.changed_by = by or None
        row.updated_at = _now()
        _mark_active(row, by)
        holder = row.holder_id or ""
        if holder.startswith(DEVICE_PREFIX) and row.state == "playing":
            device = holder[len(DEVICE_PREFIX) :]
        db.flush()
        out = _payload(cfg, db, row)
    if stopped:
        _pause_device(cfg, stopped)
    if previous.startswith(DEVICE_PREFIX):
        _pause_device(cfg, previous[len(DEVICE_PREFIX) :])
    if device and appended and not play:
        _send_device_append(cfg, device, appended)
    return out


def control(
    cfg: Any, op: str, *, by: str = "", key: str = "", seconds: str = ""
) -> dict[str, Any]:
    """A transport command for whoever holds the queue."""
    if op not in CONTROLS:
        raise PlayerError(f"unknown control {op!r}")
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        _prune(db, row)
        entries = list(row.entries or [])
        if not entries:
            raise PlayerError("the queue is empty", status_code=409)
        at = max(0, _index(entries, row.current_key))
        if op == "play":
            row.state = "playing"
        elif op in ("pause", "stop"):
            row.state = "paused"
            if op == "stop":
                row.position_s = 0.0
        elif op in ("next", "prev"):
            to = at + (1 if op == "next" else -1)
            if row.repeat == "all":
                to %= len(entries)
            to = min(max(0, to), len(entries) - 1)
            row.current_key, row.position_s = entries[to]["key"], 0.0
        elif op == "jump":
            if _index(entries, key) < 0:
                raise PlayerError("that track is no longer queued", status_code=409)
            row.current_key, row.position_s, row.state = key, 0.0, "playing"
        elif op == "seek":
            text = str(seconds).strip()
            try:
                number = float(text)
            except ValueError as exc:
                raise PlayerError("seek needs seconds, +N or -N") from exc
            relative = text.startswith(("+", "-"))
            row.position_s = max(0.0, (row.position_s + number) if relative else number)
        row.command_seq += 1
        row.changed_by = by or None
        row.updated_at = _now()
        _mark_active(row, by)
        db.flush()
        holder = row.holder_id or ""
        out = _payload(cfg, db, row)
    if holder.startswith(DEVICE_PREFIX):
        _forward(cfg, holder[len(DEVICE_PREFIX) :], op, out, seconds)
    return out


def _forward(
    cfg: Any, device_id: str, op: str, queue: dict[str, Any], seconds: str
) -> None:
    """A command given while an assistant holds the queue reaches the assistant."""
    from pawn_server.core import media  # noqa: PLC0415

    if follows(cfg, device_id):
        return
    try:
        if op == "jump":
            tracks = [
                media.track(cfg, library.get_item(cfg.db_dsn, e["item_id"]))
                for e in queue["entries"][queue["index"] :]
                if e["audio"]
            ]
            if tracks:
                media.queue_play(cfg, tracks, device=device_id)
        else:
            media.control(
                cfg, "resume" if op == "play" else op, seconds=str(seconds).strip(), device=device_id
            )
    except Exception as exc:  # noqa: BLE001
        logger.info("player: could not send %s to %s: %s", op, device_id, exc)
        raise PlayerError(f"could not reach the assistant: {exc}", status_code=409) from exc


def claim(
    cfg: Any, holder_id: str, name: str, *, play: bool = True, by: str = ""
) -> dict[str, Any]:
    """``holder_id`` takes the queue over at the current second. ``by`` names
    who asked when it is not the holder itself (the agent)."""
    if not holder_id:
        raise PlayerError("claim needs a holder id")
    _ensure(cfg)
    previous = ""
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        was_playing = row.state == "playing"
        if row.holder_id and row.holder_id != holder_id and was_playing:
            previous = row.holder_id
        row.holder_id, row.holder_name = holder_id, name[:60]
        if play and row.entries:
            row.state = "playing"
        row.command_seq += 1
        row.changed_by = by or holder_id
        row.updated_at = _now()
        _mark_active(row, holder_id)
        db.flush()
        out = _payload(cfg, db, row)
    if previous.startswith(DEVICE_PREFIX):
        _pause_device(cfg, previous[len(DEVICE_PREFIX) :])
    return out


def report(
    cfg: Any,
    holder_id: str,
    *,
    key: str,
    position_s: float,
    playing: bool,
    finished: bool = False,
) -> dict[str, Any]:
    """The holder says where it is. Ignored (``accepted: false``) from anyone
    else, so a paused old holder cannot move the queue."""
    _ensure(cfg)
    item_id = ""
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        entries = list(row.entries or [])
        at = _index(entries, key)
        accepted = row.holder_id == holder_id and at >= 0
        if accepted:
            item_id = entries[at]["item_id"]
            row.current_key = key
            row.position_s = 0.0 if finished else max(0.0, float(position_s or 0.0))
            row.state = "playing" if playing else "paused"
            row.updated_at = _now()
            _mark_active(row, holder_id)
    if item_id:
        try:
            library.record_play(
                cfg,
                item_id,
                position_s=position_s,
                state="finished" if finished else ("playing" if playing else "paused"),
            )
        except library.LibraryError:
            pass
    return {"accepted": accepted}


# ── voice assistants ─────────────────────────────────────────────────────────


def hand_to_device(
    cfg: Any, device_id: str, item_ids: list[str], *, append: bool = False
) -> None:
    """A device was given this to play: mirror it in the shared queue, so it
    can be continued elsewhere. The device claims it with its first report."""
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        fresh = _new_entries(db, item_ids[:MAX_ENTRIES])
        if append and row.entries:
            row.entries = (list(row.entries) + fresh)[:MAX_ENTRIES]
        else:
            row.entries, row.original = fresh, None
            row.current_key = fresh[0]["key"] if fresh else None
            row.position_s = 0.0
            row.command_seq += 1
        row.shuffle = row.shuffle and append
        row.pickup = device_id
        row.rev += 1
        row.changed_by = DEVICE_PREFIX + device_id
        row.updated_at = _now()


def pickup(cfg: Any, device_id: str) -> tuple[list[str], float]:
    """What a bare "play" on a device continues: item ids from the current
    entry on, and the second to start at. ``([], 0)`` when the queue is empty."""
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        _prune(db, row)
        entries = list(row.entries or [])
        if not entries:
            return [], 0.0
        at = max(0, _index(entries, row.current_key))
        row.pickup = device_id
        return [e["item_id"] for e in entries[at:]], float(row.position_s or 0.0)


def queue_time(cfg: Any) -> str:
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PlayerQueue, ROW)
        return _iso(row.updated_at) if row.entries else ""


def device_report(
    cfg: Any,
    device_id: str,
    name: str,
    *,
    item_id: str,
    position_s: float,
    state_name: str,
) -> None:
    """A device's player report moves the shared queue when it is playing it."""
    holder = DEVICE_PREFIX + device_id
    _ensure(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _locked(db)
        entries = list(row.entries or [])
        at = max(0, _index(entries, row.current_key))
        hit = next(
            (e for e in entries[at:] + entries[:at] if e["item_id"] == item_id),
            None,
        )
        if hit is None:
            if row.holder_id == holder and state_name == "playing":
                row.holder_id = row.holder_name = None
                row.state = "paused"
            return
        if state_name == "playing" and row.holder_id != holder and row.pickup == device_id:
            row.holder_id, row.holder_name = holder, name[:60]
            row.pickup = None
            row.command_seq += 1
            row.changed_by = holder
        if row.holder_id != holder:
            return
        row.current_key = hit["key"]
        finished = state_name == "finished"
        row.position_s = 0.0 if finished else max(0.0, float(position_s or 0.0))
        row.state = "playing" if state_name in ("playing", "finished") else "paused"
        if finished and hit == entries[-1] and row.repeat == "off":
            row.state = "paused"
        row.updated_at = _now()


def _pause_device(cfg: Any, device_id: str) -> None:
    from pawn_server.core import media  # noqa: PLC0415

    if follows(cfg, device_id):
        return
    try:
        media.control(cfg, "pause", device=device_id)
    except Exception as exc:  # noqa: BLE001 — it went away; nothing to stop
        logger.info("player: could not pause %s: %s", device_id, exc)


def _send_device_append(cfg: Any, device_id: str, item_ids: list[str]) -> None:
    from pawn_server.core import media  # noqa: PLC0415

    if follows(cfg, device_id):
        return
    try:
        queue = [
            media.track(cfg, v)
            for v in (library.get_item(cfg.db_dsn, i) for i in item_ids)
            if v["audio_path"]
        ]
        if queue:
            media.queue_play(cfg, queue, device=device_id, mode="append")
    except Exception as exc:  # noqa: BLE001
        logger.info("player: could not append on %s: %s", device_id, exc)
