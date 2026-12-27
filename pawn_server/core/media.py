"""Library playback on assistants (docs/LIBRARY.md#voice-playback).

Anything in the library with audio can be played on a voice assistant:
article narrations and uploaded tracks (music, podcasts). This module

* signs media URLs (``/v1/media/{id}?exp=&sig=``) a player fetches without a
  bearer token, and serves them with HTTP Range straight from the vault;
* resolves what the user asked for (latest, a collection, a search, a shelf,
  one item, or "resume") into a play queue plus one short sentence to say;
* queues ``media_play`` / ``media_control`` device commands;
* remembers play positions and each device's player state;
* narrates articles that have no audio yet and plays them when ready
  (``pending_play`` marker on the item, worked by :func:`run_media_loop`).

The resolver never calls a model: direct voice commands must answer fast.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import hmac
import logging
import random
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional

from pawn_agent.utils.db import Device, LibraryItem, _get_session
from pawn_server.core import library

logger = logging.getLogger(__name__)

PLAY_STATES = ("playing", "paused", "stopped", "finished")
#: Narration states that mean "already on its way".
_NARRATING = ("queued", "writing", "loading voice")
MAX_QUEUE = 100
_CHUNK = 64 * 1024


class MediaError(Exception):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── signed URLs ──────────────────────────────────────────────────────────────


def media_signature(token: str, item_id: str, exp: int) -> str:
    message = f"media|{item_id}|{int(exp)}".encode()
    return hmac.new((token or "").encode(), message, hashlib.sha256).hexdigest()


def signature_ok(
    token: str, item_id: str, exp: Any, sig: Optional[str], *, now: Optional[int] = None
) -> bool:
    if not sig:
        return False
    try:
        exp_i = int(exp)
    except (TypeError, ValueError):
        return False
    if exp_i < (int(time.time()) if now is None else int(now)):
        return False
    return hmac.compare_digest(media_signature(token, item_id, exp_i), str(sig))


def _ttl(cfg: Any) -> int:
    return int(getattr(getattr(cfg, "library", None), "media_url_ttl_s", 43200) or 43200)


def media_path(cfg: Any, item_id: str, *, now: Optional[int] = None) -> str:
    """Signed server-relative URL of the item's audio (the client adds its host)."""
    exp = (int(time.time()) if now is None else int(now)) + _ttl(cfg)
    sig = media_signature(str(getattr(cfg, "api_token", "") or ""), item_id, exp)
    return f"/v1/media/{item_id}?exp={exp}&sig={sig}"


def cover_path(cfg: Any, item_id: str, *, now: Optional[int] = None) -> str:
    """Signed URL of the item's artwork. The expiry moves once a day, so the
    browser can cache the picture."""
    day = (int(time.time()) if now is None else int(now)) // 86400
    exp = (day + 2) * 86400
    sig = media_signature(str(getattr(cfg, "api_token", "") or ""), f"cover:{item_id}", exp)
    return f"/v1/media/{item_id}/cover?exp={exp}&sig={sig}"


def read_cover(cfg: Any, item_id: str, *, store: Any = None) -> bytes:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(LibraryItem, item_id)
        key = str((row.media_meta or {}).get("cover") or "") if row is not None else ""
    if not key:
        raise MediaError("no cover", status_code=404)
    store = store or library._store(cfg)
    try:
        return bytes(store.read_bytes(key))
    except Exception as exc:  # noqa: BLE001
        raise MediaError("cover file not found", status_code=404) from exc


def open_media(
    cfg: Any, item_id: str, range_header: Optional[str], *, store: Any = None
) -> tuple[int, str, dict[str, str], Iterator[bytes]]:
    """Open the item's audio for streaming, honouring an HTTP Range header."""
    from pawn_server.core.sessions_api import SessionsApiError, parse_byte_range  # noqa: PLC0415

    try:
        view = library.get_item(cfg.db_dsn, item_id)
    except library.LibraryError as exc:
        raise MediaError(str(exc), status_code=exc.status_code) from exc
    key = view.get("audio_path") or ""
    if not key:
        raise MediaError("this item has no audio yet", status_code=404)
    store = store or library._store(cfg)
    stat = store.stat(key)
    if stat is None:
        raise MediaError("audio file not found", status_code=404)
    size = int(stat.size)
    try:
        span = parse_byte_range(range_header, size)
    except SessionsApiError as exc:
        raise MediaError(str(exc), status_code=416) from exc
    start, end = span if span is not None else (0, max(0, size - 1))
    length = end - start + 1 if size else 0
    body = store.open_range(key, start, end) if size else None
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(length)}
    status = 200
    if span is not None:
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"

    def chunks() -> Iterator[bytes]:
        if body is None:
            return
        try:
            reader = getattr(body, "iter_chunks", None)
            if reader is not None:
                yield from reader(_CHUNK)
                return
            while True:
                block = body.read(_CHUNK)
                if not block:
                    break
                yield block
        finally:
            close = getattr(body, "close", None)
            if close is not None:
                close()

    return status, library.audio_mime(key), headers, chunks()


# ── resolving what to play ───────────────────────────────────────────────────

_SAY = {
    "en": {
        "one": "Playing {title}{left}.",
        "many": "Playing {name}: {n} {things}, {minutes}.",
        "resume": "Resuming {title}{left}.",
        "pending_one": "{title} isn't narrated yet. I'm narrating it now and will play it when it's ready.",
        "pending_some": "{n} more will join the queue once narrated.",
        "nothing": "I found nothing to play for {what}.",
        "tracks": "tracks",
        "items": "items",
        "left": ", {m} left",
        "min": "{m} minutes",
        "min1": "one minute",
        "results": "your search",
        "ready": "Narration ready: {title}.",
        "failed": "I couldn't narrate {title}.",
    },
    "it": {
        "one": "Riproduco {title}{left}.",
        "many": "Riproduco {name}: {n} {things}, {minutes}.",
        "resume": "Riprendo {title}{left}.",
        "pending_one": "{title} non è ancora narrato. Lo preparo ora e parte appena è pronto.",
        "pending_some": "Altri {n} si aggiungono alla coda appena narrati.",
        "nothing": "Non ho trovato niente da riprodurre per {what}.",
        "tracks": "brani",
        "items": "elementi",
        "left": ", mancano {m}",
        "min": "{m} minuti",
        "min1": "un minuto",
        "results": "la tua ricerca",
        "ready": "Narrazione pronta: {title}.",
        "failed": "Non sono riuscito a narrare {title}.",
    },
}


def _t(lang: str) -> dict[str, str]:
    return _SAY.get((lang or "en").split("-")[0].lower(), _SAY["en"])


def _minutes(seconds: float, t: dict[str, str]) -> str:
    m = max(1, round(seconds / 60))
    return t["min1"] if m == 1 else t["min"].format(m=m)


def _show(view: dict[str, Any]) -> str:
    """The podcast an episode belongs to ("" for anything else)."""
    podcast = view.get("podcast")
    if not isinstance(podcast, dict):
        return ""
    return str(podcast.get("show") or view.get("artist") or view.get("site") or "Podcast")


def track(cfg: Any, view: dict[str, Any], *, resume: bool = True) -> dict[str, Any]:
    """One queue entry for an item view (signed URL, resume position)."""
    start = float(view.get("play_position_s") or 0.0) if resume else 0.0
    seconds = float(view.get("audio_seconds") or 0.0)
    if seconds and start >= seconds - 5:
        start = 0.0
    out = {
        "item_id": view["id"],
        "title": view.get("title") or view["id"],
        "kind": view.get("kind") or "article",
        "url": media_path(cfg, view["id"]),
    }
    for key, value in (
        ("collection", view.get("collection")),
        ("artist", view.get("artist")),
        ("album", view.get("album")),
        ("podcast", _show(view)),
        ("cover_url", cover_path(cfg, view["id"]) if view.get("cover") else None),
        ("seconds", seconds or None),
        ("start_s", round(start, 1) if start > 1 else None),
    ):
        if value:
            out[key] = value
    return out


def _views(cfg: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return list(library.list_items(cfg, limit=MAX_QUEUE, **kwargs)["items"])


def _match_collection(cfg: Any, name: str) -> str:
    names = [c["name"] for c in library.counts(cfg).get("collections") or []]
    if not names:
        return ""
    low = {n.lower(): n for n in names}
    want = name.strip().lower()
    if want in low:
        return low[want]
    for key, real in low.items():
        if want and (want in key or key in want):
            return real
    close = difflib.get_close_matches(want, list(low), n=1, cutoff=0.6)
    return low[close[0]] if close else ""


def find_items(cfg: Any, query: str, *, limit: int = 8) -> list[dict[str, Any]]:
    """Library items for a free query: keyword matches first, then the
    knowledge index (by meaning) when it is reachable."""
    found: dict[str, dict[str, Any]] = {}
    for item in library.list_items(cfg, q=query, shelf="all", limit=limit)["items"]:
        found[item["id"]] = item
    words = " ".join(t for t in query.split() if ":" not in t)
    if words and len(found) < limit:
        try:
            from pawn_core.knowledge_index import search_chunks  # noqa: PLC0415

            hits = search_chunks(cfg, words, limit=limit * 3, kind="library", max_distance=0.6)
        except Exception:  # noqa: BLE001 — embeddings down: keyword hits only
            hits = []
        paths = [h.get("source_ref") for h in hits if h.get("source_ref")]
        if paths:
            with _get_session(cfg.db_dsn) as db:
                rows = db.query(LibraryItem).filter(LibraryItem.note_path.in_(paths)).all()
                order = {p: i for i, p in enumerate(paths)}
                for row in sorted(rows, key=lambda r: order.get(r.note_path, 99)):
                    if row.status != "archived":
                        found.setdefault(row.id, library.item_view(row))
    return list(found.values())[:limit]


def _last_played(cfg: Any, device_id: str) -> Optional[dict[str, Any]]:
    state = device_media_state(cfg, device_id) if device_id else None
    item_id = (state or {}).get("item_id")
    if not item_id or (state or {}).get("state") == "finished":
        return None
    try:
        return library.get_item(cfg.db_dsn, str(item_id))
    except library.LibraryError:
        return None


def normalize_target(target: Any) -> dict[str, Any]:
    """Accept ``{latest|collection|item_id|query|shelf|resume, kind?, shuffle?,
    limit?}`` (or a bare string, read as a query)."""
    if isinstance(target, str):
        target = {"query": target} if target.strip() else {}
    if not isinstance(target, dict):
        raise MediaError("target must be an object")
    allowed = {
        "latest",
        "collection",
        "item_id",
        "query",
        "shelf",
        "resume",
        "playlist",
        "kind",
        "shuffle",
        "limit",
    }
    unknown = sorted(set(target) - allowed)
    if unknown:
        raise MediaError(f"unknown target keys: {', '.join(unknown)}")
    clean = {k: v for k, v in target.items() if v not in (None, "", False)}
    kind = str(clean.get("kind") or "")
    if kind and kind not in library.KINDS:
        raise MediaError(f"kind must be one of {', '.join(library.KINDS)}")
    shelf = str(clean.get("shelf") or "")
    if shelf and shelf not in ("listen", "music", "podcasts", "unread", "all"):
        raise MediaError("shelf must be listen, music, podcasts, unread or all")
    return clean


def _collection_or_playlist(cfg: Any, name: str) -> tuple[str, Optional[dict[str, Any]]]:
    """What "the collection X" means: assistants say that for playlists too.
    An exact name wins over a near one, a collection over a playlist."""
    from pawn_server.core import playlists  # noqa: PLC0415

    found = _match_collection(cfg, name)
    if found and found.lower() == name.strip().lower():
        return found, None
    exact = playlists.match(cfg, name, fuzzy=False)
    if exact:
        return "", exact
    if found:
        return found, None
    return "", playlists.match(cfg, name)


def _shared_pickup(cfg: Any, device_id: str) -> tuple[list[dict[str, Any]], float]:
    """The shared queue, when it is what a bare "play" on this device should
    continue: it changed after the device last played something of its own."""
    from pawn_server.core import player  # noqa: PLC0415

    try:
        stamp = player.queue_time(cfg)
        last = device_media_state(cfg, device_id)
        if not stamp or (last and str(last.get("at") or "") > stamp):
            return [], 0.0
        ids, position = player.pickup(cfg, device_id)
        return [library.get_item(cfg.db_dsn, i) for i in ids], position
    except Exception as exc:  # noqa: BLE001 — voice must still answer without it
        logger.warning("media: shared queue unavailable: %s", exc)
        return [], 0.0


def _share(cfg: Any, device_id: str, queue: list[dict[str, Any]], *, append: bool) -> None:
    from pawn_server.core import player  # noqa: PLC0415

    try:
        player.hand_to_device(cfg, device_id, [q["item_id"] for q in queue], append=append)
    except Exception as exc:  # noqa: BLE001
        logger.warning("media: could not mirror the queue of %s: %s", device_id, exc)


def resolve(
    cfg: Any,
    target: Any,
    *,
    device_id: str = "",
    lang: str = "en",
    narrate: bool = True,
    append: bool = False,
    share: bool = True,
) -> dict[str, Any]:
    """What to play for ``target``.

    Returns ``{say, queue, pending, items, what}``: ``queue`` is ready to
    play, ``pending`` are articles being narrated for this device (they join
    the queue when ready), ``items`` the matched views (for a follow-up
    "which one?"). Nothing found → empty queue and a ``say`` saying so.
    ``share=False`` leaves the shared queue alone: a device that follows it
    puts the answer there itself, taking it over in one step.
    """
    t = _t(lang)
    tg = normalize_target(target)
    limit = max(1, min(MAX_QUEUE, int(tg.get("limit") or MAX_QUEUE)))
    kind = str(tg.get("kind") or "")
    name = ""
    resumed = False
    shared_at: Optional[float] = None  # set when continuing the shared queue
    views: list[dict[str, Any]]
    if tg.get("item_id"):
        try:
            views = [library.get_item(cfg.db_dsn, str(tg["item_id"]))]
        except library.LibraryError as exc:
            raise MediaError(str(exc), status_code=404) from exc
        what = views[0]["title"]
    elif tg.get("playlist"):
        from pawn_server.core import playlists  # noqa: PLC0415

        what = str(tg["playlist"])
        found = playlists.match(cfg, what)
        name = found["name"] if found else ""
        views = playlists.views(cfg, found["id"]) if found else []
    elif tg.get("collection"):
        from pawn_server.core import playlists  # noqa: PLC0415

        what = str(tg["collection"])
        name, listed = _collection_or_playlist(cfg, what)
        if listed:
            name, views = listed["name"], playlists.views(cfg, listed["id"])
        else:
            views = _views(cfg, collection=name, sort="position") if name else []
    elif tg.get("query"):
        from pawn_server.core import playlists  # noqa: PLC0415

        what = str(tg["query"])
        listed = playlists.match(cfg, what, fuzzy=False)
        if listed:
            name, views = listed["name"], playlists.views(cfg, listed["id"])
        else:
            views = find_items(cfg, what, limit=min(limit, 20))
            name = t["results"]
    elif tg.get("latest"):
        what = "latest"
        views = _views(cfg, shelf="all", sort="saved", desc=True)
        if kind:
            views = [v for v in views if v["kind"] == kind]
        views = views[:1]
    else:
        shelf = str(tg.get("shelf") or "")
        queued: list[dict[str, Any]] = []
        at = 0.0
        if device_id and not shelf and not kind and not tg.get("shuffle"):
            queued, at = _shared_pickup(cfg, device_id)
        last = None if shelf or queued else _last_played(cfg, device_id)
        if queued and queued[0].get("audio_path"):
            views, shared_at, what, resumed = queued, at, queued[0]["title"], at > 1
            name = t["results"]
        elif last is not None and last.get("audio_path"):
            views, resumed, what = [last], True, last["title"]
        else:
            shelf = shelf or ("music" if kind == "audio" else "listen")
            what = shelf
            if shelf == "unread":
                views = _views(cfg, shelf="all", q="status:unread", sort="saved", desc=True)
            else:
                views = _views(cfg, shelf=shelf, sort="saved", desc=True)
            name = {"listen": "Listen", "music": "Music", "podcasts": "Podcasts"}.get(shelf, shelf)
    if kind and not tg.get("latest"):
        views = [v for v in views if v["kind"] == kind]
    views = [v for v in views if v.get("status") != "archived" or tg.get("item_id")]
    if tg.get("shuffle"):
        random.shuffle(views)
    views = views[:limit]

    queue: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for v in views:
        if v.get("audio_path"):
            queue.append(track(cfg, v, resume=shared_at is None or v["kind"] != "audio"))
        elif v["kind"] == "article":
            pending.append({"item_id": v["id"], "title": v["title"]})
    if shared_at is not None and queue:
        queue[0].pop("start_s", None)
        if shared_at > 1:
            queue[0]["start_s"] = round(shared_at, 1)
    elif device_id and queue and narrate and share:
        _share(cfg, device_id, queue, append=append)
    if pending and narrate:
        for p in pending:
            request_narration(cfg, p["item_id"], device_id=device_id, lang=lang)

    say = ""
    if queue:
        first = queue[0]
        if len(queue) == 1:
            left = ""
            if first.get("seconds"):
                left = t["left"].format(m=_minutes(first["seconds"] - first.get("start_s", 0.0), t))
            key = "resume" if resumed or first.get("start_s") else "one"
            say = t[key].format(title=first["title"], left=left)
        else:
            total = sum(q.get("seconds") or 0.0 for q in queue)
            things = t["tracks"] if all(q["kind"] == "audio" for q in queue) else t["items"]
            say = t["many"].format(
                name=name or what, n=len(queue), things=things, minutes=_minutes(total, t)
            )
        if pending:
            say += " " + t["pending_some"].format(n=len(pending))
    elif pending:
        say = t["pending_one"].format(title=pending[0]["title"])
        if len(pending) > 1:
            say += " " + t["pending_some"].format(n=len(pending) - 1)
    else:
        say = t["nothing"].format(what=what)
    return {
        "say": say,
        "queue": queue,
        "pending": pending,
        "what": what,
        "items": [
            {
                "id": v["id"],
                "title": v["title"],
                "kind": v["kind"],
                "collection": v.get("collection") or "",
                "seconds": v.get("audio_seconds"),
                "audio": bool(v.get("audio_path")),
            }
            for v in views[:10]
        ],
    }


# ── browsing from devices ────────────────────────────────────────────────────
#
# Read-only: an assistant lists what it can play and builds its own queue.
# Curation (uploads, collections, tags, archive) stays in the portal.

#: Shelves a device can browse (a subset of ``library.SHELVES``).
BROWSE_SHELVES = ("listen", "music", "podcasts")
#: How :func:`library_groups` cuts the library (as the portal's listening view).
GROUPS = ("album", "artist", "show")
#: Sorts a device can ask for; ``""`` keeps the order that fits the request.
BROWSE_SORTS = ("", "saved", "title", "artist", "played")
_RESUME_MAX = 5
_ALL = 1_000_000


def _playable(view: dict[str, Any]) -> bool:
    """Has audio, or is an article that can be narrated on request."""
    if view.get("status") == "archived":
        return False
    return bool(view.get("audio_path")) or (view.get("kind") or "article") == "article"


def entry(cfg: Any, view: dict[str, Any]) -> dict[str, Any]:
    """A browse row: the queue entry of :func:`track` plus what a list shows.

    ``url`` is there only when the audio exists (``ready``); an article
    without narration is played through :func:`resolve` with its
    ``item_id``, which narrates it and queues it when ready."""
    out = track(cfg, view)
    ready = bool(view.get("audio_path"))
    if not ready:
        out.pop("url", None)
        out.pop("start_s", None)
        out["narration_status"] = view.get("narration_status") or ""
    out["ready"] = ready
    out["position_s"] = round(float(view.get("play_position_s") or 0.0), 1)
    out["played_at"] = view.get("played_at") or ""
    out["saved_at"] = view.get("saved_at") or ""
    chapters = (view.get("podcast") or {}).get("chapters")
    if chapters:
        out["chapters"] = chapters
    return out


def _in_progress(view: dict[str, Any]) -> bool:
    pos = float(view.get("play_position_s") or 0.0)
    seconds = float(view.get("audio_seconds") or 0.0)
    return bool(view.get("audio_path")) and pos > 5 and (not seconds or pos < seconds - 10)


def _tally(views: list[dict[str, Any]]) -> dict[str, Any]:
    seconds = sum(float(v.get("audio_seconds") or 0.0) for v in views)
    return {"count": len(views), "seconds": round(seconds, 1)}


def _cover(cfg: Any, views: list[dict[str, Any]]) -> dict[str, str]:
    """``{cover_url}`` of the first item that has one, else nothing."""
    found = next((v["id"] for v in views if v.get("cover")), "")
    return {"cover_url": cover_path(cfg, found)} if found else {}


def library_overview(cfg: Any) -> dict[str, Any]:
    """What a device can play: ``{collections, shelves, resume}``.

    ``collections`` keep the portal's order and count playable items only
    (empty ones are left out); ``shelves`` are Listen (narrations), Music
    (uploads) and Podcasts; ``resume`` the items started and not finished, latest first."""
    views = [v for v in library.list_items(cfg, shelf="all", limit=_ALL)["items"] if _playable(v)]
    by_col: dict[str, list[dict[str, Any]]] = {}
    for v in views:
        if v.get("collection"):
            by_col.setdefault(v["collection"], []).append(v)
    collections = []
    for c in library.counts(cfg).get("collections") or []:
        members = by_col.get(c["name"]) or []
        if members:
            collections.append(
                {
                    "name": c["name"],
                    "color": c.get("color") or "",
                    **_tally(members),
                    **_cover(cfg, members),
                }
            )
    ready = [v for v in views if v.get("audio_path")]
    started = sorted(
        (v for v in views if _in_progress(v)),
        key=lambda v: v.get("played_at") or "",
        reverse=True,
    )
    from pawn_server.core import playlists  # noqa: PLC0415

    by_id = {v["id"]: v for v in views}
    lists = []
    for p in playlists.list_playlists(cfg):
        members = [by_id[i] for i in p["item_ids"] if i in by_id]
        if members:
            lists.append(
                {
                    "id": p["id"],
                    "name": p["name"],
                    "color": p["color"],
                    **_tally(members),
                    **_cover(cfg, members),
                }
            )
    return {
        "playlists": lists,
        "collections": collections,
        "shelves": {
            "listen": _tally([v for v in ready if v.get("kind") != "audio"]),
            "music": _tally(
                [v for v in ready if v.get("kind") == "audio" and not v.get("podcast")]
            ),
            "podcasts": _tally([v for v in ready if v.get("podcast")]),
        },
        "resume": [entry(cfg, v) for v in started[:_RESUME_MAX]],
    }


def library_items(
    cfg: Any,
    *,
    collection: str = "",
    playlist: str = "",
    shelf: str = "",
    q: str = "",
    by: str = "",
    group: str = "",
    sort: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """One page of playable items: ``{items, total}``.

    A collection keeps its track order and includes articles not narrated yet;
    a query matches keywords, then meaning (as voice does); a shelf is Listen,
    Music or Podcasts; ``by`` + ``group`` is one group of
    :func:`library_groups`; nothing → everything with audio, newest first."""
    if shelf and shelf not in BROWSE_SHELVES:
        raise MediaError(f"shelf must be one of {', '.join(BROWSE_SHELVES)}")
    if limit < 1 or offset < 0:
        raise MediaError("limit must be at least 1 and offset not negative")
    if sort not in BROWSE_SORTS:
        raise MediaError(f"sort must be one of {', '.join(s for s in BROWSE_SORTS if s)}")
    limit = min(limit, MAX_QUEUE)
    if by:
        views = _group(cfg, by, group)
    elif playlist:
        from pawn_server.core import playlists  # noqa: PLC0415

        found = playlists.match(cfg, playlist, fuzzy=False)
        views = playlists.views(cfg, found["id"]) if found else []
    elif collection:
        views = library.list_items(cfg, collection=collection, sort="position", limit=_ALL)
        views = views["items"]
    elif q.strip():
        views = find_items(cfg, q.strip(), limit=min(MAX_QUEUE, offset + limit))
    elif shelf:
        views = library.list_items(cfg, shelf=shelf, sort="saved", desc=True, limit=_ALL)
        views = views["items"]
    else:
        views = library.list_items(cfg, shelf="all", sort="saved", desc=True, limit=_ALL)
        views = [v for v in views["items"] if v.get("audio_path")]
    views = [v for v in views if _playable(v)]
    if sort == "title":
        views.sort(key=lambda v: str(v.get("title") or "").lower())
    elif sort == "artist":
        views.sort(key=lambda v: (_artist(v).lower(), str(v.get("album") or ""), _track_no(v)))
    elif sort in ("saved", "played"):
        views.sort(key=lambda v: v.get(f"{sort}_at") or "", reverse=True)
    return {
        "items": [entry(cfg, v) for v in views[offset : offset + limit]],
        "total": len(views),
    }


def _artist(view: dict[str, Any]) -> str:
    return str(view.get("artist") or view.get("author") or "")


def _track_no(view: dict[str, Any]) -> tuple[float, str]:
    try:
        number = float(view.get("track") or 1e9)
    except (TypeError, ValueError):
        number = 1e9
    return number, str(view.get("title") or "").lower()


def _group_of(view: dict[str, Any], by: str) -> tuple[str, str, str]:
    """``(id, name, sub)`` of the group an item is in; id "" = in none."""
    if by == "show":
        name = _show(view)
        return name.lower(), name, ""
    artist = _artist(view)
    if by == "artist":
        return artist.lower(), artist, ""
    name = str(view.get("album") or "")
    # Two artists can each have an album called the same.
    return (f"{name.lower()}|{artist.lower()}" if name else ""), name, artist if name else ""


def _grouped(cfg: Any, by: str) -> list[dict[str, Any]]:
    if by not in GROUPS:
        raise MediaError(f"by must be one of {', '.join(GROUPS)}")
    shelf = "podcasts" if by == "show" else "music"
    return [
        v
        for v in library.list_items(cfg, shelf=shelf, sort="saved", desc=True, limit=_ALL)["items"]
        if v.get("audio_path")
    ]


def _group(cfg: Any, by: str, group: str) -> list[dict[str, Any]]:
    """The items of one group: episodes newest first, tracks in album order."""
    want = group.strip().lower()
    views = [v for v in _grouped(cfg, by) if _group_of(v, by)[0] == want]
    if by == "album":
        views.sort(key=_track_no)
    elif by == "artist":
        views.sort(key=lambda v: (str(v.get("album") or "").lower(), _track_no(v)))
    return views


def library_groups(cfg: Any, by: str) -> dict[str, Any]:
    """Albums, artists or podcast shows, derived from the items (nothing is
    stored): ``{groups: [{id, name, sub, count, seconds, cover_url?}]}``,
    alphabetical. Tracks without an album or artist are left out: they are
    still under Music."""
    members: dict[str, list[dict[str, Any]]] = {}
    names: dict[str, tuple[str, str]] = {}
    for view in _grouped(cfg, by):
        gid, name, sub = _group_of(view, by)
        if gid:
            members.setdefault(gid, []).append(view)
            names.setdefault(gid, (name, sub))
    groups = [
        {"id": gid, "name": names[gid][0], "sub": names[gid][1], **_tally(vs), **_cover(cfg, vs)}
        for gid, vs in members.items()
    ]
    return {"groups": sorted(groups, key=lambda g: (g["name"].lower(), g["sub"].lower()))}


def sign(cfg: Any, item_ids: list[str]) -> dict[str, Any]:
    """Fresh links for items a device already has queued or downloaded, without
    touching the shared queue: ``{tracks: [entry…]}``. Unknown ids are left out."""
    tracks = []
    for item_id in item_ids:
        try:
            tracks.append(entry(cfg, library.get_item(cfg.db_dsn, item_id)))
        except library.LibraryError:
            continue
    return {"tracks": tracks}


# ── liked tracks ─────────────────────────────────────────────────────────────

#: "Liked" is an ordinary playlist found by this name, so the portal, voice and
#: the agent see it too and nothing new is stored.
LIKED = "Liked"


def liked(cfg: Any) -> dict[str, Any]:
    from pawn_server.core import playlists  # noqa: PLC0415

    found = playlists.match(cfg, LIKED, fuzzy=False)
    return {
        "playlist_id": found["id"] if found else "",
        "item_ids": list(dict.fromkeys(found["item_ids"])) if found else [],
    }


def set_liked(cfg: Any, item_id: str, on: bool) -> dict[str, Any]:
    from pawn_server.core import playlists  # noqa: PLC0415

    found = playlists.match(cfg, LIKED, fuzzy=False)
    try:
        if on and found is None:
            playlists.create(cfg, LIKED, item_ids=[item_id])
        elif on and item_id not in found["item_ids"]:  # type: ignore[index]
            playlists.add(cfg, found["id"], [item_id], after="")  # type: ignore[index]
        elif not on and found is not None:
            entries = playlists.get(cfg, found["id"])["entries"]
            gone = [e["entry_id"] for e in entries if e["item"]["id"] == item_id]
            if gone:
                playlists.remove(cfg, found["id"], gone)
    except library.LibraryError as exc:
        raise MediaError(str(exc), status_code=exc.status_code) from exc
    return liked(cfg)


# ── device commands ──────────────────────────────────────────────────────────


def _devices_cfg(cfg: Any) -> tuple[float, float]:
    settings = getattr(cfg, "devices", None)
    return (
        float(getattr(settings, "command_timeout_s", 45.0) or 45.0),
        float(getattr(settings, "presence_fresh_s", 600.0) or 600.0),
    )


def queue_play(
    cfg: Any,
    queue: list[dict[str, Any]],
    *,
    device: str = "auto",
    mode: str = "replace",
    say: str = "",
) -> str:
    """Queue ``media_play`` on ``device`` (id, name or ``auto``). Returns the
    device name. Does not wait: the stream delivers it within a second."""
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    args: dict[str, Any] = {"mode": mode, "queue": queue}
    if say:
        args["say"] = say
    _, fresh = _devices_cfg(cfg)
    target, _, _ = dc.queue_command(
        cfg.db_dsn, "media_play", args, device=device or "auto", ttl_s=300.0, fresh_s=fresh
    )
    return target.name


def control(cfg: Any, op: str, *, seconds: str = "", device: str = "auto") -> str:
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    args: dict[str, Any] = {"op": op}
    if seconds:
        args["seconds"] = seconds
    _, fresh = _devices_cfg(cfg)
    target, _, _ = dc.queue_command(
        cfg.db_dsn, "media_control", args, device=device or "auto", ttl_s=60.0, fresh_s=fresh
    )
    return target.name


# ── progress and player state ────────────────────────────────────────────────


def record_progress(
    cfg: Any,
    device_id: str,
    *,
    item_id: str,
    position_s: float,
    state: str,
    seconds: Optional[float] = None,
    title: str = "",
) -> dict[str, Any]:
    """A player report: keeps the item's resume position and the device's
    "now playing" state (read by ``media_now`` and a bare "play")."""
    if state not in PLAY_STATES:
        raise MediaError(f"state must be one of {', '.join(PLAY_STATES)}")
    try:
        view = library.record_play(cfg, item_id, position_s=position_s, state=state)
    except library.LibraryError as exc:
        raise MediaError(str(exc), status_code=exc.status_code) from exc
    media_state = {
        "state": state,
        "item_id": item_id,
        "title": title or view["title"],
        "position_s": round(float(position_s or 0.0), 1),
        "seconds": seconds if seconds is not None else view.get("audio_seconds"),
        "at": _now().isoformat() + "Z",
    }
    with _get_session(cfg.db_dsn) as db:
        row = db.get(Device, device_id)
        if row is None:
            raise MediaError("unknown device", status_code=404)
        row.media_state = media_state
        device_name = row.name
    from pawn_server.core import player  # noqa: PLC0415

    try:
        player.device_report(
            cfg,
            device_id,
            device_name,
            item_id=item_id,
            position_s=float(position_s or 0.0),
            state_name=state,
        )
    except Exception as exc:  # noqa: BLE001 — the report itself is stored
        logger.warning("media: shared queue not updated: %s", exc)
    return media_state


def record_player_report(
    cfg: Any,
    device_id: str,
    *,
    key: str,
    position_s: float,
    playing: bool,
    finished: bool = False,
) -> dict[str, Any]:
    """A report from a device that follows the shared queue: moves the queue
    (:func:`player.report`) and keeps the device's "now playing" state."""
    from pawn_server.core import player  # noqa: PLC0415

    out = player.report(
        cfg,
        player.DEVICE_PREFIX + device_id,
        key=key,
        position_s=position_s,
        playing=playing,
        finished=finished,
    )
    if not out["accepted"]:
        return out
    now = next((e for e in player.state(cfg)["entries"] if e["key"] == key), None)
    with _get_session(cfg.db_dsn) as db:
        row = db.get(Device, device_id)
        if row is not None and now is not None:
            row.media_state = {
                "state": "finished" if finished else "playing" if playing else "paused",
                "item_id": now["item_id"],
                "title": now["title"],
                "position_s": round(float(position_s or 0.0), 1),
                "seconds": now["seconds"],
                "at": _now().isoformat() + "Z",
            }
    return out


def device_media_state(cfg: Any, device_id: str) -> Optional[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(Device, device_id)
        return dict(row.media_state) if row is not None and row.media_state else None


def now_playing(cfg: Any, device: str = "auto") -> dict[str, Any]:
    """``{device, state}`` for a device (id/name/auto among media players)."""
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    _, fresh = _devices_cfg(cfg)
    target = dc.resolve_device(cfg.db_dsn, device or "auto", tool="media_play", fresh_s=fresh)
    return {"device": target.name, "device_id": target.id, "state": target.media_state or None}


def describe_state(info: dict[str, Any]) -> str:
    state = info.get("state") or {}
    if not state:
        return f"Nothing has played on {info.get('device')} yet."
    pos = float(state.get("position_s") or 0.0)
    total = float(state.get("seconds") or 0.0)
    where = f" at {int(pos // 60)}:{int(pos % 60):02d}"
    if total:
        where += f" of {int(total // 60)}:{int(total % 60):02d}"
    return (
        f"{info.get('device')}: {state.get('state')} — {state.get('title')}"
        f" [{state.get('item_id')}]{where} (reported {state.get('at')})"
    )


# ── narrate, then play ───────────────────────────────────────────────────────


def request_narration(cfg: Any, item_id: str, *, device_id: str = "", lang: str = "") -> None:
    """Ask for a narration of ``item_id``; when ``device_id`` is set, it is
    played there (appended to the queue) once ready. The server's media loop
    runs it, so CliTool processes can ask too."""
    view = library.get_item(cfg.db_dsn, item_id)
    if device_id:
        library.set_pending_play(
            cfg, item_id, {"device_id": device_id, "mode": "append", "lang": lang or "en"}
        )
    status = str(view.get("narration_status") or "")
    if status in _NARRATING or status.startswith("speaking"):
        return
    library.set_narration_status(cfg, item_id, "queued", log="[listen] queued for playback")


def after_narration(cfg: Any, item_id: str, view: dict[str, Any]) -> None:
    """Called when a narration ends: play it where it was asked for."""
    pending = library.take_pending_play(cfg, item_id)
    if not pending or not pending.get("device_id"):
        return
    device = str(pending["device_id"])
    if device == "portal":  # asked for on screen: it joins the shared queue
        from pawn_server.core import player  # noqa: PLC0415

        try:
            if view.get("audio_path"):
                player.edit(cfg, "add", item_ids=[view["id"]], by="agent")
        except Exception as exc:  # noqa: BLE001
            logger.info("media: could not queue narration of %s: %s", item_id, exc)
        return
    try:
        if view.get("narration_status") == "done" and view.get("audio_path"):
            _share(cfg, device, [{"item_id": view["id"]}], append=True)
            queue_play(
                cfg,
                [track(cfg, view)],
                device=device,
                mode=str(pending.get("mode") or "append"),
                say=_t(str(pending.get("lang") or "en"))["ready"].format(title=view["title"]),
            )
        else:
            from pawn_server.core import device_commands as dc  # noqa: PLC0415

            text = _t(str(pending.get("lang") or "en"))["failed"].format(title=view["title"])
            dc.queue_command(
                cfg.db_dsn,
                "speak",
                {"text": text[:500]},
                device=device,
                ttl_s=300.0,
            )
    except Exception as exc:  # noqa: BLE001 — the device went away; nothing to play on
        logger.info("media: could not deliver narration of %s to %s: %s", item_id, device, exc)


def _queued_for_play(cfg: Any) -> list[str]:
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).filter(LibraryItem.narration_status == "queued").all()
        return [r.id for r in rows if (r.media_meta or {}).get("pending_play")]


def narrate_queued(cfg: Any, *, narrate: Optional[Callable[[Any, str], Any]] = None) -> int:
    """Narrate every item queued for playback (one at a time). Returns the count."""
    if narrate is None:
        from pawn_server.core.narration import narrate_item  # noqa: PLC0415

        def narrate(c: Any, i: str) -> Any:
            return narrate_item(c, i)

    done = 0
    for item_id in _queued_for_play(cfg):
        narrate(cfg, item_id)  # narrate_item calls after_narration itself
        done += 1
    return done


async def run_media_loop(cfg: Any, *, interval_s: float = 5.0) -> None:
    """Work narrations queued for playback (``pawn-server serve``)."""
    if not getattr(getattr(cfg, "library", None), "enabled", True):
        return
    await asyncio.sleep(3)
    while True:
        try:
            await asyncio.to_thread(narrate_queued, cfg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — db hiccup: next pass
            logger.warning("media loop: %s", exc)
        await asyncio.sleep(interval_s)
