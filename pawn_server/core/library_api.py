"""Library API (``/v1/portal/library``) — docs/LIBRARY.md.

Save articles from the reader, list and filter them for the Library console,
edit one or many (with undo), resolve duplicates, rename/merge tags, order
collections, check links, and run enrich / narration in the background. The
logic lives in :mod:`pawn_server.core.library`; this module only adapts it
to HTTP and runs slow work off the request.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import books, library, playlists

logger = logging.getLogger(__name__)

#: At most this many enrich/narrate calls run at once (bulk re-enrich queues).
_SLOTS = threading.Semaphore(2)
_TASKS: set[asyncio.Task] = set()


class SaveRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=4000)
    origin: Optional[dict[str, Any]] = None
    selection: str = Field(default="", max_length=20_000)
    # The rendered page from the browser companion (logged-in / intranet
    # pages): when set it is extracted here and the page is not fetched.
    html: str = Field(default="", max_length=2_000_000)
    title: str = Field(default="", max_length=500)
    narrate: bool = False
    # Narration language for ``narrate`` ("" = library.narration_language / article's).
    lang: str = Field(default="", max_length=16)
    # Narration voice ``engine:name`` ("" = library.voices / default_voice).
    voice: str = Field(default="", max_length=80)


class NarrateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lang: str = Field(default="", max_length=16)
    voice: str = Field(default="", max_length=80)


class PatchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None
    status: Optional[str] = None
    tags: Optional[list[str]] = None
    collection: Optional[str] = None
    position: Optional[float] = None
    accept_tags: bool = False
    artist: Optional[str] = None
    album: Optional[str] = None
    filename: Optional[str] = None
    rename_files: bool = True


class BulkRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ids: list[str] = Field(min_length=1, max_length=2000)
    op: str
    args: dict[str, Any] = Field(default_factory=dict)


class UndoRequest(BaseModel):
    token: str


class MergeRequest(BaseModel):
    keep: str
    ids: list[str] = Field(min_length=2)


class TagRenameRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")
    to: str = ""


class CollectionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=80)
    new_name: str = ""
    position: Optional[float] = None
    color: Optional[str] = None


class CheckRequest(BaseModel):
    ids: Optional[list[str]] = None


class PlaylistCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    color: str = Field(default="", max_length=20)
    item_ids: list[str] = Field(default_factory=list, max_length=2000)


class PlaylistPatch(BaseModel):
    name: Optional[str] = Field(default=None, max_length=80)
    color: Optional[str] = Field(default=None, max_length=20)
    position: Optional[float] = None


class PlaylistAdd(BaseModel):
    item_ids: list[str] = Field(min_length=1, max_length=2000)
    # Entry to insert after; "" = the top, omitted = the end.
    after: Optional[str] = None


class PlaylistRemove(BaseModel):
    entry_ids: list[str] = Field(min_length=1, max_length=2000)


class PlaylistMove(BaseModel):
    after: str = ""


def _with_cover(cfg: Any, item: dict[str, Any]) -> dict[str, Any]:
    from pawn_server.core import media  # noqa: PLC0415

    item["cover_url"] = media.cover_path(cfg, item["id"]) if item.get("cover") else ""
    return item


def _playlist_view(cfg: Any, found: dict[str, Any]) -> dict[str, Any]:
    from pawn_server.core import media  # noqa: PLC0415

    first = found.get("cover_item_id")
    found["cover_url"] = media.cover_path(cfg, first) if first else ""
    for entry in found.get("entries") or []:
        _with_cover(cfg, entry["item"])
    return found


def _slot(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with _SLOTS:
        return fn(*args, **kwargs)


def spawn(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Run ``fn`` in a worker thread after the response (best effort)."""

    async def run() -> None:
        try:
            await asyncio.to_thread(_slot, fn, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — recorded on the item by fn
            logger.info("library: background %s failed: %s", getattr(fn, "__name__", fn), exc)

    try:
        task = asyncio.get_running_loop().create_task(run())
    except RuntimeError:
        return
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


def _narrate(cfg: Any, item_id: str, lang: str = "", voice: str = "") -> Any:
    from pawn_server.core import narration  # noqa: PLC0415

    return narration.narrate_item(cfg, item_id, lang=lang, voice=voice)


def _narrate_args(cfg: Any, lang: Any, voice: Any = "") -> tuple[str, str]:
    """Validated ``(lang, voice)`` for a narration request (422 otherwise)."""
    from pawn_server.core import narration  # noqa: PLC0415

    try:
        code = narration.check_lang(str(lang or ""), cfg)
        return code, narration.check_voice(cfg, str(voice or ""), code)
    except narration.NarrationError as exc:
        raise HTTPException(422, str(exc)) from exc


def voices_payload(cfg: Any) -> dict[str, Any]:
    """Languages, engines and voices for the Listen menu."""
    from pawn_core import tts_engines as te  # noqa: PLC0415
    from pawn_server.core import narration, voices  # noqa: PLC0415

    engines = te.available_engines(cfg)
    langs = narration.speakable(cfg)
    out_voices: list[dict[str, Any]] = []
    for code, names in te.KOKORO_VOICES.items():
        for name in names:
            out_voices.append(
                {"id": f"kokoro:{name}", "engine": "kokoro", "name": name, "languages": [code]}
            )
    if "xtts" in engines:
        speaker = str(getattr(te.xtts_cfg(cfg), "speaker", "") or "")
        if speaker:
            out_voices.append(
                {
                    "id": f"xtts:@{speaker}",
                    "engine": "xtts",
                    "name": speaker,
                    "languages": list(te.XTTS_LANGS),
                }
            )
        for v in voices.list_voices(cfg):
            out_voices.append(
                {
                    "id": f"xtts:{v['name']}",
                    "engine": "xtts",
                    "name": v["name"],
                    "languages": list(te.XTTS_LANGS),
                    "cloned": True,
                    "note": v.get("note", ""),
                }
            )
    default = narration._base(cfg.library.narration_language)
    return {
        "languages": [
            {
                "code": c,
                "name": narration.LANG_NAMES.get(c, c),
                "engines": [e for e in engines if c in te.engine_langs(e)],
            }
            for c in langs
        ],
        "default": default if default in langs else "",
        "summary": cfg.library.summary_language or "auto",
        "engines": engines,
        "voices": out_voices,
        "per_language": dict(cfg.library.voices or {}),
        "default_voice": cfg.library.default_voice or "",
    }


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except library.LibraryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/library",
        tags=["library"],
        dependencies=[Depends(require_token)],
    )

    def cfg_dep() -> Any:
        cfg = get_cfg()
        if not getattr(getattr(cfg, "library", None), "enabled", True):
            raise HTTPException(404, "the library is off (library.enabled)")
        return cfg

    @router.get("")
    async def list_items(
        q: str = "",
        shelf: str = "all",
        tag: str = "",
        collection: str = "",
        sort: str = "saved",
        desc: bool = True,
        limit: int = Query(default=500, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
        cfg: Any = Depends(cfg_dep),
    ) -> dict:
        found = await _call(
            library.list_items,
            cfg,
            q=q,
            shelf=shelf,
            tag=tag,
            collection=collection,
            sort=sort,
            desc=desc,
            limit=limit,
            offset=offset,
        )
        for item in found["items"]:
            _with_cover(cfg, item)
        return found

    # Playlists (declared before /{item_id} so the paths are not read as ids).

    @router.get("/playlists")
    async def playlist_list(cfg: Any = Depends(cfg_dep)) -> dict:
        found = await _call(playlists.list_playlists, cfg)
        return {"playlists": [_playlist_view(cfg, p) for p in found]}

    @router.post("/playlists")
    async def playlist_create(body: PlaylistCreate, cfg: Any = Depends(cfg_dep)) -> dict:
        found = await _call(
            playlists.create, cfg, body.name, color=body.color, item_ids=body.item_ids
        )
        return _playlist_view(cfg, found)

    @router.get("/playlists/{playlist_id}")
    async def playlist_get(playlist_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        return _playlist_view(cfg, await _call(playlists.get, cfg, playlist_id))

    @router.patch("/playlists/{playlist_id}")
    async def playlist_patch(
        playlist_id: str, body: PlaylistPatch, cfg: Any = Depends(cfg_dep)
    ) -> dict:
        found = await _call(
            playlists.update, cfg, playlist_id, **body.model_dump(exclude_unset=True)
        )
        return _playlist_view(cfg, found)

    @router.delete("/playlists/{playlist_id}")
    async def playlist_delete(playlist_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(playlists.delete, cfg, playlist_id)

    @router.post("/playlists/{playlist_id}/entries")
    async def playlist_add(
        playlist_id: str, body: PlaylistAdd, cfg: Any = Depends(cfg_dep)
    ) -> dict:
        found = await _call(playlists.add, cfg, playlist_id, body.item_ids, after=body.after)
        return _playlist_view(cfg, found)

    @router.post("/playlists/{playlist_id}/entries/remove")
    async def playlist_remove(
        playlist_id: str, body: PlaylistRemove, cfg: Any = Depends(cfg_dep)
    ) -> dict:
        found = await _call(playlists.remove, cfg, playlist_id, body.entry_ids)
        return _playlist_view(cfg, found)

    @router.patch("/playlists/{playlist_id}/entries/{entry_id}")
    async def playlist_move(
        playlist_id: str, entry_id: str, body: PlaylistMove, cfg: Any = Depends(cfg_dep)
    ) -> dict:
        found = await _call(playlists.move, cfg, playlist_id, entry_id, after=body.after)
        return _playlist_view(cfg, found)

    @router.get("/counts")
    async def counts(cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.counts, cfg)

    @router.get("/lookup")
    async def lookup(url: str = Query(min_length=1), cfg: Any = Depends(cfg_dep)) -> dict:
        item = await _call(library.find_by_url, cfg.db_dsn, url)
        return {"item": item}

    @router.post("")
    async def save(body: SaveRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        """Save the page at ``url`` (the reader's cached read is reused), or
        the ``html`` the browser companion sent for it."""
        from pawn_server.core import link_preview as lp  # noqa: PLC0415

        lang, voice = _narrate_args(cfg, body.lang, body.voice) if body.narrate else ("", "")
        try:
            if body.html.strip():
                read = await asyncio.to_thread(
                    lp.read_supplied, body.url, html=body.html, title=body.title
                )
            else:
                read = await asyncio.to_thread(lp.read_page, body.url, cfg=cfg)
        except lp.PreviewError as exc:
            raise HTTPException(422, str(exc)) from exc
        item, created = await _call(
            library.save, cfg, read, origin=body.origin, selection=body.selection
        )
        if cfg.library.auto_enrich and (created or item["enrich_status"] in ("pending", "failed")):
            spawn(library.enrich, cfg, item["id"])
        if body.narrate or (created and cfg.library.auto_narrate):
            spawn(_narrate, cfg, item["id"], lang, voice)
        return {"item": item, "created": created}

    @router.post("/upload")
    async def upload(
        file: UploadFile = File(...),
        collection: str = Form(default=""),
        tags: str = Form(default=""),
        title: str = Form(default=""),
        cfg: Any = Depends(cfg_dep),
    ) -> dict:
        """Add an audio file (music, a podcast, a recording to keep) as a
        library ``audio`` item. It is stored as is and never transcribed."""
        limit = int(getattr(cfg.library, "max_upload_mb", 300) or 300) * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"file is larger than {limit // (1024 * 1024)} MB")
        item, created = await _call(
            library.add_audio_item,
            cfg,
            data,
            file.filename or "upload.mp3",
            title=title,
            collection=collection,
            tags=[t.strip() for t in tags.split(",") if t.strip()],
        )
        return {"item": item, "created": created}

    @router.get("/duplicates")
    async def duplicates(cfg: Any = Depends(cfg_dep)) -> dict:
        return {"groups": await _call(library.duplicates, cfg)}

    @router.post("/merge")
    async def merge(body: MergeRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        return {"item": await _call(library.merge, cfg, body.keep, body.ids)}

    @router.post("/bulk")
    async def bulk(body: BulkRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        lang, voice = (
            _narrate_args(cfg, body.args.get("lang"), body.args.get("voice"))
            if body.op == "narrate"
            else ("", "")
        )
        out = await _call(library.bulk, cfg, body.ids, body.op, body.args)
        if body.op == "enrich":
            for item_id in body.ids:
                spawn(library.enrich, cfg, item_id)
        elif body.op == "narrate":
            for item_id in body.ids:
                spawn(_narrate, cfg, item_id, lang, voice)
        return out

    @router.post("/undo")
    async def undo(body: UndoRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.undo, cfg, body.token)

    @router.get("/tags")
    async def tags(suggest: bool = False, cfg: Any = Depends(cfg_dep)) -> dict:
        info = await _call(library.counts, cfg)
        out: dict[str, Any] = {"tags": info["tags"], "rejected": library.rejected_tags(cfg)}
        if suggest:
            out["merges"] = await _call(library.suggest_tag_merges, cfg)
        return out

    @router.post("/tags/rename")
    async def rename_tag(body: TagRenameRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.rename_tag, cfg, body.from_, body.to)

    @router.get("/collections")
    async def collections(cfg: Any = Depends(cfg_dep)) -> dict:
        info = await _call(library.counts, cfg)
        return {"collections": info["collections"]}

    @router.post("/collections")
    async def upsert_collection(body: CollectionRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(
            library.upsert_collection,
            cfg,
            body.name,
            new_name=body.new_name,
            position=body.position,
            color=body.color,
        )

    @router.delete("/collections/{name}")
    async def delete_collection(name: str, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.delete_collection, cfg, name)

    @router.post("/check")
    async def check(body: CheckRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        spawn(library.check_links, cfg, body.ids)
        return {"queued": len(body.ids) if body.ids else "all"}

    @router.get("/voices")
    async def voices_list(cfg: Any = Depends(cfg_dep)) -> dict:
        """Narration languages, engines and voices (cloned XTTS voices included)."""
        return await _call(voices_payload, cfg)

    @router.get("/languages")
    async def languages(cfg: Any = Depends(cfg_dep)) -> dict:
        """Alias of ``/voices`` (older portals read ``languages`` and ``default``)."""
        return await _call(voices_payload, cfg)

    @router.get("/{item_id}")
    async def get_item(item_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.read_note, cfg, item_id)

    @router.get("/{item_id}/parts")
    async def book_parts(item_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        """A book's contents and the user's marks, without its text."""
        return await _call(books.outline, cfg, item_id)

    @router.get("/{item_id}/parts/{part}")
    async def book_part(item_id: str, part: int, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(books.part_text, cfg, item_id, part)

    @router.patch("/{item_id}")
    async def patch_item(item_id: str, body: PatchRequest, cfg: Any = Depends(cfg_dep)) -> dict:
        return await _call(library.patch, cfg, item_id, body.model_dump(exclude_unset=True))

    @router.delete("/{item_id}")
    async def delete_item(item_id: str, confirm: bool = False, cfg: Any = Depends(cfg_dep)) -> dict:
        return {"deleted": await _call(library.delete, cfg, [item_id], confirm=confirm)}

    @router.post("/{item_id}/enrich")
    async def enrich(item_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        await _call(library.get_item, cfg.db_dsn, item_id)
        spawn(library.enrich, cfg, item_id)
        return {"queued": True}

    @router.post("/{item_id}/reread")
    async def reread(item_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        """Read the page again (skipping the cache) and refresh the article."""
        from pawn_server.core import link_preview as lp  # noqa: PLC0415

        item = await _call(library.get_item, cfg.db_dsn, item_id)
        if item["kind"] == "book":
            raise HTTPException(422, "a book is read from the e-reader's file")
        url = item["source_url"] or item["url"]
        try:
            read = await asyncio.to_thread(
                lp.read_page,
                url,
                cfg=cfg,
                fresh=True,
                tor=item["origin"].get("via") == "tor",
            )
        except lp.PreviewError as exc:
            raise HTTPException(422, str(exc)) from exc
        view, _ = await _call(library.save, cfg, read)
        return {"item": view}

    @router.post("/{item_id}/narrate")
    async def narrate(
        item_id: str, body: Optional[NarrateRequest] = None, cfg: Any = Depends(cfg_dep)
    ) -> dict:
        """Narrate one item; ``{"lang": "it", "voice": "xtts:davide"}`` pick the
        language and voice for this run."""
        lang, voice = _narrate_args(cfg, body.lang if body else "", body.voice if body else "")
        if (await _call(library.get_item, cfg.db_dsn, item_id))["kind"] == "book":
            raise HTTPException(422, "a whole book is not narrated")
        await _call(library.set_narration_status, cfg, item_id, "queued")
        spawn(_narrate, cfg, item_id, lang, voice)
        return {"queued": True, "lang": lang, "voice": voice}

    @router.get("/{item_id}/media")
    async def media_link(item_id: str, cfg: Any = Depends(cfg_dep)) -> dict:
        """A signed, Range-served URL of the item's audio (``/v1/media/…``), so
        players stream long tracks instead of downloading them whole."""
        from pawn_server.core import media  # noqa: PLC0415

        item = await _call(library.get_item, cfg.db_dsn, item_id)
        if not item["audio_path"]:
            raise HTTPException(404, "no audio yet")
        return {"url": media.media_path(cfg, item_id)}

    @router.get("/{item_id}/audio")
    async def audio(item_id: str, cfg: Any = Depends(cfg_dep)) -> Response:
        item = await _call(library.get_item, cfg.db_dsn, item_id)
        if not item["audio_path"]:
            raise HTTPException(404, "no narration yet")
        store = library._store(cfg)
        try:
            data = await asyncio.to_thread(store.read_bytes, item["audio_path"])
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(404, f"audio not found: {exc}") from exc
        return Response(
            content=bytes(data),
            media_type="audio/wav" if item["audio_path"].endswith(".wav") else "audio/mpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    return router
