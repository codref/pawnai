"""HTTP routes for Pawn Reader (``/v1/devices/{id}/reader/*``), docs/READER.md.

A reader is paired with a short code from the portal and gets a device token
that opens these routes only. Missing things answer 410, never 404: the IP
guard bans an address after repeated 404s, and a sync may well ask for
several articles deleted meanwhile.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import books, devices, library, reader_sync

_bearer = HTTPBearer(auto_error=False)


class PairRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    code: str = Field(min_length=1, max_length=20)
    name: str = Field(default="", max_length=80)
    platform: str = Field(default="", max_length=40)


class IdsRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


class ChangesRequest(BaseModel):
    changes: list[dict[str, Any]] = Field(max_length=reader_sync.MAX_OPS)


class NarrateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lang: str = Field(default="", max_length=16)
    voice: str = Field(default="", max_length=80)


class BoardRequest(BaseModel):
    annotation_id: str = Field(min_length=1, max_length=64)


class PartRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    markdown: str = Field(max_length=books.MAX_PART_CHARS)
    page_starts: Optional[list[int]] = Field(default=None, max_length=2000)


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (reader_sync.ReaderError, library.LibraryError) as exc:
        code = 410 if exc.status_code == 404 else exc.status_code
        raise HTTPException(status_code=code, detail=str(exc)) from exc


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., None]) -> APIRouter:
    router = APIRouter(tags=["reader"])

    async def reader(
        device_id: str,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
        cfg: Any = Depends(get_cfg),
    ) -> str:
        token = credentials.credentials if credentials else None
        ok = await asyncio.to_thread(
            devices.authenticate, cfg.db_dsn, device_id, token, scope="reader"
        )
        if not ok:
            raise HTTPException(status_code=401, detail="This reader is not paired")
        if not getattr(getattr(cfg, "library", None), "enabled", True):
            raise HTTPException(status_code=503, detail="the library is off (library.enabled)")
        return device_id

    # ── pairing ──────────────────────────────────────────────────────────────

    @router.post("/v1/portal/reader/pair-code", dependencies=[Depends(require_token)])
    async def pair_code(cfg: Any = Depends(get_cfg)) -> dict:
        """A code to type on the e-reader, good once and for ten minutes."""
        return {
            "code": reader_sync.pairing.issue(),
            "expires_in": reader_sync.CODE_TTL_S,
            "fingerprint": await asyncio.to_thread(reader_sync.certificate_fingerprint, cfg),
        }

    @router.post("/v1/devices/pair")
    async def pair(body: PairRequest, cfg: Any = Depends(get_cfg)) -> dict:
        if not reader_sync.pairing.redeem(body.code):
            raise HTTPException(status_code=401, detail="Wrong or expired pairing code")
        return await asyncio.to_thread(
            devices.register_device,
            cfg.db_dsn,
            body.name or "E-reader",
            kind="reader",
            platform=body.platform or None,
        )

    @router.get("/v1/portal/annotations/{annotation_id}/ink", dependencies=[Depends(require_token)])
    async def ink(annotation_id: str, cfg: Any = Depends(get_cfg)) -> Response:
        """The handwriting of an annotation, for the portal."""
        data = await _call(reader_sync.ink_png, cfg, annotation_id)
        return Response(
            data, media_type="image/png", headers={"Cache-Control": "private, no-cache"}
        )

    # ── sync ─────────────────────────────────────────────────────────────────

    base = "/v1/devices/{device_id}/reader"

    @router.get(base + "/manifest")
    async def manifest(device_id: str = Depends(reader), cfg: Any = Depends(get_cfg)) -> dict:
        await asyncio.to_thread(devices.touch, cfg.db_dsn, device_id)
        return await _call(reader_sync.manifest, cfg)

    @router.post(base + "/items", dependencies=[Depends(reader)])
    async def items(body: IdsRequest, cfg: Any = Depends(get_cfg)) -> dict:
        return {"items": await _call(reader_sync.items, cfg, body.ids)}

    @router.post(base + "/annotations", dependencies=[Depends(reader)])
    async def annotations(body: IdsRequest, cfg: Any = Depends(get_cfg)) -> dict:
        return {"annotations": await _call(reader_sync.annotations, cfg, body.ids)}

    @router.post(base + "/changes")
    async def changes(
        body: ChangesRequest, device_id: str = Depends(reader), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return {"results": await _call(reader_sync.apply_changes, cfg, device_id, body.changes)}

    @router.get(base + "/search", dependencies=[Depends(reader)])
    async def search(
        q: str = Query(min_length=1, max_length=300), cfg: Any = Depends(get_cfg)
    ) -> dict:
        """Item ids for the console's query words, in the library's order."""
        found = await _call(library.list_items, cfg, q=q, limit=200)
        return {"ids": [i["id"] for i in found["items"] if i["kind"] == "article"]}

    @router.get(base + "/voices", dependencies=[Depends(reader)])
    async def voices(cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_server.core.library_api import voices_payload  # noqa: PLC0415

        return await _call(voices_payload, cfg)

    @router.get(base + "/boards", dependencies=[Depends(reader)])
    async def boards(cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_server.core import annotation_flow  # noqa: PLC0415

        return {"boards": await _call(annotation_flow.board_names, cfg)}

    @router.post(base + "/boards/{board}", dependencies=[Depends(reader)])
    async def to_board(board: str, body: BoardRequest, cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_server.core import annotation_flow  # noqa: PLC0415

        await _call(annotation_flow.send_to_board, cfg, board, body.annotation_id)
        return {"sent": body.annotation_id}

    @router.get(base + "/books/{ref}/parts", dependencies=[Depends(reader)])
    async def book_parts(ref: str, cfg: Any = Depends(get_cfg)) -> dict:
        """The parts Pawn has, by hash: the reader sends the others."""
        return {"parts": await _call(books.held, cfg, ref)}

    @router.put(base + "/books/{ref}/parts/{part}", dependencies=[Depends(reader)])
    async def book_part(
        ref: str, part: int, body: PartRequest, cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(books.put_part, cfg, ref, part, body.model_dump())

    @router.get(base + "/items/{item_id}", dependencies=[Depends(reader)])
    async def article(item_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(reader_sync.article, cfg, item_id)

    @router.get(base + "/items/{item_id}/image", dependencies=[Depends(reader)])
    async def image(
        item_id: str,
        src: str = Query(min_length=8, max_length=4000),
        width: int = Query(default=1200, ge=200, le=2600),
        gray: bool = True,
        cfg: Any = Depends(get_cfg),
    ) -> Response:
        data = await _call(reader_sync.article_image, cfg, item_id, src, width=width, gray=gray)
        return Response(data, media_type="image/jpeg")

    @router.get(base + "/items/{item_id}/audio", dependencies=[Depends(reader)])
    async def audio(
        item_id: str,
        range_: Optional[str] = Header(default=None, alias="Range"),
        cfg: Any = Depends(get_cfg),
    ) -> StreamingResponse:
        from pawn_server.core import media  # noqa: PLC0415

        try:
            status, mime, headers, body = await asyncio.to_thread(
                media.open_media, cfg, item_id, range_
            )
        except media.MediaError as exc:
            code = 410 if exc.status_code == 404 else exc.status_code
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        return StreamingResponse(body, status_code=status, media_type=mime, headers=headers)

    @router.post(base + "/items/{item_id}/narrate", dependencies=[Depends(reader)])
    async def narrate(
        item_id: str, body: Optional[NarrateRequest] = None, cfg: Any = Depends(get_cfg)
    ) -> dict:
        from pawn_server.core import library_api  # noqa: PLC0415

        want = body or NarrateRequest()
        lang, voice = library_api._narrate_args(cfg, want.lang, want.voice)
        view = await _call(library.get_item, cfg.db_dsn, item_id)
        status = str(view["narration_status"] or "")
        if status not in ("queued", "writing", "loading voice") and not status.startswith(
            "speaking"
        ):
            await _call(library.set_narration_status, cfg, item_id, "queued")
            library_api.spawn(library_api._narrate, cfg, item_id, lang, voice)
        return {"queued": True, "lang": lang, "voice": voice}

    @router.post(base + "/unpair")
    async def unpair(device_id: str = Depends(reader), cfg: Any = Depends(get_cfg)) -> dict:
        await asyncio.to_thread(devices.delete_device, cfg.db_dsn, device_id)
        return {"deleted": device_id}

    return router
