"""Browser companion API (``/v1/web/*``) — see docs/BROWSER_COMPANION.md.

Notes on web pages (portal annotations with ``target_kind: web``), the
"this page" summary the extension's rail shows, and the browsing history
(Trail: visits, page text, search, forget; ``web_trail.py``).
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import web_notes, web_trail


class ImageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_base64: str = Field(min_length=1)
    media_type: str = "image/png"


class NoteCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=4000)
    title: str = Field(default="", max_length=1000)
    anchor: Optional[dict[str, Any]] = None
    body_md: str = Field(default="", max_length=web_notes.MAX_BODY)
    tags: list[str] = Field(default_factory=list)
    color: Optional[str] = None
    image: Optional[ImageIn] = None


class NotePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body_md: Optional[str] = Field(default=None, max_length=web_notes.MAX_BODY)
    tags: Optional[list[str]] = None
    color: Optional[str] = None


class VisitIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=1, max_length=4000)
    title: str = Field(default="", max_length=1000)
    visited_at: Any
    left_at: Any = None
    dwell_s: int = Field(default=0, ge=0)
    referrer: str = Field(default="", max_length=4000)
    transition: str = Field(default="", max_length=40)
    device: str = Field(default="", max_length=120)


class VisitsIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    visits: list[VisitIn] = Field(default_factory=list, max_length=web_trail.MAX_BATCH)


class PageTextIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=4000)
    title: str = Field(default="", max_length=1000)
    html: str = Field(default="", max_length=3_000_000)
    text: str = Field(default="", max_length=500_000)


class ForgetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str = Field(default="", max_length=300)
    date_from: Optional[str] = Field(default=None, alias="from")
    date_to: Optional[str] = Field(default=None, alias="to")


def _range(date_from: Optional[str], date_to: Optional[str]) -> tuple[Any, Any]:
    start = web_trail.parse_time(date_from) if date_from else None
    end = web_trail.parse_time(date_to) if date_to else None
    if (date_from and start is None) or (date_to and end is None):
        raise HTTPException(status_code=422, detail="from / to must be ISO timestamps")
    return start, end


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (web_notes.WebNoteError, web_trail.TrailError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/web", tags=["web"], dependencies=[Depends(require_token)])

    @router.get("/page")
    async def page(url: str = Query(min_length=1), cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(web_notes.page_summary, cfg, url)

    @router.get("/notes")
    async def notes(
        url: str = Query(default=""),
        q: str = Query(default=""),
        limit: int = Query(default=50, ge=1, le=500),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        if url:
            return {"notes": await _call(web_notes.notes_for_page, cfg, url)}
        return {"notes": await _call(web_notes.recent_notes, cfg, limit=limit, q=q)}

    @router.post("/notes", status_code=201)
    async def create(body: NoteCreate, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            web_notes.create_note,
            cfg,
            url=body.url,
            title=body.title,
            anchor=body.anchor,
            body_md=body.body_md,
            tags=body.tags,
            color=body.color,
            image=body.image.model_dump() if body.image else None,
        )

    @router.patch("/notes/{note_id}")
    async def patch(note_id: str, body: NotePatch, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            web_notes.update_note,
            cfg,
            note_id,
            body_md=body.body_md,
            tags=body.tags,
            color=body.color,
        )

    @router.delete("/notes/{note_id}", status_code=204)
    async def delete(note_id: str, cfg: Any = Depends(get_cfg)) -> None:
        await _call(web_notes.delete_note, cfg, note_id)

    # ── Trail (browsing history) ──────────────────────────────────────────

    @router.get("/trail/config")
    async def trail_config(cfg: Any = Depends(get_cfg)) -> dict:
        return web_trail.client_config(cfg)

    @router.post("/visits")
    async def visits(body: VisitsIn, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(web_trail.record_visits, cfg, [v.model_dump() for v in body.visits])

    @router.get("/visits")
    async def list_visits(
        date_from: Optional[str] = Query(default=None, alias="from"),
        date_to: Optional[str] = Query(default=None, alias="to"),
        domain: str = Query(default=""),
        q: str = Query(default=""),
        limit: int = Query(default=300, ge=1, le=2000),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        start, end = _range(date_from, date_to)
        rows = await _call(
            web_trail.list_visits, cfg, date_from=start, date_to=end, domain=domain, q=q, limit=limit
        )
        return {"visits": rows}

    @router.post("/pages/text")
    async def page_text(
        body: PageTextIn, background: BackgroundTasks, cfg: Any = Depends(get_cfg)
    ) -> dict:
        got = await _call(
            web_trail.ingest_text, cfg, url=body.url, title=body.title, html=body.html, text=body.text
        )
        if got.get("changed"):
            background.add_task(asyncio.to_thread, web_trail.index_page, cfg, got["page_id"])
        return got

    @router.get("/search")
    async def search(
        q: str = Query(default=""),
        date_from: Optional[str] = Query(default=None, alias="from"),
        date_to: Optional[str] = Query(default=None, alias="to"),
        domain: str = Query(default=""),
        limit: int = Query(default=20, ge=1, le=100),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        start, end = _range(date_from, date_to)
        pages = await _call(
            web_trail.search, cfg, q, date_from=start, date_to=end, domain=domain, limit=limit
        )
        return {"pages": pages}

    @router.get("/pages/{page_id}")
    async def page_show(page_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(web_trail.get_page, cfg, page_id)

    @router.delete("/pages/{page_id}", status_code=204)
    async def page_delete(page_id: str, cfg: Any = Depends(get_cfg)) -> None:
        await _call(web_trail.delete_page, cfg, page_id)

    @router.post("/forget")
    async def forget(body: ForgetIn, cfg: Any = Depends(get_cfg)) -> dict:
        start, end = _range(body.date_from, body.date_to)
        return await _call(web_trail.forget, cfg, domain=body.domain, date_from=start, date_to=end)

    return router
