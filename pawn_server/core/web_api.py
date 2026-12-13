"""Browser companion API (``/v1/web/*``) — see docs/BROWSER_COMPANION.md.

Notes on web pages (portal annotations with ``target_kind: web``) and the
"this page" summary the extension's rail shows.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import web_notes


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


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except web_notes.WebNoteError as exc:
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

    return router
