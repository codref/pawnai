"""Sources API (``/v1/portal/sources``) — docs/plans/SOURCES.md.

* ``GET  /claims?url=`` — which resolver handles a link (cheap, no fetch);
* ``POST /resolve`` — the bundle for a link (metadata only, cached 15 min);
* ``POST /save`` — save it in the background (job kind ``source_save``).
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import sources
from pawn_server.core.sources.bundle import SourceError


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=4000)
    # Pick one of the candidates an earlier resolve returned.
    guid: str = Field(default="", max_length=2000)
    feed_url: str = Field(default="", max_length=4000)
    fresh: bool = False


class SaveRequest(ResolveRequest):
    collection: str = Field(default="", max_length=200)
    tags: list[str] = Field(default_factory=list, max_length=30)
    conversation: Optional[str] = Field(default=None, max_length=300)


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/sources", tags=["sources"], dependencies=[Depends(require_token)]
    )

    @router.get("/claims")
    def claims(
        url: str = Query(min_length=1, max_length=4000), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return {"resolver": sources.claims(url, cfg)}

    @router.post("/resolve")
    async def resolve(body: ResolveRequest, cfg: Any = Depends(get_cfg)) -> dict:
        try:
            bundle = await asyncio.to_thread(
                sources.resolve,
                body.url,
                cfg,
                fresh=body.fresh,
                guid=body.guid,
                feed_url=body.feed_url,
            )
        except SourceError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        return {"bundle": bundle.to_dict()}

    @router.post("/save", status_code=202)
    async def save(body: SaveRequest, cfg: Any = Depends(get_cfg)) -> Any:
        from pawn_server.core.jobs import create_source_save_job, serialize_job  # noqa: PLC0415

        try:
            bundle = await asyncio.to_thread(
                sources.resolve, body.url, cfg, guid=body.guid, feed_url=body.feed_url
            )
        except SourceError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        if bundle.unavailable:
            raise HTTPException(422, bundle.unavailable)
        if not bundle.ready:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "pick an episode first",
                    "bundle": bundle.to_dict(),
                },
            )
        saved = bundle.meta.get("saved_item_id")
        if saved:
            from pawn_server.core import library  # noqa: PLC0415

            return {"job": None, "item": library.get_item(cfg.db_dsn, saved), "created": False}
        row = await create_source_save_job(
            cfg,
            url=body.url,
            title=bundle.title,
            guid=body.guid,
            feed_url=body.feed_url,
            collection=body.collection,
            tags=body.tags,
            conversation=body.conversation,
            origin={"kind": "portal"},
        )
        return {"job": serialize_job(row), "bundle": bundle.to_dict()}

    return router
