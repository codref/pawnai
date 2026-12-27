"""Player API (``/v1/portal/player``) — docs/LIBRARY.md#player.

The portal's side of the shared queue in :mod:`pawn_server.core.player`: read
it, edit it, take it over, report the position, and follow it over SSE.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pawn_server.core import library, player

#: How often the stream looks at the queue row.
_POLL_S = 0.8


class QueueEdit(BaseModel):
    op: str
    rev: Optional[int] = None
    client_id: str = Field(default="", max_length=80)
    item_ids: list[str] = Field(default_factory=list, max_length=player.MAX_ENTRIES)
    keys: list[str] = Field(default_factory=list, max_length=player.MAX_ENTRIES)
    key: str = ""
    before: str = ""
    index: int = 0
    play: bool = False
    value: str = ""


class Control(BaseModel):
    op: str
    client_id: str = Field(default="", max_length=80)
    key: str = ""
    seconds: str = Field(default="", max_length=20)


class Claim(BaseModel):
    client_id: str = Field(min_length=1, max_length=80)
    name: str = Field(default="portal", max_length=60)
    play: bool = True


class Report(BaseModel):
    client_id: str = Field(min_length=1, max_length=80)
    key: str
    position_s: float = 0.0
    playing: bool = False
    finished: bool = False


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (player.PlayerError, library.LibraryError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def state_stream(
    cfg: Any, client_id: str, name: str, max_seconds: float = 0.0
) -> StreamingResponse:
    """SSE ``event: state``: the queue now, then whenever it changes. The
    client counts as listening while this runs."""
    keepalive = float(getattr(cfg.api, "stream_keepalive_seconds", 10.0) or 10.0)

    async def _gen() -> AsyncIterator[str]:
        last = ""
        started = beat = time.monotonic()
        seen: Optional[float] = None
        try:
            while True:
                now = time.monotonic()
                if seen is None or now - seen >= player.CLIENT_TTL_S / 4:
                    await asyncio.to_thread(player.touch, cfg, client_id, name)
                    seen = now
                current = await asyncio.to_thread(player.state, cfg)
                # Cover links aside, compare what a client would act on.
                text = json.dumps(current)
                if text != last:
                    yield f"event: state\ndata: {text}\n\n"
                    last, beat = text, now
                elif now - beat >= keepalive:
                    yield ": keep-alive\n\n"
                    beat = now
                if max_seconds and now - started >= max_seconds:
                    return
                await asyncio.sleep(_POLL_S)
        except asyncio.CancelledError:
            # The device went away: from now on it needs commands again.
            if client_id.startswith(player.DEVICE_PREFIX):
                await asyncio.shield(asyncio.to_thread(player.leave, cfg, client_id))
            raise

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/player", tags=["player"], dependencies=[Depends(require_token)]
    )

    @router.get("")
    async def state(cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(player.state, cfg)

    @router.post("/queue")
    async def queue(body: QueueEdit, cfg: Any = Depends(get_cfg)) -> dict:
        args = body.model_dump(exclude={"op", "client_id"})
        return await _call(player.edit, cfg, body.op, by=body.client_id, **args)

    @router.post("/control")
    async def control(body: Control, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            player.control, cfg, body.op, by=body.client_id, key=body.key, seconds=body.seconds
        )

    @router.post("/claim")
    async def claim(body: Claim, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(player.claim, cfg, body.client_id, body.name, play=body.play)

    @router.post("/report")
    async def report(body: Report, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            player.report,
            cfg,
            body.client_id,
            key=body.key,
            position_s=body.position_s,
            playing=body.playing,
            finished=body.finished,
        )

    @router.get("/stream")
    async def stream(
        client_id: str = Query(default="", max_length=80),
        name: str = Query(default="", max_length=60),
        max_seconds: float = Query(default=0.0, ge=0.0, le=3600.0),
        cfg: Any = Depends(get_cfg),
    ) -> StreamingResponse:
        """``event: state`` whenever the queue changes, from any process."""
        return state_stream(cfg, client_id, name, max_seconds)

    return router
