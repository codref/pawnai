"""Drops API (``/v1/portal/drops``) — see docs/PORTAL.md "Drops".

Create a drop, read the day's timeline, edit/nest a drop, accept or reject the
background model's nesting proposal, promote a drop into coworker extraction.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from pawn_agent.tools import drops_impl
from pawn_server.core import drops


class DropCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    extract: bool = False
    source: str = "portal"
    # Reminder: an exact time (ISO; no offset = local) or a phrase to resolve.
    remind_at: Optional[str] = None
    when: Optional[str] = None
    lang: str = "it"


class DropPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    thread_id: Optional[str] = None
    parent_id: Optional[str] = None
    pinned: Optional[bool] = None
    extract: Optional[bool] = None
    # ISO time (no offset = local); null turns the reminder off.
    remind_at: Optional[str] = None


class DropSnooze(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minutes: Optional[int] = None
    remind_at: Optional[str] = None


def _store(cfg: Any) -> Any:
    try:
        from pawn_core import vault_config  # noqa: PLC0415

        return vault_config.vault_store_from_config(cfg)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="vault is not configured") from exc


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except drops.DropError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/drops", tags=["drops"], dependencies=[Depends(require_token)]
    )

    @router.get("")
    async def drops_list(
        date: Optional[str] = None,
        days: int = 1,
        reminders: bool = False,
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        from datetime import datetime  # noqa: PLC0415

        day = date or datetime.now(drops_impl._tz(cfg)).date().isoformat()
        return await _call(
            drops.list_timeline, cfg, _store(cfg), day=day, days=days, reminders=reminders
        )

    @router.post("", status_code=201)
    async def drops_create(body: DropCreate, cfg: Any = Depends(get_cfg)) -> dict:
        store = _store(cfg)
        if body.remind_at or body.when is not None:
            remind_at = None
            if body.remind_at:
                from datetime import datetime  # noqa: PLC0415

                try:
                    remind_at = datetime.fromisoformat(body.remind_at.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422, detail="remind_at must be ISO-8601"
                    ) from exc
            try:
                receipt, speak = await asyncio.to_thread(
                    drops_impl.ingest_reminder,
                    cfg,
                    body.text,
                    when=body.when or "",
                    remind_at=remind_at,
                    source=body.source,
                    lang=body.lang,
                    store=store,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"receipt": receipt, "message": speak}
        try:
            receipt = await asyncio.to_thread(
                drops_impl.ingest_drop,
                cfg,
                body.text,
                source=body.source,
                extract=body.extract,
                store=store,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"receipt": receipt}

    @router.patch("/{drop_id}")
    async def drops_patch(drop_id: str, body: DropPatch, cfg: Any = Depends(get_cfg)) -> dict:
        fields = body.model_dump(exclude_unset=True)
        return await _call(drops.patch_drop, cfg, _store(cfg), drop_id, fields)

    @router.delete("/{drop_id}")
    async def drops_delete(drop_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(drops.delete_drop, cfg, _store(cfg), drop_id)

    @router.post("/{drop_id}/done")
    async def drops_done(drop_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(drops.complete_reminder, cfg, _store(cfg), drop_id)

    @router.post("/{drop_id}/snooze")
    async def drops_snooze(drop_id: str, body: DropSnooze, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            drops.snooze_reminder,
            cfg,
            _store(cfg),
            drop_id,
            minutes=body.minutes,
            remind_at=body.remind_at,
        )

    @router.post("/{drop_id}/accept")
    async def drops_accept(drop_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(drops.accept, cfg, _store(cfg), drop_id)

    @router.post("/{drop_id}/reject")
    async def drops_reject(drop_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(drops.reject, cfg, drop_id)

    @router.post("/{drop_id}/promote")
    async def drops_promote(drop_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        store = _store(cfg)
        key, _root = await _call(drops.note_key_for, cfg, drop_id)
        await _call(drops.patch_drop, cfg, store, drop_id, {"extract": True})
        from pawn_agent.core.coworker.pipeline import process_note  # noqa: PLC0415

        result = await process_note(cfg, key, store=store)
        return {"promoted": drop_id, "result": result}

    return router
