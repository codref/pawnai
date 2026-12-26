"""Portal routes for what Pawn knows about the user and its own space (docs/PERSONA.md).

``GET /v1/portal/me``, ``POST /v1/portal/me/changes/{id}/undo`` (the chip under an
answer), ``GET /v1/portal/self`` and ``POST /v1/portal/self/reset`` (Settings).
There is no route that writes the agent's space: the user watches or resets it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException

logger = logging.getLogger(__name__)


def _mark_undone(cfg: Any, run_id: str, change_id: str) -> None:
    """Keep the chat message in step, so the chip still says "undone" after a reload."""
    from sqlalchemy import select  # noqa: PLC0415
    from sqlalchemy.orm import Session  # noqa: PLC0415

    from pawn_agent.utils.db import get_engine  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalMessage  # noqa: PLC0415

    with Session(get_engine(cfg.db_dsn)) as db:
        for msg in db.scalars(select(PortalMessage).where(PortalMessage.run_id == run_id)):
            learned = (msg.context or {}).get("learned")
            if not isinstance(learned, list):
                continue
            msg.context = {
                **(msg.context or {}),
                "learned": [
                    {**x, "undone": True} if x.get("id") == change_id else x for x in learned
                ],
            }
        db.commit()


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/portal", dependencies=[Depends(require_token)])

    @router.get("/me")
    async def me(cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_agent.core import about_me  # noqa: PLC0415

        text = await asyncio.to_thread(about_me.read_note, cfg)
        return {
            "path": about_me.note_key(cfg),
            "facts": [{"section": s, "text": t} for s, t in about_me.facts(text)],
        }

    @router.post("/me/changes/{change_id}/undo")
    async def undo(change_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_agent.core import about_me  # noqa: PLC0415

        try:
            ref = await asyncio.to_thread(about_me.undo, cfg, change_id)
        except KeyError as exc:
            raise HTTPException(404, "no such change") from exc
        if ref.get("run_id"):
            try:
                await asyncio.to_thread(_mark_undone, cfg, ref["run_id"], change_id)
            except Exception as exc:  # noqa: BLE001 — the undo itself is done
                logger.warning("learned chip not updated: %s", exc)
        return ref

    @router.get("/self")
    async def self_space(cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_agent.core import self_space as space  # noqa: PLC0415

        text = await asyncio.to_thread(space.read, cfg)
        carry, entries = space.split(text)
        return {
            "path": space.note_key(cfg),
            "enabled": space.enabled(cfg),
            "exists": bool(text),
            "carry_chars": len(carry),
            "entries": len(entries),
        }

    @router.post("/self/reset")
    async def self_reset(cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_agent.core import self_space as space  # noqa: PLC0415

        return {"archived": await asyncio.to_thread(space.reset, cfg)}

    return router
