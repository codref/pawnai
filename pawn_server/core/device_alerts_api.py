"""Alert routes for devices (``/v1/devices/{id}/alerts`` and ``/reminders``) —
docs/PHONE_BRIDGE.md#alerts."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from pawn_server.core import device_alerts, drops
from pawn_server.core.drops_api import DropSnooze, _store


class AlertClaim(BaseModel):
    kind: str
    id: str = Field(min_length=1, max_length=400)
    start_key: str = Field(default="", max_length=80)


def _maybe_store(cfg: Any) -> Optional[Any]:
    try:
        return _store(cfg)
    except HTTPException:
        return None


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (drops.DropError, device_alerts.AlertError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def add_routes(
    router: APIRouter, get_cfg: Callable[..., Any], require_device: Callable[..., Any]
) -> None:
    @router.get("/{device_id}/alerts")
    async def alerts(
        hours: float = Query(default=24.0, gt=0.0, le=device_alerts.MAX_HOURS),
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """``{now, reminders, calls, errors}``: what this device should ring."""
        return await _call(device_alerts.upcoming, cfg, _maybe_store(cfg), hours=hours)

    @router.post("/{device_id}/alerts/claim")
    async def alert_claim(
        body: AlertClaim, device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(
            device_alerts.claim,
            cfg,
            _maybe_store(cfg),
            device_id,
            kind=body.kind,
            alert_id=body.id,
            start_key=body.start_key,
        )

    @router.post("/{device_id}/reminders/{drop_id}/done")
    async def reminder_done(
        drop_id: str, device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        found = await _call(drops.complete_reminder, cfg, _store(cfg), drop_id)
        return {"id": found["id"], "state": found["remind_state"]}

    @router.post("/{device_id}/reminders/{drop_id}/snooze")
    async def reminder_snooze(
        drop_id: str,
        body: DropSnooze,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        found = await _call(
            drops.snooze_reminder,
            cfg,
            _store(cfg),
            drop_id,
            minutes=body.minutes,
            remind_at=body.remind_at,
        )
        return {"id": found["id"], "state": found["remind_state"], "at": found["remind_at"]}
