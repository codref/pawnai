"""A device's side of the library player (``/v1/devices/{id}/player`` and
``/media/*``) — docs/LIBRARY.md#devices-that-follow-the-queue.

The same queue and playlists as the portal's, with the device's own token, so
a phone needs no shared token to be a full player.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pawn_server.core import devices, library, media, player, playlists
from pawn_server.core.library_api import (
    PlaylistAdd,
    PlaylistCreate,
    PlaylistMove,
    PlaylistPatch,
    PlaylistRemove,
)
from pawn_server.core.player_api import state_stream


class DeviceQueueEdit(BaseModel):
    op: str
    rev: Optional[int] = None
    item_ids: list[str] = Field(default_factory=list, max_length=player.MAX_ENTRIES)
    keys: list[str] = Field(default_factory=list, max_length=player.MAX_ENTRIES)
    key: str = ""
    before: str = ""
    index: int = 0
    play: bool = False
    value: str = ""
    # Where a "replace" starts.
    position_s: float = Field(default=0.0, ge=0.0)
    # Take the queue over in the same step (play it here).
    claim: bool = False


class DeviceControl(BaseModel):
    op: str
    key: str = ""
    seconds: str = Field(default="", max_length=20)


class DeviceClaim(BaseModel):
    play: bool = True


class DeviceReport(BaseModel):
    key: str
    position_s: float = Field(default=0.0, ge=0.0)
    playing: bool = False
    finished: bool = False


class SignRequest(BaseModel):
    item_ids: list[str] = Field(min_length=1, max_length=200)


class LikeRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=64)
    liked: bool = True


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (
        player.PlayerError,
        library.LibraryError,
        media.MediaError,
        devices.DeviceError,
    ) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _playlist(cfg: Any, found: dict[str, Any]) -> dict[str, Any]:
    """A playlist as a device shows it: its entries are browse rows."""
    first = found.get("cover_item_id")
    out = {
        "id": found["id"],
        "name": found["name"],
        "color": found["color"],
        "count": found["count"],
        "seconds": found["seconds"],
        "item_ids": found["item_ids"],
        "liked": found["name"].lower() == media.LIKED.lower(),
    }
    if first:
        out["cover_url"] = media.cover_path(cfg, first)
    if "entries" in found:
        out["entries"] = [
            {"entry_id": e["entry_id"], **media.entry(cfg, e["item"])} for e in found["entries"]
        ]
    return out


def add_routes(
    router: APIRouter, get_cfg: Callable[..., Any], require_device: Callable[..., Any]
) -> None:
    async def _name(cfg: Any, device_id: str) -> str:
        return str((await _call(devices.get_device, cfg.db_dsn, device_id))["name"])

    def _me(device_id: str) -> str:
        return player.DEVICE_PREFIX + device_id

    # ── the shared queue ──

    @router.get("/{device_id}/player")
    async def player_state(
        device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(player.state, cfg)

    @router.post("/{device_id}/player/queue")
    async def player_queue(
        body: DeviceQueueEdit,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        take = (_me(device_id), await _name(cfg, device_id)) if body.claim else None
        args = body.model_dump(exclude={"op", "claim"})
        return await _call(player.edit, cfg, body.op, by=_me(device_id), take=take, **args)

    @router.post("/{device_id}/player/control")
    async def player_control(
        body: DeviceControl,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return await _call(
            player.control, cfg, body.op, by=_me(device_id), key=body.key, seconds=body.seconds
        )

    @router.post("/{device_id}/player/claim")
    async def player_claim(
        body: DeviceClaim,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        name = await _name(cfg, device_id)
        return await _call(player.claim, cfg, _me(device_id), name, play=body.play)

    @router.post("/{device_id}/player/report")
    async def player_report(
        body: DeviceReport,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return await _call(media.record_player_report, cfg, device_id, **body.model_dump())

    @router.get("/{device_id}/player/stream")
    async def player_stream(
        device_id: str = Depends(require_device),
        max_seconds: float = Query(default=0.0, ge=0.0, le=3600.0),
        cfg: Any = Depends(get_cfg),
    ) -> StreamingResponse:
        """``event: state`` as for a portal. While it is open the server sends
        this device no ``media_*`` commands for the shared queue."""
        name = await _name(cfg, device_id)
        return state_stream(cfg, _me(device_id), name, max_seconds)

    # ── the library ──

    @router.get("/{device_id}/media/groups")
    async def media_groups(
        by: str = Query(max_length=16),
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """Albums, artists or podcast shows; open one with ``media/items?by=&group=``."""
        return await _call(media.library_groups, cfg, by)

    @router.post("/{device_id}/media/sign")
    async def media_sign(
        body: SignRequest,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """Fresh links for known items; the shared queue is not touched."""
        return await _call(media.sign, cfg, body.item_ids)

    @router.get("/{device_id}/media/liked")
    async def media_liked(
        device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(media.liked, cfg)

    @router.post("/{device_id}/media/liked")
    async def media_like(
        body: LikeRequest,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return await _call(media.set_liked, cfg, body.item_id, body.liked)

    # ── playlists ──

    base = "/{device_id}/media/playlists"

    @router.get(base)
    async def playlist_list(
        device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        found = await _call(playlists.list_playlists, cfg)
        return {"playlists": [_playlist(cfg, p) for p in found]}

    @router.post(base)
    async def playlist_create(
        body: PlaylistCreate,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return _playlist(
            cfg,
            await _call(
                playlists.create, cfg, body.name, color=body.color, item_ids=body.item_ids
            ),
        )

    @router.get(base + "/{playlist_id}")
    async def playlist_get(
        playlist_id: str, device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return _playlist(cfg, await _call(playlists.get, cfg, playlist_id))

    @router.patch(base + "/{playlist_id}")
    async def playlist_patch(
        playlist_id: str,
        body: PlaylistPatch,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        fields = body.model_dump(exclude_unset=True)
        return _playlist(cfg, await _call(playlists.update, cfg, playlist_id, **fields))

    @router.delete(base + "/{playlist_id}")
    async def playlist_delete(
        playlist_id: str, device_id: str = Depends(require_device), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(playlists.delete, cfg, playlist_id)

    @router.post(base + "/{playlist_id}/entries")
    async def playlist_add(
        playlist_id: str,
        body: PlaylistAdd,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return _playlist(
            cfg, await _call(playlists.add, cfg, playlist_id, body.item_ids, after=body.after)
        )

    @router.post(base + "/{playlist_id}/entries/remove")
    async def playlist_remove(
        playlist_id: str,
        body: PlaylistRemove,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return _playlist(cfg, await _call(playlists.remove, cfg, playlist_id, body.entry_ids))

    @router.patch(base + "/{playlist_id}/entries/{entry_id}")
    async def playlist_move(
        playlist_id: str,
        entry_id: str,
        body: PlaylistMove,
        device_id: str = Depends(require_device),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        return _playlist(
            cfg, await _call(playlists.move, cfg, playlist_id, entry_id, after=body.after)
        )
