"""Portal Browser tab API (``/v1/portal/browser``) — docs/BROWSE.md "Logging in".

``GET /status`` says whether the live view can run. ``WS /live`` streams a
server browser (``?profile=server|tor``) to one viewer (see
:mod:`pawn_server.core.browser.live`). Browsers cannot put a Bearer header on a
WebSocket, so the first message must be ``{"type": "auth", "token": "…"}``;
anything else closes with 4401. It may carry the ``url`` to open: a query
string ends up in access logs, and an onion address should not.

``/downloads`` are the files the user downloaded there and has not saved yet
(:mod:`pawn_server.core.browser.downloads`).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from pawn_core.vault import VaultError
from pawn_server.core.browser import downloads, live
from pawn_server.core.browser.paths import (
    PROFILES,
    SERVER,
    TOR,
    BrowserPaths,
    profile_settings,
)

logger = logging.getLogger(__name__)

AUTH_TIMEOUT_S = 10.0


class SaveToLibrary(BaseModel):
    title: str = Field(default="", max_length=300)


class SaveToVault(BaseModel):
    folder: str = Field(max_length=500)
    name: str = Field(default="", max_length=200)


def browser_status(cfg: Any, profile: str = SERVER) -> dict[str, Any]:
    paths = BrowserPaths.from_cfg(cfg, profile)
    settings = profile_settings(cfg, profile)
    mode = live.live_mode(cfg, profile)
    enabled = bool(settings.enabled)
    missing = paths.missing()
    name = "Tor browser" if profile == TOR else "server browser"
    reason = ""
    if not enabled:
        reason = f"The {name} is off (browse.{profile}.enabled)."
    elif missing:
        flag = " --tor" if profile == TOR else ""
        reason = f"Setup is not finished: {missing}. Run `pawn-server browser setup{flag}`."
    elif mode == "off":
        reason = f"The live view is off (browse.{profile}.live_view)."
    extra: dict[str, Any] = {}
    if profile == TOR:
        from pawn_server.core.browser.tor import tor_status  # noqa: PLC0415

        extra["sites"] = [
            {"name": name, "url": url} for name, url in sorted(settings.sites.items())
        ]
        extra["tor"] = tor_status(cfg) if not reason else None
    return {
        "profile": profile,
        "profiles": [p for p in PROFILES if profile_settings(cfg, p).enabled],
        **extra,
        "enabled": enabled,
        "live_view": mode,
        "available": not reason,
        "reason": reason,
        "idle_s": float(settings.live_idle_s),
        "viewer": live.current(profile) is not None,
        "port_open": bool(live.read_port(paths)),
    }


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/portal/browser", tags=["browser"])

    @router.get("/status", dependencies=[Depends(require_token)])
    async def status(profile: str = SERVER, cfg: Any = Depends(get_cfg)) -> dict:
        if profile not in PROFILES:
            raise HTTPException(422, f"profile must be one of {', '.join(PROFILES)}")
        return await asyncio.to_thread(browser_status, cfg, profile)

    async def held(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        from pawn_server.core.library import LibraryError  # noqa: PLC0415

        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except (downloads.DownloadError, LibraryError) as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        except VaultError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.get("/downloads", dependencies=[Depends(require_token)])
    async def downloads_list(cfg: Any = Depends(get_cfg)) -> dict:
        return {"items": await held(downloads.list_all, cfg)}

    @router.post("/downloads/{download_id}/library", dependencies=[Depends(require_token)])
    async def download_to_library(
        download_id: str, body: SaveToLibrary, cfg: Any = Depends(get_cfg)
    ) -> dict:
        item, created = await held(downloads.save_to_library, cfg, download_id, title=body.title)
        return {"item": item, "created": created}

    @router.post("/downloads/{download_id}/vault", dependencies=[Depends(require_token)])
    async def download_to_vault(
        download_id: str, body: SaveToVault, cfg: Any = Depends(get_cfg)
    ) -> dict:
        from pawn_server.core import file_index  # noqa: PLC0415
        from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

        out: dict = await held(
            downloads.save_to_vault, cfg, download_id, folder=body.folder, name=body.name
        )
        publish_vault_event([out["key"]], source="portal")
        file_index.schedule_index(cfg, [out["key"]])
        return out

    @router.delete("/downloads/{download_id}", dependencies=[Depends(require_token)])
    async def download_discard(download_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        holding, _ = await held(downloads.find, cfg, download_id, ready=False)
        await held(holding.discard, download_id)
        return {"discarded": download_id}

    @router.websocket("/live")
    async def live_ws(
        ws: WebSocket, url: str = "", profile: str = SERVER, private: bool = False
    ) -> None:
        cfg = get_cfg()
        await ws.accept()
        try:
            first = await asyncio.wait_for(ws.receive_text(), AUTH_TIMEOUT_S)
            msg = json.loads(first)
        except (asyncio.TimeoutError, ValueError, WebSocketDisconnect):
            await _close(ws, 4401, "auth required")
            return
        if not isinstance(msg, dict) or msg.get("type") != "auth":
            await _close(ws, 4401, "auth required")
            return
        if not live.check_token(cfg, str(msg.get("token") or "")):
            await _close(ws, 4401, "invalid token")
            return
        if profile not in PROFILES:
            await _close(ws, 1008, "unknown browser")
            return
        url = str(msg.get("url") or url)
        state = await asyncio.to_thread(browser_status, cfg, profile)
        if not state["available"]:
            await ws.send_json(
                {"type": "ended", "reason": "unavailable", "message": state["reason"]}
            )
            await _close(ws, 1000, "unavailable")
            return

        async def send(m: dict[str, Any]) -> None:
            await ws.send_text(json.dumps(m))

        async def receive() -> dict[str, Any]:
            raw = await ws.receive_text()
            try:
                value = json.loads(raw)
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}

        why = live.refused(live.safe_url(url) or "", profile) if url else ""
        if why:
            await send({"type": "error", "message": why})
            url = ""
        session = live.LiveSession(
            cfg,
            BrowserPaths.from_cfg(cfg, profile),
            send,
            receive,
            start_url=url,
            private=private,
            # Tor may still be connecting.
            start_timeout=150.0 if profile == TOR else 90.0,
        )
        reason = await live.serve_viewer(session)
        logger.info("browser live view ended: %s", reason)
        await _close(ws, 1000, reason)

    return router


async def _close(ws: WebSocket, code: int, reason: str) -> None:
    try:
        await ws.close(code=code, reason=reason[:120])
    except Exception:  # noqa: BLE001 — already closed
        pass
