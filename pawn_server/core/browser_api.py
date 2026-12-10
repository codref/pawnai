"""Portal Browser tab API (``/v1/portal/browser``) — docs/BROWSE.md "Logging in".

``GET /status`` says whether the live view can run. ``WS /live`` streams the
server browser to one viewer (see :mod:`pawn_server.core.browser.live`).
Browsers cannot put a Bearer header on a WebSocket, so the first message must
be ``{"type": "auth", "token": "…"}``; anything else closes with 4401.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from pawn_server.core.browser import live
from pawn_server.core.browser.paths import BrowserPaths

logger = logging.getLogger(__name__)

AUTH_TIMEOUT_S = 10.0


def browser_status(cfg: Any) -> dict[str, Any]:
    paths = BrowserPaths.from_cfg(cfg)
    mode = live.live_mode(cfg)
    enabled = bool(cfg.browse.server.enabled)
    missing = paths.missing()
    reason = ""
    if not enabled:
        reason = "The server browser is off (browse.server.enabled)."
    elif missing:
        reason = f"Setup is not finished: {missing}. Run `pawn-server browser setup`."
    elif mode == "off":
        reason = "The live view is off (browse.server.live_view)."
    return {
        "enabled": enabled,
        "live_view": mode,
        "available": not reason,
        "reason": reason,
        "idle_s": float(cfg.browse.server.live_idle_s),
        "viewer": live.current() is not None,
        "port_open": bool(live.read_port(paths)),
    }


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/portal/browser", tags=["browser"])

    @router.get("/status", dependencies=[Depends(require_token)])
    async def status(cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(browser_status, cfg)

    @router.websocket("/live")
    async def live_ws(ws: WebSocket, url: str = "") -> None:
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
        state = await asyncio.to_thread(browser_status, cfg)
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

        session = live.LiveSession(cfg, BrowserPaths.from_cfg(cfg), send, receive, start_url=url)
        reason = await live.serve_viewer(session)
        logger.info("browser live view ended: %s", reason)
        await _close(ws, 1000, reason)

    return router


async def _close(ws: WebSocket, code: int, reason: str) -> None:
    try:
        await ws.close(code=code, reason=reason[:120])
    except Exception:  # noqa: BLE001 — already closed
        pass
