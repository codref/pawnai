"""Routes for the Pawn browser extension package and its installs.

- ``POST /v1/extension/hello``: an install reports itself (shared API token,
  the same one the extension already uses for captures).
- ``GET /v1/portal/extension``: what the server ships + installs (portal).
- ``GET /v1/portal/extension/download?browser=chrome|firefox``: the zip.
- ``POST /v1/portal/extension/installs/{id}/reload``: ask it to reload.
- ``DELETE /v1/portal/extension/installs/{id}``: forget an install.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import Response

from pawn_server.core import extension_dist


def _raise(exc: extension_dist.ExtensionError) -> None:
    raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def build_router(get_cfg: Callable[[], Any], require_token: Callable[..., None]) -> APIRouter:
    router = APIRouter(tags=["extension"], dependencies=[Depends(require_token)])

    @router.post("/v1/extension/hello")
    async def hello(body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)) -> dict:
        try:
            return await asyncio.to_thread(extension_dist.hello, cfg, body)
        except extension_dist.ExtensionError as exc:
            _raise(exc)
            raise

    @router.get("/v1/portal/extension")
    async def overview(cfg: Any = Depends(get_cfg)) -> dict:
        try:
            return await asyncio.to_thread(extension_dist.overview, cfg)
        except extension_dist.ExtensionError as exc:
            _raise(exc)
            raise

    @router.get("/v1/portal/extension/download")
    async def download(browser: str = Query("chrome")) -> Response:
        try:
            data, name = await asyncio.to_thread(extension_dist.zip_bytes, browser)
        except extension_dist.ExtensionError as exc:
            _raise(exc)
            raise
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @router.post("/v1/portal/extension/installs/{install_id}/reload")
    async def reload(install_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        try:
            return await asyncio.to_thread(extension_dist.request_reload, cfg, install_id)
        except extension_dist.ExtensionError as exc:
            _raise(exc)
            raise

    @router.delete("/v1/portal/extension/installs/{install_id}")
    async def forget(install_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        try:
            return await asyncio.to_thread(extension_dist.forget, cfg, install_id)
        except extension_dist.ExtensionError as exc:
            _raise(exc)
            raise

    return router
