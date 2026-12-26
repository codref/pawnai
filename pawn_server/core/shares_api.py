"""Share links over HTTP (docs/SHARING.md).

Two routers: the public one (``/v1/share/*``, no bearer token: the link token,
password and grant are the credentials) and the owner's one
(``/v1/portal/shares``, behind the API token).
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from pawn_server.core import shares
from pawn_server.core.ip_guard import resolve_client_ip

_NO_STORE = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


class OpenBody(BaseModel):
    token: str = Field(min_length=16, max_length=128)
    password: Optional[str] = Field(default=None, max_length=256)


class GrantBody(BaseModel):
    grant: str = Field(max_length=256)


class ShareSource(BaseModel):
    kind: str
    ref: str = Field(min_length=1, max_length=1024)
    anonymize: bool = False


class ShareCreate(ShareSource):
    ttl: Optional[str] = None
    mode: str = "frozen"
    password_mode: Optional[str] = None
    password: Optional[str] = Field(default=None, max_length=256)
    max_opens: Optional[int] = None


class SharePatch(BaseModel):
    ttl: Optional[str] = None
    mode: Optional[str] = None
    password_mode: Optional[str] = None
    password: Optional[str] = Field(default=None, max_length=256)
    unlock: bool = False


def _error(exc: shares.ShareError) -> HTTPException:
    detail: Any = str(exc)
    if exc.reason:
        detail = {"reason": exc.reason, "message": str(exc)}
    return HTTPException(status_code=exc.status_code, detail=detail, headers=_NO_STORE)


async def _run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except shares.ShareError as exc:
        raise _error(exc) from exc


def _options(body: ShareSource) -> dict[str, Any]:
    return {"anonymize": True} if body.anonymize and body.kind == "session" else {}


def build_public_router(get_cfg: Callable[[], Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/share", tags=["share"])

    @router.post("/open")
    async def open_link(body: OpenBody, request: Request, cfg: Any = Depends(get_cfg)) -> Any:
        ip = resolve_client_ip(
            request,
            trust_proxy=bool(getattr(cfg.api, "trust_proxy", False)),
            trusted_proxies=list(getattr(cfg.api, "trusted_proxies", None) or []),
        )
        out = await _run(
            shares.open_share,
            cfg,
            body.token,
            body.password,
            ip=ip,
            user_agent=request.headers.get("user-agent", ""),
        )
        return JSONResponse(out, headers=_NO_STORE)

    @router.post("/doc")
    async def current_doc(body: GrantBody, cfg: Any = Depends(get_cfg)) -> Any:
        return JSONResponse(await _run(shares.refresh, cfg, body.grant), headers=_NO_STORE)

    @router.get("/asset/{share_id}/{asset_id}")
    async def asset(
        share_id: str,
        asset_id: str,
        request: Request,
        exp: int = 0,
        sig: str = "",
        cfg: Any = Depends(get_cfg),
    ) -> Any:
        status, headers, mime, chunks = await _run(
            shares.open_asset, cfg, share_id, asset_id, exp, sig, request.headers.get("range")
        )
        return StreamingResponse(chunks, status_code=status, headers=headers, media_type=mime)

    return router


def build_owner_router(get_cfg: Callable[[], Any], require_token: Callable[..., None]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/shares", tags=["portal"], dependencies=[Depends(require_token)]
    )

    @router.get("")
    async def index(kind: str = "", ref: str = "", cfg: Any = Depends(get_cfg)) -> dict:
        return {
            "enabled": shares.enabled(cfg),
            "settings": {
                "default_ttl": cfg.sharing.default_ttl,
                "max_ttl": cfg.sharing.max_ttl,
                "allow_no_expiry": cfg.sharing.allow_no_expiry,
                "default_password": cfg.sharing.default_password,
                "public_url": cfg.sharing.public_url,
            },
            "shares": await _run(shares.list_shares, cfg, kind=kind, ref=ref),
        }

    @router.post("", status_code=201)
    async def create(body: ShareCreate, cfg: Any = Depends(get_cfg)) -> dict:
        return await _run(
            shares.create,
            cfg,
            kind=body.kind,
            ref=body.ref,
            ttl=body.ttl,
            mode=body.mode,
            password_mode=body.password_mode,
            password=body.password,
            max_opens=body.max_opens,
            options=_options(body),
        )

    @router.post("/preview")
    async def preview(body: ShareSource, cfg: Any = Depends(get_cfg)) -> dict:
        return await _run(shares.preview, cfg, body.kind, body.ref, _options(body))

    @router.post("/revoke-all")
    async def revoke_all(cfg: Any = Depends(get_cfg)) -> dict:
        return {"revoked": await _run(shares.revoke_all, cfg)}

    @router.patch("/{share_id}")
    async def change(share_id: str, body: SharePatch, cfg: Any = Depends(get_cfg)) -> dict:
        return await _run(shares.patch, cfg, share_id, **body.model_dump())

    @router.post("/{share_id}/reissue")
    async def reissue(share_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _run(shares.reissue, cfg, share_id)

    @router.delete("/{share_id}")
    async def revoke(share_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return {"share": await _run(shares.revoke, cfg, share_id)}

    @router.get("/{share_id}/access")
    async def access(share_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return {"access": await _run(shares.access_log, cfg, share_id)}

    return router
