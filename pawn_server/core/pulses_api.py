"""Pulses tab API (``/v1/portal/pulses``) — see docs/PORTAL.md "Pulses".

The overview and quick actions for pulses. Changes go through the same
functions the agent's ``pulse_update`` uses (``pawn_server.core.pulses``), so
they land in the pulse's event log and its chat sees them. Approving and
rejecting go through the pulse's open Inbox item when there is one, so the
item closes too.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from pawn_server.core import pulse_feed, pulse_subs, pulses


class PulseChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None


class MarkRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    action: str
    keys: Optional[list[str]] = None  # None: every current entry


class SubscribeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_kind: str
    target_ref: str
    mode: str = "alert"
    cron: Optional[str] = None
    react: bool = False


class DisplayRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    display: dict[str, Any]


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except (pulse_feed.DisplayError, pulse_subs.SubscriptionError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except pulses.PulseError as exc:
        status = 404 if str(exc).startswith("no pulse") else 409
        raise HTTPException(status_code=status, detail=str(exc)) from exc


def _open_items(dsn: str) -> dict[str, list[dict[str, Any]]]:
    """Open pulse Items by pulse id (alerts and proposals)."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    out: dict[str, list[dict[str, Any]]] = {}
    for kind in ("pulse", "pulse_proposal"):
        try:
            rows = itemdb.list_items(dsn, statuses=list(itemdb.OPEN_STATUSES), kind=kind, limit=500)
        except Exception:  # noqa: BLE001 — no coworker tables
            rows = []
        for item in rows:
            pid = str((item.get("payload") or {}).get("pulse_id") or item.get("source_ref") or "")
            if pid:
                out.setdefault(pid, []).append(item)
    return out


def _chats(dsn: str, keys: list[str]) -> dict[str, dict[str, Any]]:
    """Portal chat id and title for each conversation key that is a portal chat."""
    if not keys:
        return {}
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import _get_session  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalChat  # noqa: PLC0415

    try:
        with _get_session(dsn) as db:
            rows = db.scalars(select(PortalChat).where(PortalChat.conversation_key.in_(keys))).all()
            return {r.conversation_key: {"id": r.id, "title": r.title} for r in rows}
    except Exception:  # noqa: BLE001
        return {}


def _subscribers(dsn: str) -> dict[str, list[dict[str, Any]]]:
    """Subscriptions by pulse id, each with its chat's conversation key and a label."""
    subs = pulse_subs.list_subscriptions(dsn)
    if not subs:
        return {}
    keys = [s["target_ref"] for s in subs if s["target_kind"] == "chat"]
    chats = _chats(dsn, keys)
    board_chats: dict[str, dict[str, Any]] = {}
    try:
        from pawn_agent.utils.db import _get_session  # noqa: PLC0415
        from pawn_server.core.portal_models import PortalBoard, PortalChat  # noqa: PLC0415

        names = [s["target_ref"] for s in subs if s["target_kind"] == "board"]
        if names:
            from sqlalchemy import select  # noqa: PLC0415

            with _get_session(dsn) as db:
                for b in db.scalars(select(PortalBoard).where(PortalBoard.name.in_(names))).all():
                    chat = db.get(PortalChat, b.chat_id) if b.chat_id else None
                    board_chats[b.name] = {
                        "title": b.title or b.name,
                        "conversation": chat.conversation_key if chat else None,
                        "chat_id": chat.id if chat else None,
                    }
    except Exception:  # noqa: BLE001 — no portal tables
        pass
    out: dict[str, list[dict[str, Any]]] = {}
    for s in subs:
        if s["target_kind"] == "chat":
            chat = chats.get(s["target_ref"]) or {}
            extra = {
                "label": chat.get("title") or s["target_ref"],
                "conversation": s["target_ref"],
                "chat_id": chat.get("id"),
            }
        else:
            b = board_chats.get(s["target_ref"], {})
            extra = {
                "label": b.get("title") or s["target_ref"],
                "conversation": b.get("conversation"),
                "chat_id": b.get("chat_id"),
            }
        out.setdefault(s["pulse_id"], []).append({**s, **extra})
    return out


def list_view(dsn: str, status: Optional[str] = None) -> list[dict[str, Any]]:
    rows = pulses.list_pulses(dsn, include_rejected=status == "rejected")
    if status:
        rows = [r for r in rows if r["status"] == status]
    items = _open_items(dsn)
    chats = _chats(dsn, [r["origin_conversation"] for r in rows if r["origin_conversation"]])
    unread = pulse_feed.unread_counts(dsn, [r["id"] for r in rows])
    subscribers = _subscribers(dsn)
    for row in rows:
        row["unread"] = unread.get(row["id"], 0)
        row["subscribers"] = subscribers.get(row["id"], [])
        mine = items.get(row["id"], [])
        row["open_alerts"] = sum(1 for i in mine if i["kind"] == "pulse")
        proposal = next((i for i in mine if i["kind"] == "pulse_proposal"), None)
        row["proposal_item_id"] = proposal["id"] if proposal else None
        row["chat"] = chats.get(row["origin_conversation"] or "")
    return rows


def ensure_chat(cfg: Any, pulse_id: str, title: Optional[str] = None) -> dict[str, Any]:
    """The pulse's portal chat; creates one (and links it) when it has none."""
    from pawn_agent.utils.db import _get_session  # noqa: PLC0415
    from pawn_server.core.portal_api import _chat_out, new_chat  # noqa: PLC0415

    view = pulses.get_pulse(cfg.db_dsn, pulse_id)
    key = view["origin_conversation"]
    if key:
        found = _chats(cfg.db_dsn, [key]).get(key)
        if found:
            return {"chat_id": found["id"], "created": False, "pulse": view}
        # Started in Matrix or elsewhere: open a portal chat about it, but keep
        # the original conversation as the one its events go to.
    with _get_session(cfg.db_dsn) as db:
        chat = new_chat(
            db,
            title=(title or "").strip() or f"Pulse: {view['name']}",
            tags=["pulse"],
            origin={"kind": "pulse", "ref": view["id"], "label": view["name"]},
        )
        out = _chat_out(chat)
    if not key:
        view = pulses.link_conversation(cfg.db_dsn, view["id"], out["conversation_key"])
    return {"chat_id": out["id"], "created": True, "pulse": view}


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/pulses", tags=["pulses"], dependencies=[Depends(require_token)]
    )

    @router.get("")
    async def pulses_list(status: Optional[str] = None, cfg: Any = Depends(get_cfg)) -> dict:
        return {"data": await _call(list_view, cfg.db_dsn, status)}

    @router.get("/{pulse_id}")
    async def pulses_get(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        detail = await _call(pulses.pulse_detail, cfg, pulse_id)
        rows = await _call(list_view, cfg.db_dsn, None)
        extra = next((r for r in rows if r["id"] == detail["id"]), {})
        for key in ("open_alerts", "proposal_item_id", "chat", "unread", "subscribers"):
            detail[key] = extra.get(key)
        return detail

    @router.get("/{pulse_id}/entries")
    async def pulses_entries(
        pulse_id: str,
        status: str = "current",
        since: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        view = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        when = await _call(pulse_feed.parse_since, since)
        return await _call(
            pulse_feed.list_entries,
            cfg.db_dsn,
            view["id"],
            status=status,
            since=when,
            q=q,
            limit=limit,
            offset=offset,
        )

    @router.post("/{pulse_id}/entries/mark")
    async def pulses_mark(pulse_id: str, body: MarkRequest, cfg: Any = Depends(get_cfg)) -> dict:
        view = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        changed = await _call(pulse_feed.mark, cfg.db_dsn, view["id"], body.keys, body.action)
        unread = pulse_feed.unread_counts(cfg.db_dsn, [view["id"]]).get(view["id"], 0)
        return {"changed": changed, "unread": unread}

    @router.get("/{pulse_id}/series")
    async def pulses_series(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        view = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        return {"data": await _call(pulse_feed.series, cfg.db_dsn, view["id"])}

    @router.patch("/{pulse_id}/display")
    async def pulses_display(
        pulse_id: str, body: DisplayRequest, cfg: Any = Depends(get_cfg)
    ) -> dict:
        view, event = await _call(
            pulses.update_pulse, cfg.db_dsn, pulse_id, display=body.display, actor="user"
        )
        return {"pulse": view, "event": event}

    @router.get("/{pulse_id}/subscriptions")
    async def pulses_subscriptions(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        view = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        subs = await asyncio.to_thread(_subscribers, cfg.db_dsn)
        return {"data": subs.get(view["id"], [])}

    @router.post("/{pulse_id}/subscriptions")
    async def pulses_subscribe(
        pulse_id: str, body: SubscribeRequest, cfg: Any = Depends(get_cfg)
    ) -> dict:
        view = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        tz = getattr(cfg.agent_scheduler, "default_timezone", "UTC") or "UTC"
        sub = await _call(
            pulse_subs.subscribe,
            cfg.db_dsn,
            view["id"],
            body.target_kind,
            body.target_ref,
            mode=body.mode,
            cron=body.cron,
            react=body.react,
            timezone_name=tz,
        )
        return {"subscription": sub}

    @router.delete("/subscriptions/{sub_id}")
    async def pulses_unsubscribe(sub_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return {"subscription": await _call(pulse_subs.unsubscribe, cfg.db_dsn, sub_id)}

    @router.post("/{pulse_id}/pause")
    async def pulses_pause(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(pulses.set_status, cfg.db_dsn, pulse_id, "paused", "paused by you")

    @router.post("/{pulse_id}/resume")
    async def pulses_resume(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(pulses.set_status, cfg.db_dsn, pulse_id, "active")

    @router.post("/{pulse_id}/run", status_code=202)
    async def pulses_run(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(pulses.request_run, cfg.db_dsn, pulse_id)

    async def _decide(pulse_id: str, action: str, cfg: Any) -> dict:
        from pawn_agent.core.coworker import actions  # noqa: PLC0415

        current = await _call(pulses.get_pulse, cfg.db_dsn, pulse_id)
        items = await asyncio.to_thread(_open_items, cfg.db_dsn)
        proposal = next(
            (i for i in items.get(current["id"], []) if i["kind"] == "pulse_proposal"), None
        )
        if proposal is not None:
            receipt = await actions.apply_action(cfg, proposal["id"], action, surface="inbox")
        elif action == "approve":
            await _call(pulses.approve_pulse, cfg.db_dsn, current["id"])
            receipt = f"Pulse {current['name']} is on."
        else:
            status = (
                "paused"
                if current["pending_sha256"] and current["status"] != "proposed"
                else "rejected"
            )
            await _call(
                pulses.set_status, cfg.db_dsn, current["id"], status, "the change was rejected"
            )
            receipt = f"Rejected pulse {current['name']}."
        view = await _call(pulses.get_pulse, cfg.db_dsn, current["id"])
        return {"receipt": receipt, "pulse": view}

    @router.post("/{pulse_id}/approve")
    async def pulses_approve(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _decide(pulse_id, "approve", cfg)

    @router.post("/{pulse_id}/reject")
    async def pulses_reject(pulse_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _decide(pulse_id, "reject", cfg)

    @router.delete("/{pulse_id}", status_code=204)
    async def pulses_delete(pulse_id: str, cfg: Any = Depends(get_cfg)) -> None:
        await _call(pulses.delete_pulse, cfg.db_dsn, pulse_id)

    @router.post("/events/{event_id}/undo")
    async def pulses_undo(event_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(pulses.undo_event, cfg.db_dsn, event_id)

    @router.get("/events/{event_id}")
    async def pulses_event(event_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(pulses.get_event, cfg.db_dsn, event_id)

    @router.post("/{pulse_id}/chat")
    async def pulses_chat(
        pulse_id: str, body: Optional[PulseChatRequest] = None, cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(ensure_chat, cfg, pulse_id, body.title if body else None)

    return router
