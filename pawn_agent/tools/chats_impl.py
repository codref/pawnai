"""Search over the chats the user had with Pawn (``portal_messages``)."""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import Any, Optional

_SNIPPET = 320


def _snippet(text: str, words: list[str]) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    low = flat.lower()
    hits = [i for i in (low.find(w) for w in words) if i >= 0]
    start = max(0, min(hits) - 80) if hits else 0
    out = flat[start : start + _SNIPPET]
    return ("…" if start else "") + out + ("…" if start + _SNIPPET < len(flat) else "")


def _like(word: str) -> str:
    return "%" + re.sub(r"([\\%_])", r"\\\1", word) + "%"


def chats_search_impl(
    cfg: Any,
    query: str,
    *,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: int = 10,
) -> str:
    """Messages holding every word of *query*, newest first, with chat title and date."""
    from sqlalchemy import select  # noqa: PLC0415
    from sqlalchemy.orm import Session  # noqa: PLC0415

    from pawn_agent.utils.db import get_engine  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalChat, PortalMessage  # noqa: PLC0415

    words = [w for w in re.findall(r"[\w'’.-]+", (query or "").lower()) if len(w) > 1][:8]
    if not words and not since:
        return "Error: give some words to look for, or --since YYYY-MM-DD."
    stmt = select(PortalMessage, PortalChat.title).join(
        PortalChat, PortalChat.id == PortalMessage.chat_id
    )
    for word in words:
        stmt = stmt.where(PortalMessage.content.ilike(_like(word), escape="\\"))
    if since:
        stmt = stmt.where(
            PortalMessage.created_at >= datetime.combine(date.fromisoformat(since), time())
        )
    if until:
        end = date.fromisoformat(until) + timedelta(days=1)
        stmt = stmt.where(PortalMessage.created_at < datetime.combine(end, time()))
    stmt = stmt.order_by(PortalMessage.created_at.desc()).limit(max(1, min(int(limit), 30)))
    with Session(get_engine(cfg.db_dsn)) as db:
        rows = db.execute(stmt).all()
    if not rows:
        return "No chat message matches. Try fewer or other words."
    lines = [f"{len(rows)} message(s), newest first:"]
    for msg, title in rows:
        day = f"{msg.created_at:%Y-%m-%d %H:%M}" if msg.created_at else "?"
        who = "User" if msg.role == "user" else "You"
        lines.append(f"- {day} · {title or 'untitled'} · {who}: {_snippet(msg.content, words)}")
    return "\n".join(lines)
