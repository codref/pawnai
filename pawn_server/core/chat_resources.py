"""A portal chat's Resources: the vault files its turns wrote.

Sources, merged per current key:

- ``agent_run_writes`` (``pawn_agent/core/run_writes.py``): every write, move
  and delete made during the chat's runs, by any tool. Moves follow the file
  to its new key; deletes mark it ``deleted``.
- ``portal_messages.context.written_files``: the per-answer "Wrote" list,
  which covers chats from before the journal existed.

Titles and kinds come from ``portal_file_index`` when the file is indexed.
Shown by the portal's ``ResourceDock.vue`` (docs/PORTAL.md#chat-resources).
"""

from __future__ import annotations

import posixpath
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from pawn_agent.core.run_writes import fold_writes, writes_for_conversation
from pawn_server.core.portal_models import PortalChat, PortalFileIndex, PortalMessage

_KINDS = {
    ".md": "note",
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".svg": "image",
    ".mp3": "audio",
    ".wav": "audio",
    ".m4a": "audio",
    ".ogg": "audio",
    ".base": "base",
    ".canvas": "canvas",
    ".json": "data",
    ".csv": "data",
    ".docx": "doc",
}


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def kind_of(key: str) -> str:
    return _KINDS.get(posixpath.splitext(key)[1].lower(), "file")


def chat_resources(db: Session, dsn: str, chat: PortalChat) -> list[dict[str, Any]]:
    """Resource rows for *chat*, most recently written first."""
    msgs = [
        m
        for m in db.scalars(
            select(PortalMessage)
            .where(PortalMessage.chat_id == chat.id)
            .order_by(PortalMessage.seq)
        )
        if m.role == "assistant"
    ]
    run_to_msg: dict[str, str] = {}
    for m in msgs:
        if m.run_id and m.run_id not in run_to_msg:
            run_to_msg[m.run_id] = m.id

    rows = writes_for_conversation(dsn, chat.conversation_key or "", run_to_msg.keys())
    folded = fold_writes(rows)
    entries: dict[str, dict[str, Any]] = {}
    for key, e in folded.items():
        msg_id = next((run_to_msg[r] for r in e["run_ids"] if r in run_to_msg), None)
        entries[key] = {**e, "message_id": msg_id}

    # Older answers: the "Wrote" list kept on the message.
    for m in msgs:
        for key in (m.context or {}).get("written_files") or []:
            if not isinstance(key, str) or not key:
                continue
            hit = entries.get(key)
            if hit is not None:
                hit["message_id"] = hit.get("message_id") or m.id
                continue
            entries[key] = {
                "key": key,
                "count": 1,
                "first_at": m.created_at,
                "last_at": m.created_at,
                "run_ids": [m.run_id] if m.run_id else [],
                "deleted": False,
                "message_id": m.id,
            }

    if not entries:
        return []
    index = {
        r.key: r
        for r in db.scalars(select(PortalFileIndex).where(PortalFileIndex.key.in_(list(entries))))
    }
    out: list[dict[str, Any]] = []
    for key, e in entries.items():
        idx = index.get(key)
        title = (idx.title if idx is not None else "") or posixpath.basename(key)
        if title.endswith(".md"):
            title = title[:-3]
        out.append(
            {
                "key": key,
                "title": title,
                "kind": kind_of(key),
                "count": max(1, int(e["count"] or 0)),
                "first_at": _iso(e["first_at"]),
                "last_at": _iso(e["last_at"]),
                "deleted": bool(e["deleted"]),
                "message_id": e.get("message_id"),
            }
        )
    out.sort(key=lambda r: r["last_at"] or "", reverse=True)
    return out


def resource_count(db: Session, dsn: str, chat: PortalChat) -> int:
    """Live (not deleted) resources of *chat*; 0 on any error."""
    try:
        return sum(1 for r in chat_resources(db, dsn, chat) if not r["deleted"])
    except Exception:  # noqa: BLE001 - never breaks the chat payload
        return 0
