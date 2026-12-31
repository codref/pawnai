"""HTTP routes for the Pawn portal (``/v1/portal/*``). See docs/PORTAL.md.

Single-user: every route uses the shared API bearer token. Chats, folders,
clips, annotations and the workspace layout live in Postgres
(``portal_models``); files are the S3 vault through :class:`VaultStore`.

Collections are small (one user), so tag filters, tag trees and sorting run
in Python over the selected rows instead of JSON-specific SQL, which keeps the
same code on Postgres and the SQLite test database.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import mimetypes
import re
import uuid
import weakref
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, Iterable, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Text, cast, delete, func, or_, select, update
from sqlalchemy.orm import Session

from pawn_agent.core.quality import SYSTEM_PREFIX, is_system_chat
from pawn_core.database import _get_session
from pawn_core.vault import (
    VaultConflict,
    VaultError,
    VaultNotFound,
    VaultStat,
    VaultStore,
    VaultWriteDenied,
    dump_frontmatter,
    is_encrypted_key,
    is_obsidian_meta,
    is_under_agent_root,
    normalize_vault_key,
    parse_frontmatter,
    user_writes,
)
from pawn_server.core import (
    file_index,
    note_meta,
    note_store,
    portal_styles,
    quality_api,
    reader_sync,
    shares,
    vault_unzip,
)
from pawn_server.core.chat_resources import chat_resources, resource_count
from pawn_server.core.portal_models import (
    PortalAnnotation,
    PortalChat,
    PortalChatFolder,
    PortalClip,
    PortalFileIndex,
    PortalFileTags,
    PortalMessage,
    PortalWorkspace,
)
from pawn_server.core.progress import SSE_HEADERS

logger = logging.getLogger(__name__)

CHAT_SORTS = ("updated", "created", "name", "tag")
TARGET_KINDS = ("message", "file", "item", "session", "clip", "capture", "event", "web")
_TITLE_LEN = 80
_TEXT_SUFFIXES = (".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".base", ".canvas")


# Seconds a saved note stays quiet before it is re-indexed (autosave).
_INDEX_DELAY = 5.0

# One lock per vault key around "check the etag, then write".
_save_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()


def _save_lock(key: str) -> asyncio.Lock:
    lock = _save_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _save_locks[key] = lock
    return lock


# ── helpers ───────────────────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def _new_id() -> str:
    return uuid.uuid4().hex


def clean_tags(tags: Optional[Iterable[str]]) -> list[str]:
    """Normalize hierarchical tags: trim, collapse slashes, drop ``#``, dedupe."""
    out: list[str] = []
    for raw in tags or []:
        parts = [p.strip() for p in str(raw).strip().lstrip("#").split("/")]
        tag = "/".join(p for p in parts if p)
        if tag and tag not in out:
            out.append(tag)
    return out


def tag_matches(tags: Optional[list[str]], prefix: str) -> bool:
    """True when any tag equals *prefix* or sits below it in the hierarchy."""
    want = "/".join(clean_tags([prefix]))
    return any(t == want or t.startswith(want + "/") for t in tags or [])


def build_tag_tree(tag_lists: Iterable[Optional[list[str]]]) -> list[dict[str, Any]]:
    """Tree of ``{name, path, count, children}``; a node counts its subtree."""
    root: dict[str, Any] = {"children": {}}
    for tags in tag_lists:
        seen: set[str] = set()
        for tag in tags or []:
            node = root
            path: list[str] = []
            for part in tag.split("/"):
                path.append(part)
                key = "/".join(path)
                child = node["children"].setdefault(
                    part, {"name": part, "path": key, "count": 0, "children": {}}
                )
                if key not in seen:
                    child["count"] += 1
                    seen.add(key)
                node = child

    def _out(node: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {**child, "children": _out(child)}
            for _, child in sorted(node["children"].items(), key=lambda kv: kv[0].lower())
        ]

    return _out(root)


def rename_tag(tags: Optional[list[str]], src: str, dst: str) -> Optional[list[str]]:
    """Rewrite the *src* prefix to *dst*; returns ``None`` when nothing changed."""
    changed = False
    out: list[str] = []
    for tag in tags or []:
        if tag == src or tag.startswith(src + "/"):
            tag = dst + tag[len(src) :]
            changed = True
        if tag not in out:
            out.append(tag)
    return out if changed else None


def sort_chats(chats: list[PortalChat], sort: str, order: str) -> list[PortalChat]:
    reverse = order == "desc"
    if sort == "name":
        return sorted(chats, key=lambda c: (c.title or "").lower(), reverse=reverse)
    if sort == "created":
        return sorted(chats, key=lambda c: c.created_at or datetime.min, reverse=reverse)
    if sort == "tag":
        # Untagged chats always sort last; within a tag, by name.
        tagged = [c for c in chats if c.tags]
        untagged = [c for c in chats if not c.tags]
        tagged.sort(
            key=lambda c: (sorted(c.tags or [])[0].lower(), (c.title or "").lower()),
            reverse=reverse,
        )
        untagged.sort(key=lambda c: (c.title or "").lower())
        return tagged + untagged
    return sorted(
        chats,
        key=lambda c: c.last_message_at or c.updated_at or c.created_at or datetime.min,
        reverse=reverse,
    )


def _origin_out(origin: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """A chat's origin for clients: without the stored page text (web origins)."""
    if not origin or "page_text" not in origin:
        return origin
    return {k: v for k, v in origin.items() if k != "page_text"}


def _chat_out(chat: PortalChat, *, message_count: Optional[int] = None) -> dict[str, Any]:
    out = {
        "id": chat.id,
        "conversation_key": chat.conversation_key,
        "title": chat.title,
        "folder_id": chat.folder_id,
        "position": chat.position,
        "tags": list(chat.tags or []),
        "pinned": chat.pinned,
        "archived": chat.archived,
        "parent_chat_id": chat.parent_chat_id,
        "fork_from_message_id": chat.fork_from_message_id,
        "origin": _origin_out(chat.origin),
        "title_auto": bool(chat.title_auto),
        "tags_auto": bool(chat.tags_auto),
        "last_message_at": _iso(chat.last_message_at),
        "created_at": _iso(chat.created_at),
        "updated_at": _iso(chat.updated_at),
    }
    if message_count is not None:
        out["message_count"] = message_count
    return out


def _pulse_count(db: Session, chat: PortalChat) -> int:
    """Live pulses this chat started, or that a pulse side chat is about."""
    try:
        from pawn_agent.utils.db import BrowsePulse  # noqa: PLC0415

        count = db.scalar(
            select(func.count()).where(
                BrowsePulse.origin_conversation == chat.conversation_key,
                BrowsePulse.status != "rejected",
            )
        )
    except Exception:  # noqa: BLE001 - no pulse tables yet
        return 0
    count = int(count or 0) + _subscribed_count(db, chat)
    if not count and (chat.origin or {}).get("kind") == "pulse":
        return 1
    return count


def _subscribed_count(db: Session, chat: PortalChat) -> int:
    """Pulses this chat (or its board) subscribes to."""
    try:
        from pawn_agent.utils.db import BrowsePulse, BrowsePulseSubscription  # noqa: PLC0415
        from pawn_server.core.boards import board_for_origin  # noqa: PLC0415

        board = board_for_origin(chat.origin)
        target = (
            (BrowsePulseSubscription.target_kind == "board")
            & (BrowsePulseSubscription.target_ref == board)
            if board
            else (BrowsePulseSubscription.target_kind == "chat")
            & (BrowsePulseSubscription.target_ref == chat.conversation_key)
        )
        return int(
            db.scalar(
                select(func.count())
                .select_from(BrowsePulseSubscription)
                .join(BrowsePulse, BrowsePulse.id == BrowsePulseSubscription.pulse_id)
                .where(target, BrowsePulse.status != "rejected")
            )
            or 0
        )
    except Exception:  # noqa: BLE001 - no subscription table yet
        return 0


def _message_out(msg: PortalMessage) -> dict[str, Any]:
    return {
        "id": msg.id,
        "chat_id": msg.chat_id,
        "seq": msg.seq,
        "role": msg.role,
        "content": msg.content,
        "context": msg.context or {},
        "run_id": msg.run_id,
        "model": msg.model,
        "created_at": _iso(msg.created_at),
        "archived": msg.archived_at is not None,
    }


def _background_model(cfg: Any) -> Optional[str]:
    """The catalog id a turn without a model ran on (best effort)."""
    try:
        from pawn_agent.utils.model_catalog import get_background_model  # noqa: PLC0415

        return get_background_model(cfg) or None
    except Exception:  # noqa: BLE001
        return None


def _messages_out(db: Session, msgs: list[PortalMessage]) -> list[dict[str, Any]]:
    """Serialized messages; an assistant message with no ``model`` gets the one its agent run
    recorded (voice mirrors and turns on the background model never stored it)."""
    out = [_message_out(m) for m in msgs]
    missing = {m.run_id for m in msgs if m.role == "assistant" and m.run_id and not m.model}
    if not missing:
        return out
    try:
        from pawn_agent.utils.db import AgentRun  # noqa: PLC0415

        with db.begin_nested():
            run_models = dict(
                db.execute(
                    select(AgentRun.id, AgentRun.model).where(AgentRun.id.in_(missing))
                ).all()
            )
    except Exception as exc:  # noqa: BLE001 - no agent_runs table: leave models empty
        logger.debug("portal: run models not looked up: %s", exc)
        return out
    for item in out:
        if not item["model"] and item["role"] == "assistant" and item["run_id"]:
            item["model"] = run_models.get(item["run_id"]) or None
    return out


# System chats (one per quality issue) are listed by the quality API only.
_NOT_SYSTEM = PortalChat.id.not_like(f"{SYSTEM_PREFIX}%")


def _with_marks(cfg: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``flag`` to answers the user flagged or a quality check caught."""
    answers = [(r["id"], r["run_id"]) for r in rows if r["role"] == "assistant"]
    found = quality_api.marks(cfg, answers) if answers else {}
    for row in rows:
        if row["id"] in found:
            row["flag"] = found[row["id"]]
    return rows


def _folder_out(folder: PortalChatFolder) -> dict[str, Any]:
    return {
        "id": folder.id,
        "parent_id": folder.parent_id,
        "name": folder.name,
        "position": folder.position,
        "created_at": _iso(folder.created_at),
        "updated_at": _iso(folder.updated_at),
    }


def _clip_out(clip: PortalClip) -> dict[str, Any]:
    return {
        "id": clip.id,
        "chat_id": clip.chat_id,
        "message_ids": list(clip.message_ids or []),
        "title": clip.title,
        "tags": list(clip.tags or []),
        "content_md": clip.content_md,
        "vault_key": clip.vault_key,
        "created_at": _iso(clip.created_at),
        "updated_at": _iso(clip.updated_at),
    }


def _annotation_out(ann: PortalAnnotation) -> dict[str, Any]:
    return {
        "id": ann.id,
        "target_kind": ann.target_kind,
        "target_ref": ann.target_ref,
        "anchor": ann.anchor,
        "body_md": ann.body_md,
        "tags": list(ann.tags or []),
        "color": ann.color,
        "side_chat_id": ann.side_chat_id,
        "created_at": _iso(ann.created_at),
        "updated_at": _iso(ann.updated_at),
    }


def _annotation_context(db: Session, anns: list[PortalAnnotation]) -> dict[str, dict[str, Any]]:
    """Where each annotation lives, for search hits: the chat of a message."""
    msg_ids = {a.target_ref for a in anns if a.target_kind == "message"}
    clip_ids = {a.target_ref for a in anns if a.target_kind == "clip"}
    msgs = (
        {m.id: m for m in db.scalars(select(PortalMessage).where(PortalMessage.id.in_(msg_ids)))}
        if msg_ids
        else {}
    )
    chats = (
        {
            c.id: c
            for c in db.scalars(
                select(PortalChat).where(PortalChat.id.in_({m.chat_id for m in msgs.values()}))
            )
        }
        if msgs
        else {}
    )
    clips = (
        {c.id: c for c in db.scalars(select(PortalClip).where(PortalClip.id.in_(clip_ids)))}
        if clip_ids
        else {}
    )
    out: dict[str, dict[str, Any]] = {}
    for a in anns:
        if a.target_kind == "message" and a.target_ref in msgs:
            chat = chats.get(msgs[a.target_ref].chat_id)
            out[a.id] = {
                "chat_id": msgs[a.target_ref].chat_id,
                "chat_title": chat.title if chat else "",
                "label": (chat.title if chat else "") or "Chat",
            }
        elif a.target_kind == "clip" and a.target_ref in clips:
            out[a.id] = {"label": clips[a.target_ref].title or "Clip"}
        elif a.target_kind == "file":
            out[a.id] = {"label": a.target_ref.rsplit("/", 1)[-1]}
        elif a.target_kind == "web":
            page = (a.anchor or {}).get("page") or {}
            out[a.id] = {"label": page.get("title") or a.target_ref, "url": a.target_ref}
    return out


def new_chat(
    db: Session,
    *,
    title: str = "",
    folder_id: Optional[str] = None,
    tags: Optional[Iterable[str]] = None,
    parent_chat_id: Optional[str] = None,
    origin: Optional[dict[str, Any]] = None,
) -> PortalChat:
    """Insert a portal chat (``conversation_key`` ``chat:{id}``) and flush it."""
    now = _now()
    chat_id = _new_id()
    tag_list = clean_tags(tags or [])
    chat = PortalChat(
        id=chat_id,
        conversation_key=f"chat:{chat_id}",
        title=(title or "").strip(),
        folder_id=folder_id,
        tags=tag_list,
        parent_chat_id=parent_chat_id,
        origin=origin,
        title_auto=not (title or "").strip(),
        tags_auto=not tag_list,
        created_at=now,
        updated_at=now,
    )
    db.add(chat)
    db.flush()
    return chat


def _get_chat(db: Session, chat_id: str) -> PortalChat:
    chat = db.get(PortalChat, chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


def _messages(db: Session, chat_id: str, *, archived: bool = True) -> list[PortalMessage]:
    stmt = select(PortalMessage).where(PortalMessage.chat_id == chat_id)
    if not archived:
        stmt = stmt.where(PortalMessage.archived_at.is_(None))
    return list(db.scalars(stmt.order_by(PortalMessage.seq)))


def parse_archive_before(value: str, now: Optional[datetime] = None) -> datetime:
    """``2026-12-01``, an ISO timestamp, or ``30d`` / ``2w`` (ago) → naive UTC.

    A bare date means its midnight in UTC; the portal sends the user's local
    midnight as a full timestamp instead.
    """
    text = (value or "").strip()
    now = now or _now()
    m = re.fullmatch(r"(\d+)\s*([dw])", text, re.I)
    if m:
        days = int(m.group(1)) * (7 if m.group(2).lower() == "w" else 1)
        return now - timedelta(days=days)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Not a date: {value!r} (use YYYY-MM-DD or 30d)") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def archive_messages(db: Session, chat_id: str, before: datetime) -> int:
    """Archive every message of *chat_id* created before *before*; returns how many."""
    result = db.execute(
        update(PortalMessage)
        .where(
            PortalMessage.chat_id == chat_id,
            PortalMessage.created_at < before,
            PortalMessage.archived_at.is_(None),
        )
        .values(archived_at=_now())
    )
    return int(result.rowcount or 0)


def unarchive_messages(db: Session, chat_id: str) -> int:
    result = db.execute(
        update(PortalMessage)
        .where(PortalMessage.chat_id == chat_id, PortalMessage.archived_at.is_not(None))
        .values(archived_at=None)
    )
    return int(result.rowcount or 0)


def _archive_state(db: Session, chat_id: str) -> dict[str, Any]:
    count, latest = db.execute(
        select(func.count(), func.max(PortalMessage.created_at)).where(
            PortalMessage.chat_id == chat_id, PortalMessage.archived_at.is_not(None)
        )
    ).one()
    return {"archived_messages": int(count or 0), "archived_until": _iso(latest)}


def _title_from(text: str) -> str:
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return line[:_TITLE_LEN].rstrip() + ("…" if len(line) > _TITLE_LEN else "")


def _folder_descendants(db: Session, folder_id: str) -> set[str]:
    folders = list(db.scalars(select(PortalChatFolder)))
    children: dict[Optional[str], list[str]] = {}
    for f in folders:
        children.setdefault(f.parent_id, []).append(f.id)
    out: set[str] = set()
    stack = [folder_id]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child not in out:
                out.add(child)
                stack.append(child)
    return out


def _persist_images(cfg: Any, images: list["PortalImage"]) -> list[dict]:
    """Store sent images in the vault scratch dir so reloads and forks can show them.

    Failures degrade to metadata-only entries; the turn itself is not blocked.
    """
    out: list[dict] = []
    store = _store(cfg)
    for image in images:
        entry: dict[str, Any] = {
            "filename": image.filename,
            "media_type": image.media_type,
            "role": image.role,
        }
        try:
            data = base64.b64decode(image.data_base64, validate=False)
            if len(data) <= MAX_MESSAGE_IMAGE_BYTES:
                name = _safe_filename(image.filename or "image").replace(" ", "_") or "image"
                key = f"{scratch_dir(cfg)}/chat-images/{uuid.uuid4().hex[:12]}-{name}"
                store.write_bytes(
                    key, data, content_type=image.media_type or "application/octet-stream"
                )
                entry["path"] = key
        except Exception:  # noqa: BLE001 - best effort persistence
            logger.warning("could not persist chat image %s", image.filename, exc_info=True)
        out.append(entry)
    return out


def scratch_dir(cfg: Any) -> str:
    portal = getattr(cfg, "portal", None)
    configured = (getattr(portal, "scratch_dir", "") or "").strip()
    if configured:
        root = getattr(getattr(cfg, "vault", None), "agent_root", "Pawn") or "Pawn"
        return normalize_vault_key(configured.replace("{agent_root}", root))
    root = getattr(getattr(cfg, "vault", None), "agent_root", "Pawn") or "Pawn"
    return f"{normalize_vault_key(root)}/Scratch"


def _store(cfg: Any) -> VaultStore:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    try:
        return vault_store_from_config(cfg)
    except Exception as exc:  # noqa: BLE001 - surfaced as 503
        raise HTTPException(status_code=503, detail=f"Vault is not configured: {exc}") from exc


def _vault_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, VaultNotFound):
        return HTTPException(status_code=404, detail=f"Not found: {exc}")
    if isinstance(exc, VaultWriteDenied):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, VaultConflict):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


def _visible_key(key: str) -> bool:
    return not is_obsidian_meta(key) and not key.startswith(".") and "/." not in key


def list_folder(
    keys: Iterable[str | VaultStat],
    prefix: str,
    tags: Optional[dict[str, list[str]]] = None,
    markers: Iterable[str] = (),
) -> dict[str, Any]:
    """One level of a vault listing: direct files plus synthesized subfolders.

    With :class:`VaultStat` entries, files carry ``modified``/``size`` and
    folders the newest ``modified`` below them. *markers* are folder keys that
    exist without files.
    """
    base = normalize_vault_key(prefix)
    base = base + "/" if base else ""
    folders: dict[str, dict[str, Any]] = {}
    files: list[tuple[str, Optional[VaultStat]]] = []
    for entry in keys:
        stat = entry if isinstance(entry, VaultStat) else None
        key = stat.key if stat else str(entry)
        if not key.startswith(base) or not _visible_key(key):
            continue
        rest = key[len(base) :]
        modified = _naive(stat.last_modified) if stat else None
        if "/" in rest:
            name = rest.split("/", 1)[0]
            folder = folders.setdefault(name, {"count": 0, "modified": None})
            folder["count"] += 1
            if modified and (folder["modified"] is None or modified > folder["modified"]):
                folder["modified"] = modified
        else:
            files.append((key, stat))
    for marker in markers:
        rest = marker[len(base) :] if marker.startswith(base) else ""
        if rest and _visible_key(marker):
            folders.setdefault(rest.split("/", 1)[0], {"count": 0, "modified": None})
    tags = tags or {}
    return {
        "prefix": base.rstrip("/"),
        "folders": [
            {
                "name": name,
                "path": base + name,
                "count": info["count"],
                "modified": _iso(info["modified"]),
            }
            for name, info in sorted(folders.items(), key=lambda kv: kv[0].lower())
        ],
        "files": [
            {
                "name": key[len(base) :],
                "path": key,
                "modified": _iso(_naive(stat.last_modified)) if stat else None,
                "size": stat.size if stat else None,
                "tags": tags.get(key, []),
            }
            for key, stat in sorted(files, key=lambda kv: kv[0].lower())
        ],
    }


def _naive(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def file_tags_map(db: Session, keys: Iterable[str]) -> dict[str, list[str]]:
    """Effective tags per key: indexed (frontmatter ∪ stored), else stored."""
    wanted = list(keys)
    if not wanted:
        return {}
    out: dict[str, list[str]] = {}
    for key, tags in db.execute(
        select(PortalFileIndex.key, PortalFileIndex.tags).where(PortalFileIndex.key.in_(wanted))
    ).all():
        if tags:
            out[key] = list(tags)
    for key, tags in db.execute(
        select(PortalFileTags.key, PortalFileTags.tags).where(PortalFileTags.key.in_(wanted))
    ).all():
        merged = out.setdefault(key, [])
        for t in tags or []:
            if t not in merged:
                merged.append(t)
    return out


def _tagged_file_keys(db: Session) -> list[str]:
    keys = {k for k, tags in db.execute(select(PortalFileIndex.key, PortalFileIndex.tags)) if tags}
    keys.update(db.scalars(select(PortalFileTags.key)))
    return sorted(keys)


def split_query(q: str) -> tuple[str, list[str]]:
    """Split ``#tag`` tokens out of a search query: ``(text, tags)``."""
    words: list[str] = []
    tags: list[str] = []
    for token in (q or "").split():
        if token.startswith("#") and len(token) > 1:
            tags.extend(clean_tags([token]))
        else:
            words.append(token)
    return " ".join(words).strip(), tags


def _rewrite_note_tags(store: VaultStore, key: str, src: str, dst: str) -> bool:
    """Rename a tag inside a writable note's frontmatter; True when written."""
    stat = store.stat(key)
    if stat is None:
        return False
    text = store.read(key)
    store.assert_writable(key, existing_body=text)
    meta, body = parse_frontmatter(text)
    new = rename_tag(file_index.frontmatter_tags(meta), src, dst)
    if new is None:
        return False
    meta.pop("tag", None)
    meta["tags"] = new
    store.write_if_unchanged(key, dump_frontmatter(meta, body), stat.etag)
    return True


def _move_file_rows(cfg: Any, pairs: list[tuple[str, str]]) -> None:
    """Carry what Pawn stores about files (tags, look, notes, index) to new keys."""
    new = dict(pairs)
    with _get_session(cfg.db_dsn) as db:
        for row in list(db.scalars(select(PortalFileTags).where(PortalFileTags.key.in_(new)))):
            target = db.get(PortalFileTags, new[row.key]) or PortalFileTags(key=new[row.key])
            target.tags = list(row.tags or [])
            target.updated_at = _now()
            db.add(target)
            db.delete(row)
        for src in portal_styles.styled_refs(db, "file", list(new)):
            portal_styles.move_entry_style(db, "file", src, new[src])
        for ann in db.scalars(
            select(PortalAnnotation).where(
                PortalAnnotation.target_kind == "file", PortalAnnotation.target_ref.in_(new)
            )
        ):
            ann.target_ref = new[ann.target_ref]
        for chat in db.scalars(select(PortalChat).where(PortalChat.origin.isnot(None))):
            origin = chat.origin or {}
            if origin.get("kind") == "file" and origin.get("ref") in new:
                chat.origin = {**origin, "ref": new[origin["ref"]]}
        db.flush()
        # Move the extracted text too: image captions cost a model call.
        db.execute(delete(PortalFileIndex).where(PortalFileIndex.key.in_(new.values())))
        indexed = select(PortalFileIndex.key).where(PortalFileIndex.key.in_(new))
        for key in list(db.scalars(indexed)):
            db.execute(
                update(PortalFileIndex).where(PortalFileIndex.key == key).values(key=new[key])
            )
    note_store.move_edits(cfg, pairs)


def _save_file(cfg: Any, store: VaultStore, key: str, content: str, etag: str) -> dict[str, Any]:
    """Write one file for the portal editor: etag check, metadata stamp, PUT."""
    current = store.stat(key)
    if etag:
        if current is None:
            raise VaultConflict(f"{key!r}: the file no longer exists")
        if current.etag and current.etag != etag.strip().strip('"'):
            raise VaultConflict(f"{key!r} changed since it was read")
    elif current is not None:
        raise VaultConflict(f"{key!r} already exists")
    front = head = ""
    title = key.rsplit("/", 1)[-1]
    auto: Optional[str] = None
    if key.endswith(".md"):
        # Check the guards on the user's text, before the stamp is added.
        store.assert_writable(key, new_body=content)
        goals = getattr(getattr(cfg, "coworker", None), "goals_path", None) or "Goals.md"
        created = _naive(current.last_modified) if current else None
        # The user's own notes keep their frontmatter, unless Pawn already
        # stamps them or may edit them.
        own = current is not None and not is_under_agent_root(key, store.agent_root)
        if own:
            meta = parse_frontmatter(content)[0]
            own = not (meta.get("id") or meta.get("pawn"))
        auto = note_meta.auto_title(key, note_meta.split_head(content)[1])
        done = note_meta.stamp(
            key,
            content,
            now=_now(),
            created=created,
            last_auto_title=note_store.last_auto_title(cfg, key),
            skip=(normalize_vault_key(goals), *([key] if own else [])),
        )
        content, front, head, title = done.content, done.front, done.head, done.title
    stat = store.write(key, content)
    note_store.record_edit(cfg, key, title, auto)
    return {
        "key": stat.key,
        "etag": stat.etag,
        "size": stat.size,
        "front": front,
        "head": head,
    }


def _drop_file_rows(cfg: Any, keys: list[str]) -> None:
    with _get_session(cfg.db_dsn) as db:
        db.execute(delete(PortalFileTags).where(PortalFileTags.key.in_(keys)))
        db.execute(delete(PortalFileIndex).where(PortalFileIndex.key.in_(keys)))
        for key in portal_styles.styled_refs(db, "file", keys):
            portal_styles.drop_entry_style(db, "file", key)
    note_store.drop_edits(cfg, keys)


def _upload_base(cfg: Any, folder: str) -> str:
    """Folder prefix for uploads: ``""`` means the scratchpad, ``/`` the vault root."""
    if folder.strip() == "/":
        return ""
    return (normalize_vault_key(folder).rstrip("/") or scratch_dir(cfg)) + "/"


def _file_tags_state(cfg: Any, store: VaultStore, key: str) -> dict[str, Any]:
    """``{key, tags, frontmatter, stored, source}`` for one vault file."""
    fm: list[str] = []
    writable = False
    if key.endswith(".md"):
        try:
            text = store.read(key)
        except VaultNotFound as exc:
            raise HTTPException(status_code=404, detail="Not found") from exc
        fm = file_index.frontmatter_tags(parse_frontmatter(text)[0])
        try:
            store.assert_writable(key, existing_body=text)
            writable = True
        except VaultWriteDenied:
            writable = False
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalFileTags, key)
        stored = list(row.tags or []) if row else []
    tags = list(fm) + [t for t in stored if t not in fm]
    return {
        "key": key,
        "tags": tags,
        "frontmatter": fm,
        "stored": stored,
        "source": "frontmatter" if writable else "db",
    }


def _set_file_tags(cfg: Any, store: VaultStore, key: str, tags: list[str]) -> dict[str, Any]:
    """Frontmatter for writable notes, ``portal_file_tags`` for everything else."""
    if key.endswith(".md"):
        stat = store.stat(key)
        if stat is None:
            raise VaultNotFound(key)
        text = store.read(key)
        try:
            store.assert_writable(key, existing_body=text)
            writable = True
        except VaultWriteDenied:
            writable = False
        meta, body = parse_frontmatter(text)
        if writable:
            meta.pop("tag", None)
            if tags:
                meta["tags"] = tags
            else:
                meta.pop("tags", None)
            store.write_if_unchanged(key, dump_frontmatter(meta, body), stat.etag)
            with _get_session(cfg.db_dsn) as db:
                db.execute(delete(PortalFileTags).where(PortalFileTags.key == key))
        else:
            fm = file_index.frontmatter_tags(meta)
            _store_file_tags(cfg, key, [t for t in tags if t not in fm])
        file_index.index_keys(cfg, [key], store)
    else:
        if store.stat(key) is None:
            raise VaultNotFound(key)
        _store_file_tags(cfg, key, tags)
        file_index.refresh_tags(cfg, key, [])
    return _file_tags_state(cfg, store, key)


def _store_file_tags(cfg: Any, key: str, tags: list[str]) -> None:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalFileTags, key)
        if not tags:
            if row is not None:
                db.delete(row)
            return
        if row is None:
            row = PortalFileTags(key=key)
            db.add(row)
        row.tags = tags
        row.updated_at = _now()


# ── request bodies ────────────────────────────────────────────────────────────


class ChatCreate(BaseModel):
    title: str = ""
    folder_id: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    parent_chat_id: Optional[str] = None
    origin: Optional[dict[str, Any]] = None


class ChatPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    folder_id: Optional[str] = None
    position: Optional[int] = None
    tags: Optional[list[str]] = None
    pinned: Optional[bool] = None
    archived: Optional[bool] = None
    # Explicit "move to Unfiled" (folder_id null is otherwise "unchanged").
    unfile: bool = False
    # Side chats: promoting keeps ``origin`` as a link but drops the badge and
    # the nesting under the parent (``origin.promoted``).
    promoted: Optional[bool] = None


class ChatArchive(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # YYYY-MM-DD, an ISO timestamp, or "30d" / "2w": messages older than this.
    before: str


class ChatsMove(BaseModel):
    ids: list[str]
    folder_id: Optional[str] = None


class FolderCreate(BaseModel):
    name: str
    parent_id: Optional[str] = None
    position: int = 0


class FolderPatch(BaseModel):
    name: Optional[str] = None
    parent_id: Optional[str] = None
    position: Optional[int] = None
    to_root: bool = False


class TagRename(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    src: str = Field(alias="from")
    dst: str = Field(alias="to")


class PortalContextNote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str
    content: Optional[str] = None
    inline: bool = True


class PortalImage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    filename: str
    media_type: str = ""
    data_base64: str
    role: str = "question"


MAX_MESSAGE_IMAGES = 4
MAX_MESSAGE_IMAGE_BYTES = 4 * 1024 * 1024


class MessageCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str = ""
    active_note: Optional[PortalContextNote] = None
    selection: Optional[str] = None
    context: list[PortalContextNote] = Field(default_factory=list)
    images: list[PortalImage] = Field(default_factory=list)
    model: Optional[str] = None
    reasoning: Optional[str] = None
    route: Optional[str] = None
    force_caption: bool = False
    include_note_images: bool = True
    # Board chats: the cards selected on the board when the message was sent.
    board_selection: list[str] = Field(default_factory=list)


class LinkReadRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4000)


class ForkRequest(BaseModel):
    message_id: str
    title: Optional[str] = None


class ClipCreate(BaseModel):
    chat_id: Optional[str] = None
    message_ids: list[str] = Field(default_factory=list)
    title: str = ""
    tags: list[str] = Field(default_factory=list)
    # Optional explicit body (a selection); otherwise built from the messages.
    content_md: Optional[str] = None


class ClipPatch(BaseModel):
    title: Optional[str] = None
    tags: Optional[list[str]] = None
    content_md: Optional[str] = None


class ClipSave(BaseModel):
    path: Optional[str] = None


class AnnotationCreate(BaseModel):
    target_kind: str
    target_ref: str
    anchor: Optional[dict[str, Any]] = None
    body_md: str = ""
    tags: list[str] = Field(default_factory=list)
    color: Optional[str] = None
    side_chat_id: Optional[str] = None


class AnnotationPatch(BaseModel):
    anchor: Optional[dict[str, Any]] = None
    body_md: Optional[str] = None
    tags: Optional[list[str]] = None
    color: Optional[str] = None
    side_chat_id: Optional[str] = None


class FileWrite(BaseModel):
    key: str
    content: str
    # Empty = create (must not exist); otherwise the etag last read.
    etag: str = ""


class NoteCryptoPut(BaseModel):
    kdf: str = Field(pattern="^PBKDF2-SHA256$")
    iter: int = Field(ge=100_000, le=10_000_000)
    salt: str = Field(min_length=16, max_length=200)
    check: str = Field(min_length=1, max_length=2000)


class FileTagsPut(BaseModel):
    key: str
    tags: list[str] = Field(default_factory=list)


class FileMove(BaseModel):
    src: str
    dst: str
    overwrite: bool = False


class VaultFolderCreate(BaseModel):
    path: str


class VaultFolderMove(BaseModel):
    src: str
    dst: str


class FileUnzip(BaseModel):
    key: str
    # Target folder; default: a folder named after the archive, beside it.
    folder: str = ""
    overwrite: bool = False


class WorkspacePut(BaseModel):
    layout: dict[str, Any] = Field(default_factory=dict)
    name: str = "default"


# ── portal mirror hooks for the shared chat stream ────────────────────────────


def _item_context(cfg: Any, item_id: str) -> tuple[Optional[str], list[dict]]:
    """A coworker item as side-chat grounding: its text, quote and reason."""
    try:
        from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

        item = itemdb.get_item(cfg.db_dsn, item_id)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("item origin lookup failed: %s", exc)
        return None, []
    if not item:
        return None, []
    parts = [
        f"Coworker item ({item.get('kind') or 'item'}, {item.get('status') or 'new'}): {item.get('text') or ''}"
    ]
    if item.get("quote"):
        parts.append(f"Quote: {item['quote']}")
    if item.get("reason"):
        parts.append(f"Why it surfaced: {item['reason']}")
    if item.get("source_kind") or item.get("source_ref"):
        parts.append(
            f"Source: {item.get('source_kind') or ''} {item.get('source_ref') or ''}".strip()
        )
    notes = [{"path": str(item["note_key"]), "inline": True}] if item.get("note_key") else []
    return "\n".join(parts), notes


def _merge_quote(quote: Optional[str], extra: Optional[str]) -> Optional[str]:
    parts = [p.strip() for p in (quote, extra) if p and str(p).strip()]
    return "\n\n".join(parts) or None


def _clock(seconds: float) -> str:
    """Name a transcript offset as ``m:ss`` or ``h:mm:ss``."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _read_note(cfg: Any, path: str) -> Optional[str]:
    try:
        return _store(cfg).read(path)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("origin note %s unavailable: %s", path, exc)
        return None


def _session_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """Transcript note when mapped; otherwise a header plus the transcript tool hint."""
    sid = str(origin.get("ref") or "").strip()
    detail: dict[str, Any] = {
        "session_id": sid,
        "title": sid,
        "speakers": [],
        "transcript_path": None,
    }
    try:
        from pawn_server.core.sessions_api import get_session  # noqa: PLC0415

        detail = get_session(cfg, sid)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("session origin lookup failed: %s", exc)

    title = str(detail.get("title") or sid)
    when = str(detail.get("created_at") or detail.get("updated_at") or "")
    speakers = [str(s) for s in (detail.get("speakers") or []) if str(s).strip()]
    path = str(detail.get("transcript_path") or "").strip()
    lines = [f"Session: {title}"]
    if when:
        lines.append(f"Date: {when}")
    if path:
        lines.append(f"Speakers: {', '.join(speakers)}" if speakers else "Speakers: unknown")
    else:
        lines.append(f"Speakers: {', '.join(speakers) if speakers else 'unknown'}")
    lines.append(f"Session id: {sid}")
    notes: list[dict] = []
    if path:
        notes.append({"path": path, "inline": True})
    else:
        lines.append(f"use `session_transcript --session-id {sid}`")
    raw_t = origin.get("t")
    if raw_t is not None and str(raw_t).strip() != "":
        try:
            secs = float(raw_t)
            lines.append(f"Timestamp: {_clock(secs)} ({secs:g}s)")
        except (TypeError, ValueError):
            lines.append(f"Timestamp: {raw_t}")
    return "\n".join(lines), notes


def _event_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """Inline the event note (its body includes ``## Prep``)."""
    eid = str(origin.get("ref") or "").strip()
    try:
        from pawn_server.core.planner import find_event_by_id  # noqa: PLC0415

        ev = find_event_by_id(cfg, eid)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("event origin lookup failed: %s", exc)
        return f"Event: {eid}", []
    path = str(ev.get("path") or "").strip()
    notes = [{"path": path, "inline": True}] if path else []
    title = str(ev.get("title") or eid)
    start = str(ev.get("start") or "")
    line = f"Event: {title}" + (f" ({start})" if start else "")
    return line, notes


def _render_day(day: dict[str, Any]) -> str:
    """Compact text of one planner day, for a side chat's first turn."""
    lines = [f"Day {day.get('date') or ''}"]
    events = list(day.get("events") or [])
    if events:
        lines.append("Events:")
        for ev in events:
            if not isinstance(ev, dict):
                continue
            start = str(ev.get("start") or "")
            end = str(ev.get("end") or "")
            clock = ""
            if "T" in start:
                clock = start.split("T", 1)[1][:5]
                if "T" in end:
                    clock += "–" + end.split("T", 1)[1][:5]
            title = str(ev.get("title") or "Untitled")
            bits = [b for b in (clock, title) if b]
            attendees = [str(a) for a in (ev.get("attendees") or []) if str(a).strip()]
            if attendees:
                bits.append("(" + ", ".join(attendees[:6]) + ")")
            lines.append("- " + " ".join(bits))
    else:
        lines.append("Events: none")
    sessions = [s for s in (day.get("sessions") or []) if isinstance(s, dict)]
    if sessions:
        lines.append("Sessions:")
        for sess in sessions:
            dur = sess.get("duration_seconds")
            dur_s = ""
            try:
                if dur is not None:
                    dur_s = f" ({int(float(dur) // 60)}m)"
            except (TypeError, ValueError):
                dur_s = ""
            lines.append(f"- {sess.get('title') or sess.get('session_id')}{dur_s}")
    others = day.get("other_items") or []
    lines.append(f"Open TODOs: {len(others) if isinstance(others, list) else 0}")
    lines.append("Use the day_plan skill.")
    return "\n".join(lines)


def _day_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    ref = str(origin.get("ref") or "").strip()
    try:
        from pawn_server.core.planner import build_day  # noqa: PLC0415

        payload = build_day(cfg, ref)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("day origin lookup failed: %s", exc)
        payload = {"date": ref, "events": [], "sessions": [], "other_items": []}
    return _render_day(payload), []


def _people_note_path(cfg: Any, speaker_id: str) -> str:
    try:
        from pawn_agent.core.people.notes import people_note_key  # noqa: PLC0415

        return people_note_key(cfg, speaker_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug("people note path failed: %s", exc)
        return f"People/{speaker_id}.md"


def _speaker_summary(cfg: Any, speaker_id: str) -> str:
    lines = [f"Speaker id: {speaker_id}"]
    try:
        from pawn_diarize.core.speaker_gallery import SpeakerGallery  # noqa: PLC0415

        gallery = SpeakerGallery(cfg.db_dsn, config=getattr(cfg, "speakers", None))
        speaker = gallery.get_speaker(speaker_id) or gallery.find_speaker_by_name(speaker_id)
        if speaker is None:
            return "\n".join(lines)
        enrollments = gallery.list_enrollments(speaker.id)
        seconds = sum(float(getattr(row, "duration", 0) or 0) for row in enrollments)
        aliases = ", ".join(str(a) for a in (speaker.aliases or []) if str(a).strip()) or "none"
        lines = [
            f"Speaker: {speaker.display_name} ({speaker.id})",
            f"Aliases: {aliases}",
            f"Enrollments: {len(enrollments)} ({int(seconds)}s)",
            f"Active: {'yes' if speaker.active else 'no'}",
        ]
        if getattr(speaker, "notes", None):
            lines.append(f"Notes: {speaker.notes}")
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("speaker origin lookup failed: %s", exc)
    return "\n".join(lines)


def _speaker_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """People note when it exists, plus the gallery card."""
    sid = str(origin.get("ref") or "").strip()
    path = _people_note_path(cfg, sid)
    notes: list[dict] = []
    if _read_note(cfg, path) is not None:
        notes.append({"path": path, "inline": True})
    return _speaker_summary(cfg, sid), notes


def _pulse_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """A pulse as side-chat grounding: how it runs, what it saw, its recipe note."""
    try:
        from pawn_server.core.pulses import pulse_detail  # noqa: PLC0415

        d = pulse_detail(cfg, str(origin.get("ref") or ""), sample=10)
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("pulse origin lookup failed: %s", exc)
        return None, []
    lines = [
        f"Pulse `{d['id']}` {d['name']}: {d['status']}, {d['schedule']}, alert on "
        + d["condition_kind"]
        + (f" ({d['condition']})" if d["condition"] else "")
        + (", interrupts" if d["interrupt"] else ""),
    ]
    for ev in d["events"][:8]:
        lines.append(f"- {(ev['created_at'] or '')[:16]} {ev['kind']}: {ev['text'][:200]}")
    path = d["recipe_info"].get("path")
    return "\n".join(lines), ([{"path": path, "inline": True}] if path else [])


def _drops_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """Drops as side-chat grounding ("Ask about these" on the Drops tab):
    their text, times and reminder state, plus their notes (not inline)."""
    try:
        from pawn_core import vault_config  # noqa: PLC0415
        from pawn_server.core.drops import origin_digest  # noqa: PLC0415

        store = vault_config.vault_store_from_config(cfg)
        text, paths = origin_digest(cfg, store, str(origin.get("ref") or ""))
    except Exception as exc:  # noqa: BLE001 - grounding is best effort
        logger.debug("drops origin lookup failed: %s", exc)
        return None, []
    return (text or None), [{"path": p, "inline": False} for p in paths]


#: Article text a page side chat's first turn carries when it is not saved.
WEB_ORIGIN_CHARS = 24_000


def _web_origin(cfg: Any, origin: dict[str, Any]) -> tuple[Optional[str], list[dict]]:
    """A web page side chat (docs/LIBRARY.md#ask): the saved library note
    inline, else the reader's article for the page."""
    from pawn_server.core import library  # noqa: PLC0415
    from pawn_server.core import link_preview as lp  # noqa: PLC0415

    url = str(origin.get("ref") or "")
    item = None
    try:
        lib_id = str(origin.get("library_id") or "")
        item = library.get_item(cfg.db_dsn, lib_id) if lib_id else None
        item = item or library.find_by_url(cfg.db_dsn, url)
    except Exception as exc:  # noqa: BLE001 — no library table yet: read the page
        logger.debug("web origin: library lookup failed: %s", exc)
    if item and item["kind"] == "book":
        from pawn_server.core import books  # noqa: PLC0415

        # A card, the chapter and the passage; the text itself is looked up.
        quote = str(origin.get("quote") or "")
        room = max(2_500, books.CONTEXT_CHARS - len(quote))
        part = origin.get("part")
        books.attend(cfg, item["id"], part if isinstance(part, int) else None)
        return (
            books.context_for(
                cfg,
                item["id"],
                part=part if isinstance(part, int) else None,
                quote=quote,
                start=int(origin.get("start") or 0),
                limit=room,
            ),
            [],
        )
    if item:
        return (
            f"The user is asking about a saved web article: {item['title']} ({item['url']}). "
            "Its library note (summary, the user's notes, the article) is attached.",
            [{"path": item["note_path"], "inline": True}],
        )
    supplied = bool(
        str(origin.get("page_text") or "").strip() or str(origin.get("html") or "").strip()
    )
    try:
        if supplied:
            # Sent by the browser companion: works for logged-in/intranet pages.
            read = lp.read_supplied(
                url,
                html=str(origin.get("html") or ""),
                text=str(origin.get("page_text") or ""),
                title=str(origin.get("title") or ""),
            )
        else:
            read = lp.read_page(url, cfg=cfg)
    except Exception as exc:  # noqa: BLE001 — still answer from what the user says
        return f"The user is asking about the web page {url} (it could not be read: {exc}).", []
    body = str(read.get("markdown") or read.get("text") or "")
    cut = len(body) > WEB_ORIGIN_CHARS
    how = "as the user's browser showed it" if supplied else "read by Pawn's browser"
    lines = [
        f"The user is asking about this web page ({how}; not saved in the library).",
        f"Title: {read.get('title') or ''}",
        f"URL: {read.get('url') or url}",
    ]
    if read.get("byline"):
        lines.append(f"Author: {read['byline']}")
    if read.get("published"):
        lines.append(f"Published: {read['published']}")
    lines += ["", "Article:", body[:WEB_ORIGIN_CHARS] + ("\n[… cut]" if cut else "")]
    return "\n".join(lines), []


def _quote_unless_in(origin: dict[str, Any], message: str) -> dict[str, Any]:
    """*origin* without its quote when the user's message already carries it
    (the composer was prefilled with it as a blockquote)."""
    quote = " ".join(str(origin.get("quote") or "").split())
    if not quote:
        return origin
    plain = " ".join(re.sub(r"(?m)^\s*>\s?", "", message or "").split())
    return {**origin, "quote": ""} if quote in plain else origin


def _web_origin_stored(origin: dict[str, Any]) -> dict[str, Any]:
    """A web origin as stored on the chat: page HTML sent by the browser
    companion is reduced to its article text (``page_text``, capped), so the
    chat row never holds megabytes of markup."""
    from pawn_server.core import link_preview as lp  # noqa: PLC0415

    out = dict(origin)
    html = str(out.pop("html", "") or "")
    text = str(out.get("page_text") or "")
    if len(html) > lp.MAX_SUPPLIED_HTML:
        raise HTTPException(status_code=413, detail="page HTML is larger than 2 MB")
    if html.strip():
        try:
            read = lp.read_supplied(
                str(out.get("ref") or ""), html=html, text=text, title=str(out.get("title") or "")
            )
            text = str(read.get("markdown") or read.get("text") or "")
            if read.get("title") and not out.get("title"):
                out["title"] = read["title"]
        except lp.PreviewError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if text.strip():
        out["page_text"] = text[:WEB_ORIGIN_CHARS]
    else:
        out.pop("page_text", None)
    return out


def _origin_context(
    origin: Optional[dict[str, Any]], cfg: Any = None
) -> tuple[Optional[str], list[dict]]:
    """Selection text + context notes that seed a side chat's first prompt."""
    if not origin:
        return None, []
    quote = (origin.get("quote") or "").strip() or None
    notes: list[dict] = []
    kind = origin.get("kind")
    if kind == "file" and origin.get("ref"):
        notes.append({"path": str(origin["ref"]), "inline": True})
    if kind == "item" and origin.get("ref") and cfg is not None:
        item_text, item_notes = _item_context(cfg, str(origin["ref"]))
        if item_text:
            quote = _merge_quote(quote, item_text)
        notes.extend(item_notes)
    if cfg is not None and origin.get("ref"):
        extra: Optional[str] = None
        extra_notes: list[dict] = []
        if kind == "session":
            extra, extra_notes = _session_origin(cfg, origin)
        elif kind == "event":
            extra, extra_notes = _event_origin(cfg, origin)
        elif kind == "day":
            extra, extra_notes = _day_origin(cfg, origin)
        elif kind == "speaker":
            extra, extra_notes = _speaker_origin(cfg, origin)
        elif kind == "pulse":
            extra, extra_notes = _pulse_origin(cfg, origin)
        elif kind == "web":
            extra, extra_notes = _web_origin(cfg, origin)
        elif kind == "drops":
            extra, extra_notes = _drops_origin(cfg, origin)
        if extra:
            quote = _merge_quote(quote, extra)
        notes.extend(extra_notes)
    return quote, notes


class PortalMirrorHooks:
    """Persist the user turn and the answer as ``portal_messages`` rows."""

    def __init__(self, cfg: Any, chat_id: str, body: MessageCreate, context: dict) -> None:
        self.cfg = cfg
        self.chat_id = chat_id
        self.body = body
        self.context = context
        self.answer_id: Optional[str] = None

    def _append(self, role: str, content: str, **extra: Any) -> PortalMessage:
        with _get_session(self.cfg.db_dsn) as db:
            chat = _get_chat(db, self.chat_id)
            last = db.scalar(
                select(func.max(PortalMessage.seq)).where(PortalMessage.chat_id == self.chat_id)
            )
            now = _now()
            msg = PortalMessage(
                id=_new_id(),
                chat_id=self.chat_id,
                seq=(last + 1) if last is not None else 0,
                role=role,
                content=content,
                created_at=now,
                **extra,
            )
            db.add(msg)
            chat.last_message_at = now
            chat.updated_at = now
            if role == "user" and not (chat.title or "").strip():
                chat.title = _title_from(content) or "New chat"
            db.flush()
            db.expunge(msg)
            return msg

    async def on_user(self, message: str) -> list[tuple[str, dict]]:
        msg = await asyncio.to_thread(
            self._append,
            "user",
            message,
            context=self.context or None,
            model=(self.body.model or "").strip() or None,
        )
        return [("message", {"id": msg.id, "seq": msg.seq, "role": "user"})]

    async def on_answer(
        self,
        content: str,
        *,
        run_id: Optional[str],
        written_files: list[str],
        extra_context: Optional[dict] = None,
    ) -> list[tuple[str, dict]]:
        ctx: Optional[dict] = {"written_files": written_files} if written_files else None
        if extra_context:
            ctx = {**(ctx or {}), **extra_context}
        msg = await asyncio.to_thread(
            self._append,
            "assistant",
            content,
            context=ctx,
            run_id=run_id,
            model=(self.body.model or "").strip() or _background_model(self.cfg),
        )
        self.answer_id = msg.id
        events: list[tuple[str, dict]] = [
            ("message", {"id": msg.id, "seq": msg.seq, "role": "assistant", "model": msg.model})
        ]
        try:
            from pawn_agent.utils.model_catalog import turn_model  # noqa: PLC0415

            with turn_model(msg.model):
                update = await asyncio.wait_for(
                    auto_name_chat(self.cfg, self.chat_id), _AUTONAME_TIMEOUT
                )
        except Exception as exc:  # noqa: BLE001 - naming is best effort
            logger.info("portal auto-name skipped for %s: %s", self.chat_id, exc)
            update = None
        if update:
            events.append(("chat", update))
        return events

    async def on_learned(self, facts: list[dict]) -> None:
        """Keep the turn's "Learned" chip with the answer."""

        def _store_facts() -> None:
            with _get_session(self.cfg.db_dsn) as db:
                msg = db.get(PortalMessage, self.answer_id)
                if msg is not None:
                    msg.context = {**(msg.context or {}), "learned": facts}

        if self.answer_id:
            await asyncio.to_thread(_store_facts)


_AUTONAME_TIMEOUT = 20.0
_AUTONAME_CHARS = 6000
_AUTONAME_PROMPT = """You name and tag saved chats in a personal knowledge workspace.
Read the conversation and reply with ONLY a JSON object (no fences):
{{"title": "...", "tags": ["...", "..."]}}
- title: 3-8 words, specific to the topic, no quotes, no trailing period.
- tags: 1-4 lowercase tags; use "/" for hierarchy (e.g. "work/security").
  Prefer reusing these existing tags when they fit: {vocabulary}
Conversation:
{transcript}"""


def _autoname_due(chat: PortalChat, last_seq: int, every: int) -> bool:
    if not (chat.title_auto or chat.tags_auto):
        return False
    if chat.autoname_seq is None:
        return True
    return every > 0 and last_seq - chat.autoname_seq >= every


def _autoname_transcript(msgs: list[PortalMessage]) -> str:
    lines = [f"{'User' if m.role == 'user' else 'Assistant'}: {m.content.strip()}" for m in msgs]
    text = "\n\n".join(lines)
    if len(text) <= _AUTONAME_CHARS:
        return text
    head = text[: _AUTONAME_CHARS * 2 // 3]
    tail = text[-_AUTONAME_CHARS // 3 :]
    return f"{head}\n\n[…]\n\n{tail}"


async def auto_name_chat(cfg: Any, chat_id: str) -> Optional[dict[str, Any]]:
    """Let the side-task model (re)name and tag a chat; returns the change.

    Runs after the first answer and again every ``portal.auto_name_every``
    messages, only for fields the user has not edited (``title_auto`` /
    ``tags_auto``).
    """
    portal = getattr(cfg, "portal", None)
    if not getattr(portal, "auto_name", True):
        return None
    every = int(getattr(portal, "auto_name_every", 6) or 0)

    def _load() -> Optional[tuple[str, list[str]]]:
        with _get_session(cfg.db_dsn) as db:
            chat = db.get(PortalChat, chat_id)
            msgs = _messages(db, chat_id)
            if chat is None or not msgs or not any(m.role == "user" for m in msgs):
                return None
            if not _autoname_due(chat, msgs[-1].seq, every):
                return None
            counts: dict[str, int] = {}
            for tags in db.scalars(select(PortalChat.tags)):
                for t in tags or []:
                    counts[t] = counts.get(t, 0) + 1
            vocab = sorted(counts, key=lambda t: (-counts[t], t))[:50]
            return _autoname_transcript(msgs), vocab

    loaded = await asyncio.to_thread(_load)
    if loaded is None:
        return None
    transcript, vocab = loaded
    from pawn_server.core.background_llm import (  # noqa: PLC0415
        complete_text,
        parse_json_object,
    )

    prompt = _AUTONAME_PROMPT.format(
        vocabulary=", ".join(vocab) if vocab else "(none yet)", transcript=transcript
    )
    raw = await asyncio.to_thread(
        complete_text, cfg, [{"role": "user", "content": prompt}], session="pawn-portal-autoname"
    )
    data = parse_json_object(raw)
    title = " ".join(str(data.get("title") or "").split()).strip(" .\"'")[:_TITLE_LEN]
    raw_tags = data.get("tags")
    tags = clean_tags([str(t).lower() for t in raw_tags][:4]) if isinstance(raw_tags, list) else []
    if not title and not tags:
        return None

    def _apply() -> Optional[dict[str, Any]]:
        with _get_session(cfg.db_dsn) as db:
            chat = db.get(PortalChat, chat_id)
            if chat is None:
                return None
            last = db.scalar(
                select(func.max(PortalMessage.seq)).where(PortalMessage.chat_id == chat_id)
            )
            chat.autoname_seq = int(last or 0)
            changed = False
            if chat.title_auto and title and title != chat.title:
                chat.title = title
                changed = True
            if chat.tags_auto and tags and tags != list(chat.tags or []):
                chat.tags = tags
                changed = True
            if not changed:
                return None
            chat.updated_at = _now()
            return {"id": chat.id, "title": chat.title, "tags": list(chat.tags or [])}

    return await asyncio.to_thread(_apply)


def _clip_markdown(chat: Optional[PortalChat], msgs: list[PortalMessage]) -> str:
    lines: list[str] = []
    for msg in msgs:
        who = "You" if msg.role == "user" else "Pawn"
        lines.append(f"**{who}:**\n\n{msg.content.strip()}\n")
    if chat is not None:
        lines.append(f"_From chat: {chat.title or chat.id}_")
    return "\n".join(lines).strip() + "\n"


def _safe_filename(title: str) -> str:
    bad = '\\/:*?"<>|#^[]'
    name = "".join("-" if ch in bad else ch for ch in title).strip(" .-")
    return name[:80] or "clip"


# ── router ────────────────────────────────────────────────────────────────────


def build_router(get_cfg: Callable[[], Any], require_token: Callable[..., None]) -> APIRouter:
    """Build the router; dependencies come from api_server to avoid a cycle."""
    router = APIRouter(prefix="/v1/portal", tags=["portal"], dependencies=[Depends(require_token)])
    portal_styles.register_routes(router, get_cfg)

    # ── chats ────────────────────────────────────────────────────────────────

    @router.get("/chats")
    def chats_list(
        q: Optional[str] = None,
        tag: Optional[str] = None,
        folder_id: Optional[str] = None,
        unfiled: bool = False,
        pinned: Optional[bool] = None,
        archived: bool = False,
        origin_ref: Optional[str] = None,
        sort: str = Query(default="updated"),
        order: str = Query(default="desc", pattern="^(asc|desc)$"),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        if sort not in CHAT_SORTS:
            raise HTTPException(status_code=422, detail=f"sort must be one of {CHAT_SORTS}")
        with _get_session(cfg.db_dsn) as db:
            stmt = select(PortalChat).where(PortalChat.archived == archived, _NOT_SYSTEM)
            if folder_id:
                stmt = stmt.where(PortalChat.folder_id == folder_id)
            elif unfiled:
                stmt = stmt.where(PortalChat.folder_id.is_(None))
            if pinned is not None:
                stmt = stmt.where(PortalChat.pinned == pinned)
            if q:
                like = f"%{q.strip()}%"
                hits = select(PortalMessage.chat_id).where(PortalMessage.content.ilike(like))
                stmt = stmt.where(or_(PortalChat.title.ilike(like), PortalChat.id.in_(hits)))
            chats = list(db.scalars(stmt))
            if tag:
                chats = [c for c in chats if tag_matches(c.tags, tag)]
            if origin_ref:
                chats = [c for c in chats if (c.origin or {}).get("ref") == origin_ref]
            counts = dict(
                db.execute(
                    select(PortalMessage.chat_id, func.count())
                    .where(PortalMessage.chat_id.in_([c.id for c in chats]))
                    .group_by(PortalMessage.chat_id)
                ).all()
            )
            ordered = sort_chats(chats, sort, order)
            return {"chats": [_chat_out(c, message_count=counts.get(c.id, 0)) for c in ordered]}

    @router.post("/chats", status_code=201)
    def chats_create(body: ChatCreate, cfg: Any = Depends(get_cfg)) -> dict:
        if body.origin and body.origin.get("kind") == "web":
            body.origin = _web_origin_stored(body.origin)
        with _get_session(cfg.db_dsn) as db:
            if body.folder_id and db.get(PortalChatFolder, body.folder_id) is None:
                raise HTTPException(status_code=404, detail="Folder not found")
            if body.parent_chat_id:
                _get_chat(db, body.parent_chat_id)
            chat = new_chat(
                db,
                title=body.title,
                folder_id=body.folder_id,
                tags=body.tags,
                parent_chat_id=body.parent_chat_id,
                origin=body.origin,
            )
            return _chat_out(chat, message_count=0)

    @router.get("/chats/{chat_id}")
    def chats_get(
        chat_id: str, include_archived: bool = False, cfg: Any = Depends(get_cfg)
    ) -> dict:
        from pawn_server.core.api_server import chat_turn_running  # noqa: PLC0415

        with _get_session(cfg.db_dsn) as db:
            chat = _get_chat(db, chat_id)
            # Asked before reading the messages: an answer stored in between is
            # then shown, never missed.
            running = chat_turn_running(chat.conversation_key)
            msgs = _messages(db, chat_id, archived=include_archived)
            side = list(db.scalars(select(PortalChat).where(PortalChat.parent_chat_id == chat_id)))
            out = _chat_out(chat, message_count=len(msgs))
            out["messages"] = _with_marks(cfg, _messages_out(db, msgs))
            out.update(_archive_state(db, chat_id))
            out["side_chats"] = [_chat_out(c) for c in side]
            out["pulse_count"] = _pulse_count(db, chat)
            # The answer is stored before the turn's last steps (title, learning).
            out["answering"] = running and bool(msgs) and msgs[-1].role == "user"
            out["resource_count"] = resource_count(db, cfg.db_dsn, chat)
            return out

    @router.post("/chats/{chat_id}/archive")
    def chats_archive(chat_id: str, body: ChatArchive, cfg: Any = Depends(get_cfg)) -> dict:
        """Hide this chat's messages older than ``before`` (still searchable)."""
        try:
            before = parse_archive_before(body.before)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with _get_session(cfg.db_dsn) as db:
            _get_chat(db, chat_id)
            n = archive_messages(db, chat_id, before)
            db.flush()
            return {"archived": n, "before": _iso(before), **_archive_state(db, chat_id)}

    @router.post("/chats/{chat_id}/unarchive")
    def chats_unarchive(chat_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            _get_chat(db, chat_id)
            n = unarchive_messages(db, chat_id)
            db.flush()
            return {"restored": n, **_archive_state(db, chat_id)}

    @router.get("/chats/{chat_id}/resources")
    def chats_resources(chat_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        """Vault files this chat's turns wrote (docs/PORTAL.md#chat-resources)."""
        with _get_session(cfg.db_dsn) as db:
            chat = _get_chat(db, chat_id)
            return {"data": chat_resources(db, cfg.db_dsn, chat)}

    @router.get("/chats/{chat_id}/messages")
    def chats_messages(chat_id: str, after_seq: int = -1, cfg: Any = Depends(get_cfg)) -> dict:
        """Messages after *after_seq* (cards that pulses posted since the last look)."""
        with _get_session(cfg.db_dsn) as db:
            chat = _get_chat(db, chat_id)
            msgs = [m for m in _messages(db, chat_id) if m.seq > after_seq]
            return {
                "data": _with_marks(cfg, _messages_out(db, msgs)),
                "last_message_at": _iso(chat.last_message_at),
            }

    @router.patch("/chats/{chat_id}")
    def chats_patch(chat_id: str, body: ChatPatch, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            chat = _get_chat(db, chat_id)
            if body.title is not None:
                chat.title = body.title.strip()
                chat.title_auto = False
            if body.unfile:
                chat.folder_id = None
            elif body.folder_id is not None:
                if db.get(PortalChatFolder, body.folder_id) is None:
                    raise HTTPException(status_code=404, detail="Folder not found")
                chat.folder_id = body.folder_id
            if body.position is not None:
                chat.position = body.position
            if body.tags is not None:
                chat.tags = clean_tags(body.tags)
                chat.tags_auto = False
            if body.pinned is not None:
                chat.pinned = body.pinned
            if body.archived is not None:
                chat.archived = body.archived
            if body.promoted is not None:
                if not chat.origin:
                    raise HTTPException(status_code=422, detail="Not a side chat")
                chat.origin = {**chat.origin, "promoted": body.promoted}
            chat.updated_at = _now()
            db.flush()
            return _chat_out(chat)

    @router.delete("/chats/{chat_id}")
    async def chats_delete(chat_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        from pawn_server.core.api_server import get_sallm_registry  # noqa: PLC0415

        def _drop() -> str:
            with _get_session(cfg.db_dsn) as db:
                chat = _get_chat(db, chat_id)
                key = chat.conversation_key
                message_ids.extend(
                    db.scalars(select(PortalMessage.id).where(PortalMessage.chat_id == chat_id))
                )
                db.execute(delete(PortalMessage).where(PortalMessage.chat_id == chat_id))
                db.execute(
                    update(PortalChat)
                    .where(PortalChat.parent_chat_id == chat_id)
                    .values(parent_chat_id=None)
                )
                # Annotations keep their note; only the side-chat link goes.
                db.execute(
                    update(PortalAnnotation)
                    .where(PortalAnnotation.side_chat_id == chat_id)
                    .values(side_chat_id=None)
                )
                db.delete(chat)
                portal_styles.drop_entry_style(db, "chat", chat_id)
                return key

        message_ids: list[str] = []
        key = await asyncio.to_thread(_drop)
        await asyncio.to_thread(shares.revoke_source, cfg, "chat", chat_id)
        try:
            await asyncio.to_thread(quality_api.forget_chat, cfg, key, message_ids)
        except Exception as exc:  # noqa: BLE001 - the chat itself is gone
            logger.warning("quality evidence of %s not deleted: %s", chat_id, exc)
        try:
            await get_sallm_registry().reset(key, cfg.db_dsn)
        except Exception:  # noqa: BLE001 - mirror is gone; sallm cleanup is best effort
            pass
        return {"deleted": chat_id}

    @router.post("/chats/move")
    def chats_move(body: ChatsMove, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            if body.folder_id and db.get(PortalChatFolder, body.folder_id) is None:
                raise HTTPException(status_code=404, detail="Folder not found")
            result = db.execute(
                update(PortalChat)
                .where(PortalChat.id.in_(body.ids))
                .values(folder_id=body.folder_id, updated_at=_now())
            )
            return {"moved": result.rowcount, "folder_id": body.folder_id}

    @router.post("/chats/{chat_id}/messages")
    async def chats_message(
        chat_id: str, body: MessageCreate, cfg: Any = Depends(get_cfg)
    ) -> StreamingResponse:
        from pawn_server.core.api_server import (  # noqa: PLC0415
            ChatImage,
            ContextNote,
            PawnChatRequest,
            pawn_chat_stream,
        )

        def _load() -> tuple[str, Optional[dict], int]:
            with _get_session(cfg.db_dsn) as db:
                chat = _get_chat(db, chat_id)
                count = db.scalar(select(func.count()).where(PortalMessage.chat_id == chat_id))
                return chat.conversation_key, chat.origin, int(count or 0)

        from pawn_server.core.boards import board_for_origin  # noqa: PLC0415

        if len(body.images) > MAX_MESSAGE_IMAGES:
            raise HTTPException(
                status_code=422, detail=f"At most {MAX_MESSAGE_IMAGES} images per message"
            )
        conversation, origin, count = await asyncio.to_thread(_load)
        selection = body.selection
        notes = [n.model_dump() for n in body.context]
        board = board_for_origin(origin)
        item_task = (
            str(origin.get("ref") or "") or None
            if origin and origin.get("kind") == "item_task"
            else None
        )
        if is_system_chat(chat_id):
            await asyncio.to_thread(quality_api.refuse_remote_model, cfg, body.model)
            if count == 0:
                evidence = await asyncio.to_thread(quality_api.context_text, cfg, chat_id)
                selection = selection or evidence
        elif count == 0 and origin and not board and not item_task:
            # First turn of a side chat: ground it in what it was spawned from.
            quote, origin_notes = await asyncio.to_thread(
                _origin_context, _quote_unless_in(origin, body.message), cfg
            )
            selection = selection or quote
            notes = origin_notes + [
                n for n in notes if n["path"] not in {o["path"] for o in origin_notes}
            ]
        request = PawnChatRequest(
            conversation=conversation,
            message=body.message,
            active_note=ContextNote(**body.active_note.model_dump()) if body.active_note else None,
            selection=selection,
            context=[ContextNote(**n) for n in notes],
            images=[ChatImage(**i.model_dump()) for i in body.images],
            model=body.model,
            reasoning=body.reasoning,
            route=body.route,
            force_caption=body.force_caption,
            include_note_images=body.include_note_images,
        )
        context: dict[str, Any] = {}
        if selection:
            context["selection"] = selection
        if notes:
            context["notes"] = [n["path"] for n in notes]
        if body.active_note:
            context["active_note"] = body.active_note.path
        if body.images:
            context["images"] = await asyncio.to_thread(_persist_images, cfg, body.images)
        if body.reasoning:
            context["reasoning"] = body.reasoning
        if body.route:
            context["route"] = body.route
        if count == 0 and origin:
            context["origin"] = origin
        if board and body.board_selection:
            context["board_selection"] = list(body.board_selection)
        hooks = PortalMirrorHooks(cfg, chat_id, body, context)
        stream: AsyncIterator[str] = pawn_chat_stream(
            request,
            cfg,
            hooks,
            source="portal",
            board=board,
            board_selection=list(body.board_selection),
            item_task=item_task,
        )
        return StreamingResponse(stream, media_type="text/event-stream", headers=SSE_HEADERS)

    @router.post("/chats/{chat_id}/fork", status_code=201)
    async def chats_fork(chat_id: str, body: ForkRequest, cfg: Any = Depends(get_cfg)) -> dict:
        def _copy() -> tuple[dict, str, str, int, list[tuple[str, str]]]:
            with _get_session(cfg.db_dsn) as db:
                src = _get_chat(db, chat_id)
                msgs = _messages(db, chat_id)
                cut = next((m for m in msgs if m.id == body.message_id), None)
                if cut is None:
                    raise HTTPException(status_code=404, detail="Message not in this chat")
                kept = [m for m in msgs if m.seq <= cut.seq]
                now = _now()
                new_id = _new_id()
                chat = PortalChat(
                    id=new_id,
                    conversation_key=f"chat:{new_id}",
                    title=(body.title or "").strip() or f"{src.title or 'Chat'} (fork)",
                    folder_id=src.folder_id,
                    tags=list(src.tags or []),
                    parent_chat_id=src.id,
                    fork_from_message_id=cut.id,
                    last_message_at=kept[-1].created_at if kept else now,
                    created_at=now,
                    updated_at=now,
                )
                db.add(chat)
                db.flush()
                for i, m in enumerate(kept):
                    db.add(
                        PortalMessage(
                            id=_new_id(),
                            chat_id=new_id,
                            seq=i,
                            role=m.role,
                            content=m.content,
                            context=m.context,
                            run_id=m.run_id,
                            model=m.model,
                            created_at=m.created_at,
                        )
                    )
                db.flush()
                pairs = [(m.role, m.content) for m in kept if m.role in ("user", "assistant")]
                return (
                    _chat_out(chat, message_count=len(kept)),
                    src.conversation_key,
                    chat.conversation_key,
                    len(pairs),
                    pairs,
                )

        out, src_key, dst_key, turns, pairs = await asyncio.to_thread(_copy)
        try:
            from pawn_agent.core.sallm_fork import fork_session  # noqa: PLC0415

            seeded = await asyncio.to_thread(
                fork_session, cfg, src_key, dst_key, turns=turns, fallback=pairs
            )
        except Exception as exc:  # noqa: BLE001 - the mirror fork still works
            out["sallm_seeded"] = 0
            out["sallm_error"] = str(exc)
        else:
            out["sallm_seeded"] = seeded
        return out

    # ── folders ──────────────────────────────────────────────────────────────

    @router.get("/folders")
    def folders_list(cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            folders = list(db.scalars(select(PortalChatFolder)))
            counts = dict(
                db.execute(
                    select(PortalChat.folder_id, func.count())
                    .where(PortalChat.archived.is_(False), _NOT_SYSTEM)
                    .group_by(PortalChat.folder_id)
                ).all()
            )
            by_parent: dict[Optional[str], list[PortalChatFolder]] = {}
            for f in folders:
                by_parent.setdefault(f.parent_id, []).append(f)

            def _tree(parent: Optional[str]) -> list[dict]:
                nodes = sorted(
                    by_parent.get(parent, []), key=lambda f: (f.position, f.name.lower())
                )
                return [
                    {**_folder_out(f), "chat_count": counts.get(f.id, 0), "children": _tree(f.id)}
                    for f in nodes
                ]

            return {"folders": _tree(None), "unfiled_count": counts.get(None, 0)}

    @router.post("/folders", status_code=201)
    def folders_create(body: FolderCreate, cfg: Any = Depends(get_cfg)) -> dict:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="name is required")
        with _get_session(cfg.db_dsn) as db:
            if body.parent_id and db.get(PortalChatFolder, body.parent_id) is None:
                raise HTTPException(status_code=404, detail="Parent folder not found")
            now = _now()
            folder = PortalChatFolder(
                id=_new_id(),
                parent_id=body.parent_id,
                name=name,
                position=body.position,
                created_at=now,
                updated_at=now,
            )
            db.add(folder)
            db.flush()
            return _folder_out(folder)

    @router.patch("/folders/{folder_id}")
    def folders_patch(folder_id: str, body: FolderPatch, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            folder = db.get(PortalChatFolder, folder_id)
            if folder is None:
                raise HTTPException(status_code=404, detail="Folder not found")
            if body.name is not None:
                if not body.name.strip():
                    raise HTTPException(status_code=422, detail="name is required")
                folder.name = body.name.strip()
            if body.to_root:
                folder.parent_id = None
            elif body.parent_id is not None:
                if body.parent_id == folder_id or body.parent_id in _folder_descendants(
                    db, folder_id
                ):
                    raise HTTPException(
                        status_code=422, detail="A folder cannot move inside itself"
                    )
                if db.get(PortalChatFolder, body.parent_id) is None:
                    raise HTTPException(status_code=404, detail="Parent folder not found")
                folder.parent_id = body.parent_id
            if body.position is not None:
                folder.position = body.position
            folder.updated_at = _now()
            db.flush()
            return _folder_out(folder)

    @router.delete("/folders/{folder_id}")
    def folders_delete(folder_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        """Delete a folder; its chats and subfolders move up to its parent."""
        with _get_session(cfg.db_dsn) as db:
            folder = db.get(PortalChatFolder, folder_id)
            if folder is None:
                raise HTTPException(status_code=404, detail="Folder not found")
            parent = folder.parent_id
            db.execute(
                update(PortalChat).where(PortalChat.folder_id == folder_id).values(folder_id=parent)
            )
            db.execute(
                update(PortalChatFolder)
                .where(PortalChatFolder.parent_id == folder_id)
                .values(parent_id=parent)
            )
            db.delete(folder)
            portal_styles.drop_entry_style(db, "folder", folder_id)
            return {"deleted": folder_id, "moved_to": parent}

    # ── tags & search ────────────────────────────────────────────────────────

    @router.get("/tags")
    def tags_tree(cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            chat_tags = list(
                db.scalars(select(PortalChat.tags).where(PortalChat.archived.is_(False)))
            )
            clip_tags = list(db.scalars(select(PortalClip.tags)))
            ann_tags = list(db.scalars(select(PortalAnnotation.tags)))
            file_tags = list(file_tags_map(db, _tagged_file_keys(db)).values())
        return {
            "tree": build_tag_tree(chat_tags + clip_tags + ann_tags + file_tags),
            "chats": build_tag_tree(chat_tags),
            "files": build_tag_tree(file_tags),
        }

    @router.post("/tags/rename")
    async def tags_rename(body: TagRename, cfg: Any = Depends(get_cfg)) -> dict:
        src = "/".join(clean_tags([body.src]))
        dst = "/".join(clean_tags([body.dst]))
        if not src or not dst:
            raise HTTPException(status_code=422, detail="from and to are required")

        def _rename_rows() -> tuple[int, list[str]]:
            changed = 0
            with _get_session(cfg.db_dsn) as db:
                for model in (PortalChat, PortalClip, PortalAnnotation, PortalFileTags):
                    for row in db.scalars(select(model)):
                        new = rename_tag(row.tags, src, dst)
                        if new is not None:
                            row.tags = new
                            changed += 1
                portal_styles.rename_tag_styles(db, src, dst)
                notes = [
                    row.key
                    for row in db.scalars(select(PortalFileIndex))
                    if row.kind == "markdown" and tag_matches(row.tags, src)
                ]
            return changed, notes

        changed, notes = await asyncio.to_thread(_rename_rows)
        store = _store(cfg)
        touched: list[str] = []
        for key in notes:
            try:
                if await asyncio.to_thread(_rewrite_note_tags, store, key, src, dst):
                    touched.append(key)
            except VaultError:
                continue  # read-only note: its frontmatter stays as is
        await asyncio.to_thread(file_index.index_keys, cfg, notes, store)
        if touched:
            _publish(touched)
        return {"from": src, "to": dst, "changed": changed + len(touched)}

    @router.get("/link-preview")
    def link_preview(
        url: str = Query(min_length=1, max_length=4000),
        origin: Optional[str] = Query(default=None, max_length=300),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """Can the portal frame this page, and what is it (docs/PORTAL.md#link-preview)."""
        from pawn_server.core import link_preview as lp  # noqa: PLC0415

        if not cfg.portal.link_preview.enabled:
            raise HTTPException(404, "link preview is off (portal.link_preview.enabled)")
        portal_origin = (origin or "").strip()
        if not re.match(r"^https?://[^/\s]+$", portal_origin):
            raise HTTPException(422, "origin must be the portal's origin, like https://host:4000")
        try:
            return lp.preview(url, portal_origin=portal_origin, cfg=cfg)
        except lp.PreviewError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/link-preview/read")
    def link_preview_read(body: LinkReadRequest, cfg: Any = Depends(get_cfg)) -> dict:
        """The page as a clean article for the reader (docs/LIBRARY.md#reader):
        rendered by Pawn's server browser, or fetched plainly when it is off."""
        from pawn_server.core import link_preview as lp  # noqa: PLC0415

        if not cfg.portal.link_preview.enabled:
            raise HTTPException(404, "link preview is off (portal.link_preview.enabled)")
        try:
            return lp.read_page(body.url, cfg=cfg)
        except lp.PreviewError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.get("/search")
    def search(
        q: str = Query(min_length=1),
        limit: int = Query(default=30, ge=1, le=200),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        text, want_tags = split_query(q)
        like = f"%{text}%"
        needle = text.lower()

        def _snippet(body: str) -> str:
            if not needle:
                return body[:180].replace("\n", " ")
            idx = body.lower().find(needle)
            start = max(0, idx - 60) if idx >= 0 else 0
            return ("…" if start else "") + body[start : start + 180].replace("\n", " ")

        def _tagged(tags: Optional[list[str]]) -> bool:
            return all(tag_matches(tags, t) for t in want_tags)

        # With tag filters, fetch wider and filter in Python (tags are JSON).
        fetch = limit if not want_tags else max(limit * 10, 500)
        with _get_session(cfg.db_dsn) as db:
            chat_stmt = select(PortalChat)
            if text:
                chat_stmt = chat_stmt.where(PortalChat.title.ilike(like))
            chats = [c for c in db.scalars(chat_stmt.limit(fetch)) if _tagged(c.tags)][:limit]

            msgs: list[PortalMessage] = []
            if text:
                msg_stmt = (
                    select(PortalMessage)
                    .where(PortalMessage.content.ilike(like))
                    .order_by(PortalMessage.created_at.desc())
                    .limit(fetch)
                )
                msgs = list(db.scalars(msg_stmt))
            chat_rows = {
                c.id: c
                for c in db.scalars(
                    select(PortalChat).where(PortalChat.id.in_({m.chat_id for m in msgs}))
                )
            }
            msgs = [
                m for m in msgs if m.chat_id in chat_rows and _tagged(chat_rows[m.chat_id].tags)
            ][:limit]

            clip_stmt = select(PortalClip)
            if text:
                clip_stmt = clip_stmt.where(
                    or_(PortalClip.title.ilike(like), PortalClip.content_md.ilike(like))
                )
            clips = [c for c in db.scalars(clip_stmt.limit(fetch)) if _tagged(c.tags)][:limit]

            ann_stmt = select(PortalAnnotation)
            if text:
                # The note and the highlighted quote (anchor.exact) both match.
                ann_stmt = ann_stmt.where(
                    or_(
                        PortalAnnotation.body_md.ilike(like),
                        cast(PortalAnnotation.anchor, Text).ilike(like),
                    )
                )
            anns = [a for a in db.scalars(ann_stmt.limit(fetch)) if _tagged(a.tags)][:limit]
            ann_context = _annotation_context(db, anns)

            file_stmt = select(PortalFileIndex)
            if text:
                file_stmt = file_stmt.where(file_index.match_clause(db, text))
            file_stmt = file_stmt.order_by(PortalFileIndex.modified.desc()).limit(fetch)
            file_rows = [f for f in db.scalars(file_stmt) if _tagged(f.tags)][:limit]
            if want_tags and len(file_rows) < limit:
                # Files tagged only in the DB but not (yet) indexed.
                seen = {f.key for f in file_rows}
                for row in db.scalars(select(PortalFileTags)):
                    if row.key not in seen and _tagged(row.tags):
                        if not text or needle in row.key.lower():
                            file_rows.append(
                                PortalFileIndex(key=row.key, title="", kind="", tags=row.tags)
                            )

            sessions: list[dict[str, Any]] = []
            if text:
                try:
                    from pawn_server.core.sessions_api import list_sessions_page  # noqa: PLC0415

                    page = list_sessions_page(cfg, q=text, limit=limit)
                    sessions = [
                        {
                            "session_id": row["session_id"],
                            "title": row.get("title") or row["session_id"],
                            "snippet": _snippet(str(row.get("summary") or row.get("title") or "")),
                            "created_at": row.get("created_at"),
                        }
                        for row in page.get("data") or []
                    ][:limit]
                except Exception as exc:  # noqa: BLE001
                    logger.debug("session search: %s", exc)

            return {
                "query": text,
                "tags": want_tags,
                "chats": [_chat_out(c) for c in chats],
                "sessions": sessions,
                "messages": [
                    {
                        "id": m.id,
                        "chat_id": m.chat_id,
                        "chat_title": chat_rows[m.chat_id].title,
                        "role": m.role,
                        "seq": m.seq,
                        "snippet": _snippet(m.content),
                        "created_at": _iso(m.created_at),
                        "archived": m.archived_at is not None,
                    }
                    for m in msgs
                ],
                "files": [
                    {
                        "key": f.key,
                        "title": f.title or f.key.rsplit("/", 1)[-1],
                        "kind": f.kind or file_index.file_kind(f.key),
                        "snippet": _snippet(f.content or "") if f.content else "",
                        "tags": list(f.tags or []),
                        "modified": _iso(f.modified),
                    }
                    for f in file_rows[:limit]
                ],
                "clips": [_clip_out(c) for c in clips],
                "annotations": [
                    {**_annotation_out(a), "context": ann_context.get(a.id, {})} for a in anns
                ],
            }

    # ── clips ────────────────────────────────────────────────────────────────

    @router.get("/clips")
    def clips_list(
        tag: Optional[str] = None, chat_id: Optional[str] = None, cfg: Any = Depends(get_cfg)
    ) -> dict:
        with _get_session(cfg.db_dsn) as db:
            stmt = select(PortalClip).order_by(PortalClip.created_at.desc())
            if chat_id:
                stmt = stmt.where(PortalClip.chat_id == chat_id)
            clips = list(db.scalars(stmt))
            if tag:
                clips = [c for c in clips if tag_matches(c.tags, tag)]
            return {"clips": [_clip_out(c) for c in clips]}

    @router.post("/clips", status_code=201)
    def clips_create(body: ClipCreate, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            chat = _get_chat(db, body.chat_id) if body.chat_id else None
            msgs: list[PortalMessage] = []
            if body.message_ids:
                found = {
                    m.id: m
                    for m in db.scalars(
                        select(PortalMessage).where(PortalMessage.id.in_(body.message_ids))
                    )
                }
                missing = [i for i in body.message_ids if i not in found]
                if missing:
                    raise HTTPException(status_code=404, detail=f"Unknown messages: {missing}")
                msgs = sorted(found.values(), key=lambda m: (m.chat_id, m.seq))
            if body.content_md is None and not msgs:
                raise HTTPException(status_code=422, detail="message_ids or content_md required")
            content = body.content_md if body.content_md is not None else _clip_markdown(chat, msgs)
            now = _now()
            clip = PortalClip(
                id=_new_id(),
                chat_id=body.chat_id or (msgs[0].chat_id if msgs else None),
                message_ids=[m.id for m in msgs] or list(body.message_ids),
                title=body.title.strip() or _title_from(content) or "Clip",
                tags=clean_tags(body.tags),
                content_md=content,
                created_at=now,
                updated_at=now,
            )
            db.add(clip)
            db.flush()
            return _clip_out(clip)

    @router.get("/clips/{clip_id}")
    def clips_get(clip_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            clip = db.get(PortalClip, clip_id)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            return _clip_out(clip)

    @router.patch("/clips/{clip_id}")
    def clips_patch(clip_id: str, body: ClipPatch, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            clip = db.get(PortalClip, clip_id)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            if body.title is not None:
                clip.title = body.title.strip()
            if body.tags is not None:
                clip.tags = clean_tags(body.tags)
            if body.content_md is not None:
                clip.content_md = body.content_md
            clip.updated_at = _now()
            db.flush()
            return _clip_out(clip)

    @router.delete("/clips/{clip_id}")
    def clips_delete(clip_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            clip = db.get(PortalClip, clip_id)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            db.delete(clip)
        return {"deleted": clip_id}

    @router.post("/clips/{clip_id}/save")
    async def clips_save(clip_id: str, body: ClipSave, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            clip = db.get(PortalClip, clip_id)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            title, content, tags = clip.title, clip.content_md, list(clip.tags or [])
        key = normalize_vault_key(
            body.path or f"{scratch_dir(cfg)}/Clips/{_safe_filename(title)}.md"
        )
        from pawn_core.vault import dump_frontmatter  # noqa: PLC0415

        meta: dict[str, Any] = {"pawn": "editable", "source": "portal-clip", "clip_id": clip_id}
        if tags:
            meta["tags"] = tags
        store = _store(cfg)
        try:
            stat = await asyncio.to_thread(
                store.write, key, dump_frontmatter(meta, f"# {title}\n\n{content}")
            )
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        with _get_session(cfg.db_dsn) as db:
            clip = db.get(PortalClip, clip_id)
            if clip is not None:
                clip.vault_key = stat.key
                clip.updated_at = _now()
        _publish([stat.key])
        return {"key": stat.key, "etag": stat.etag}

    # ── annotations ──────────────────────────────────────────────────────────

    @router.get("/annotations")
    def annotations_list(
        target_kind: Optional[str] = None,
        target_ref: Optional[list[str]] = Query(default=None),
        tag: Optional[str] = None,
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        with _get_session(cfg.db_dsn) as db:
            stmt = select(PortalAnnotation).order_by(PortalAnnotation.created_at)
            if target_kind:
                stmt = stmt.where(PortalAnnotation.target_kind == target_kind)
            if target_ref:
                stmt = stmt.where(PortalAnnotation.target_ref.in_(target_ref))
            anns = list(db.scalars(stmt))
            if tag:
                anns = [a for a in anns if tag_matches(a.tags, tag)]
            return {"annotations": [_annotation_out(a) for a in anns]}

    @router.post("/annotations", status_code=201)
    def annotations_create(body: AnnotationCreate, cfg: Any = Depends(get_cfg)) -> dict:
        if body.target_kind not in TARGET_KINDS:
            raise HTTPException(
                status_code=422, detail=f"target_kind must be one of {TARGET_KINDS}"
            )
        if not body.target_ref.strip():
            raise HTTPException(status_code=422, detail="target_ref is required")
        if body.target_kind == "file" and is_encrypted_key(body.target_ref):
            raise HTTPException(status_code=422, detail="Encrypted notes cannot be annotated")
        with _get_session(cfg.db_dsn) as db:
            now = _now()
            ann = PortalAnnotation(
                id=_new_id(),
                target_kind=body.target_kind,
                target_ref=body.target_ref.strip(),
                anchor=body.anchor,
                body_md=body.body_md,
                tags=clean_tags(body.tags),
                color=body.color,
                side_chat_id=body.side_chat_id,
                created_at=now,
                updated_at=now,
            )
            db.add(ann)
            db.flush()
            return _annotation_out(ann)

    @router.patch("/annotations/{ann_id}")
    def annotations_patch(ann_id: str, body: AnnotationPatch, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            ann = db.get(PortalAnnotation, ann_id)
            if ann is None:
                raise HTTPException(status_code=404, detail="Annotation not found")
            for field in ("anchor", "body_md"):
                value = getattr(body, field)
                if value is not None:
                    setattr(ann, field, value)
            # An explicit null clears the colour or unlinks the side chat.
            for field in ("color", "side_chat_id"):
                if field in body.model_fields_set:
                    setattr(ann, field, getattr(body, field))
            if body.tags is not None:
                ann.tags = clean_tags(body.tags)
            ann.updated_at = _now()
            db.flush()
            return _annotation_out(ann)

    @router.delete("/annotations/{ann_id}")
    def annotations_delete(ann_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            ann = db.get(PortalAnnotation, ann_id)
            if ann is None:
                raise HTTPException(status_code=404, detail="Annotation not found")
            reader_sync.drop_ink(db, ann_id)
            db.delete(ann)
        return {"deleted": ann_id}

    # ── files (S3 vault) ─────────────────────────────────────────────────────

    @router.get("/files")
    async def files_list(
        prefix: str = "", recursive: bool = False, cfg: Any = Depends(get_cfg)
    ) -> dict:
        store = _store(cfg)
        try:
            stats, markers = await asyncio.to_thread(store.list_tree, prefix)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        if recursive:
            return {
                "prefix": normalize_vault_key(prefix),
                "files": [s.key for s in stats if _visible_key(s.key)],
            }
        base = normalize_vault_key(prefix)
        direct = [s.key for s in stats if "/" not in s.key[len(base) + 1 if base else 0 :]]

        def _tags() -> dict[str, list[str]]:
            with _get_session(cfg.db_dsn) as db:
                return file_tags_map(db, direct)

        out = list_folder(stats, prefix, await asyncio.to_thread(_tags), markers)
        out["scratch_dir"] = scratch_dir(cfg)
        out["agent_root"] = store.agent_root
        return out

    @router.get("/files/content")
    async def files_read(key: str, raw: bool = False, cfg: Any = Depends(get_cfg)) -> Any:
        k = normalize_vault_key(key)
        if not k or not _visible_key(k):
            raise HTTPException(status_code=404, detail="Not found")
        store = _store(cfg)
        try:
            stat = await asyncio.to_thread(store.stat, k)
            if stat is None:
                raise VaultNotFound(k)
            data = await asyncio.to_thread(store.read_bytes, k)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        media = mimetypes.guess_type(k)[0] or "application/octet-stream"
        encrypted = is_encrypted_key(k)
        is_text = encrypted or k.endswith(_TEXT_SUFFIXES) or media.startswith("text/")
        if raw or not is_text:
            return Response(content=data, media_type=media, headers={"ETag": f'"{stat.etag}"'})
        writable = True
        text = data.decode("utf-8", errors="replace")
        try:
            with user_writes():
                store.assert_writable(k, existing_body=text)
        except VaultWriteDenied:
            writable = False

        def _tags() -> list[str]:
            with _get_session(cfg.db_dsn) as db:
                return file_tags_map(db, [k]).get(k, [])

        tags = await asyncio.to_thread(_tags)
        if k.endswith(".md"):
            for t in file_index.frontmatter_tags(parse_frontmatter(text)[0]):
                if t not in tags:
                    tags.append(t)
        return {
            "key": k,
            "content": text,
            "etag": stat.etag,
            "size": stat.size,
            "last_modified": (
                _iso(stat.last_modified.replace(tzinfo=None)) if stat.last_modified else None
            ),
            "writable": writable,
            "tags": tags,
            "encrypted": encrypted,
        }

    @router.put("/files/content")
    async def files_write(body: FileWrite, cfg: Any = Depends(get_cfg)) -> dict:
        k = normalize_vault_key(body.key)
        store = _store(cfg)
        try:
            async with _save_lock(k):
                with user_writes():
                    out = await asyncio.to_thread(
                        _save_file, cfg, store, k, body.content, body.etag
                    )
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        _publish([k], etag=out["etag"])
        if not is_encrypted_key(k):
            file_index.schedule_index(cfg, [k], delay=_INDEX_DELAY)
        return out

    @router.get("/files/recent-edits")
    async def files_recent_edits(
        limit: int = Query(default=8, ge=1, le=50), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return {"files": await asyncio.to_thread(note_store.recent_edits, cfg, limit)}

    @router.get("/files/crypto")
    async def files_crypto_get(cfg: Any = Depends(get_cfg)) -> dict:
        params = await asyncio.to_thread(note_store.get_crypto, cfg)
        return {"configured": params is not None, **(params or {})}

    @router.put("/files/crypto", status_code=201)
    async def files_crypto_put(body: NoteCryptoPut, cfg: Any = Depends(get_cfg)) -> dict:
        ok = await asyncio.to_thread(
            lambda: note_store.set_crypto(
                cfg, kdf=body.kdf, iterations=body.iter, salt=body.salt, check=body.check
            )
        )
        if not ok:
            raise HTTPException(status_code=409, detail="A passphrase is already set up")
        return {"configured": True}

    @router.post("/files/move")
    async def files_move(body: FileMove, cfg: Any = Depends(get_cfg)) -> dict:
        store = _store(cfg)
        try:
            with user_writes():
                stat = await asyncio.to_thread(
                    store.move, body.src, body.dst, overwrite=body.overwrite
                )
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        src = normalize_vault_key(body.src)
        await asyncio.to_thread(_move_file_rows, cfg, [(src, stat.key)])
        await asyncio.to_thread(shares.revoke_source, cfg, "file", src)
        _publish([src, stat.key])
        file_index.schedule_index(cfg, [src, stat.key])
        return {"key": stat.key, "etag": stat.etag}

    @router.delete("/files")
    async def files_delete(key: str, purge: bool = False, cfg: Any = Depends(get_cfg)) -> dict:
        """Delete a file; *purge* also forgets its indexed text and annotations."""
        k = normalize_vault_key(key)
        store = _store(cfg)
        try:
            with user_writes():
                await asyncio.to_thread(store.delete, k)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        await asyncio.to_thread(_drop_file_rows, cfg, [k])
        if purge:
            await asyncio.to_thread(note_store.purge_text, cfg, k)
        await asyncio.to_thread(shares.revoke_source, cfg, "file", k)
        _publish([k])
        return {"deleted": k}

    # ── folders ──────────────────────────────────────────────────────────────

    @router.get("/files/folders")
    async def vault_folders_list(cfg: Any = Depends(get_cfg)) -> dict:
        """Every folder of the vault, for the folder picker."""
        store = _store(cfg)
        try:
            stats, markers = await asyncio.to_thread(store.list_tree)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        found: set[str] = set()
        for path in [s.key.rpartition("/")[0] for s in stats] + markers:
            while path and path not in found:
                found.add(path)
                path = path.rpartition("/")[0]
        return {"folders": sorted((f for f in found if _visible_key(f)), key=str.lower)}

    @router.post("/files/folders", status_code=201)
    async def vault_folders_create(body: VaultFolderCreate, cfg: Any = Depends(get_cfg)) -> dict:
        path = normalize_vault_key(body.path).rstrip("/")
        if not _visible_key(path):
            raise HTTPException(status_code=422, detail="A folder name cannot start with a dot")
        store = _store(cfg)
        try:
            with user_writes():
                folder = await asyncio.to_thread(store.make_folder, path)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        return {"path": folder}

    @router.post("/files/folders/move")
    async def vault_folders_move(body: VaultFolderMove, cfg: Any = Depends(get_cfg)) -> dict:
        """Rename or move a folder and everything in it. Refused when *dst* exists."""
        if not _visible_key(normalize_vault_key(body.dst)):
            raise HTTPException(status_code=422, detail="A folder name cannot start with a dot")
        store = _store(cfg)
        try:
            with user_writes():
                moved = await asyncio.to_thread(store.move_folder, body.src, body.dst)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        pairs = [(old, new) for old, new, _ in moved]
        if pairs:
            old_keys = [old for old, _ in pairs]
            await asyncio.to_thread(_move_file_rows, cfg, pairs)
            await asyncio.to_thread(shares.revoke_sources, cfg, "file", old_keys)
            _publish([k for pair in pairs for k in pair])
            file_index.schedule_index(cfg, [k for pair in pairs for k in pair])
        return {
            "path": normalize_vault_key(body.dst).rstrip("/"),
            "files": [{"src": old, "key": new, "etag": etag} for old, new, etag in moved],
        }

    @router.delete("/files/folders")
    async def vault_folders_delete(
        path: str, recursive: bool = False, cfg: Any = Depends(get_cfg)
    ) -> dict:
        """Delete a folder; 409 with the file count unless empty or *recursive*."""
        store = _store(cfg)
        try:
            with user_writes():
                gone = await asyncio.to_thread(store.delete_folder, path, recursive=recursive)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        if gone:
            await asyncio.to_thread(_drop_file_rows, cfg, gone)
            await asyncio.to_thread(shares.revoke_sources, cfg, "file", gone)
            _publish(gone)
        return {"deleted": normalize_vault_key(path).rstrip("/"), "files": gone}

    async def _unzip(cfg: Any, store: VaultStore, source: Any, folder: str, **opts: Any) -> dict:
        try:
            with user_writes():
                out = await asyncio.to_thread(
                    vault_unzip.extract,
                    store,
                    source,
                    folder,
                    max_files=cfg.portal.unzip_max_files,
                    max_bytes=cfg.portal.unzip_max_mb * 1024 * 1024,
                    **opts,
                )
        except vault_unzip.UnzipError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        _publish(out["files"])
        file_index.schedule_index(cfg, out["files"])
        return out

    @router.post("/files/unzip", status_code=201)
    async def files_unzip(body: FileUnzip, cfg: Any = Depends(get_cfg)) -> dict:
        """Extract a zip that is already in the vault into a folder."""
        k = normalize_vault_key(body.key)
        if not k or not _visible_key(k):
            raise HTTPException(status_code=404, detail="Not found")
        store = _store(cfg)
        try:
            data = await asyncio.to_thread(store.read_bytes, k)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        folder = body.folder.strip() or k.rsplit(".", 1)[0]
        return await _unzip(cfg, store, io.BytesIO(data), folder, overwrite=body.overwrite)

    @router.post("/files/upload-unzip", status_code=201)
    async def files_upload_unzip(
        file: UploadFile = File(...),
        folder: str = Form(default=""),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """Extract an uploaded zip into a new folder under *folder*; the zip is not kept."""
        stem = (file.filename or "").rsplit(".", 1)[0]
        name = _safe_filename(stem or "archive").replace(" ", "_")
        target = _upload_base(cfg, folder) + name
        return await _unzip(cfg, _store(cfg), file.file, target, fresh=True)

    @router.post("/files/upload", status_code=201)
    async def files_upload(
        file: UploadFile = File(...),
        folder: str = Form(default=""),
        path: str = Form(default=""),
        overwrite: bool = Form(default=True),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        """Store one file. *path* (``sub/dir/Name.pdf``) keeps the names of an
        uploaded folder; without it the file name is simplified."""
        if path:
            clean, reason = vault_unzip.safe_path(path)
            if not clean:
                raise HTTPException(status_code=422, detail=f"skipped: {reason or 'system file'}")
            name = clean
        else:
            name = _safe_filename(file.filename or "upload").replace(" ", "_") or "upload"
            if "." not in name and file.filename and "." in file.filename:
                name += "." + file.filename.rsplit(".", 1)[1]
        key = _upload_base(cfg, folder) + name
        data = await file.read()
        store = _store(cfg)
        try:
            with user_writes():
                if not overwrite and await asyncio.to_thread(store.exists, key):
                    raise VaultConflict(f"{key!r} already exists")
                if key.endswith(".md"):
                    stat = await asyncio.to_thread(store.write, key, data.decode("utf-8"))
                else:
                    stat = await asyncio.to_thread(
                        store.write_bytes,
                        key,
                        data,
                        content_type=file.content_type or "application/octet-stream",
                    )
        except (VaultError, UnicodeDecodeError) as exc:
            if isinstance(exc, UnicodeDecodeError):
                raise HTTPException(status_code=422, detail="Markdown must be UTF-8") from exc
            raise _vault_http_error(exc) from exc
        _publish([stat.key])
        file_index.schedule_index(cfg, [stat.key])
        return {"key": stat.key, "etag": stat.etag, "size": stat.size}

    @router.get("/files/tags")
    async def files_tags_get(key: str, cfg: Any = Depends(get_cfg)) -> dict:
        k = normalize_vault_key(key)
        store = _store(cfg)
        return await asyncio.to_thread(_file_tags_state, cfg, store, k)

    @router.put("/files/tags")
    async def files_tags_put(body: FileTagsPut, cfg: Any = Depends(get_cfg)) -> dict:
        k = normalize_vault_key(body.key)
        if not k or not _visible_key(k):
            raise HTTPException(status_code=404, detail="Not found")
        if is_encrypted_key(k):
            raise HTTPException(status_code=422, detail="Encrypted notes cannot have tags")
        tags = clean_tags(body.tags)
        store = _store(cfg)
        try:
            async with _save_lock(k):
                out = await asyncio.to_thread(_set_file_tags, cfg, store, k, tags)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc
        if out.get("source") == "frontmatter":
            _publish([k])
        return out

    @router.post("/files/reindex")
    async def files_reindex(cfg: Any = Depends(get_cfg)) -> dict:
        store = _store(cfg)
        try:
            return await asyncio.to_thread(file_index.reconcile, cfg, store)
        except VaultError as exc:
            raise _vault_http_error(exc) from exc

    # ── workspace ────────────────────────────────────────────────────────────

    @router.get("/workspace")
    def workspace_get(name: str = "default", cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            ws = db.scalar(select(PortalWorkspace).where(PortalWorkspace.name == name))
            if ws is None:
                return {"name": name, "layout": None, "updated_at": None}
            return {"name": ws.name, "layout": ws.layout, "updated_at": _iso(ws.updated_at)}

    @router.put("/workspace")
    def workspace_put(body: WorkspacePut, cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            ws = db.scalar(select(PortalWorkspace).where(PortalWorkspace.name == body.name))
            if ws is None:
                ws = PortalWorkspace(id=_new_id(), name=body.name)
                db.add(ws)
            ws.layout = body.layout
            ws.updated_at = _now()
            db.flush()
            return {"name": ws.name, "layout": ws.layout, "updated_at": _iso(ws.updated_at)}

    return router


def _publish(paths: list[str], etag: Optional[str] = None) -> None:
    """Tell the files sidebar (and other clients) that the portal wrote these keys."""
    from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

    publish_vault_event(paths, source="portal", etag=etag)
