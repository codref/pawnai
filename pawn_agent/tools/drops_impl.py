"""Quick drops: one short text saved at once as a vault note plus a timeline row.

The note under ``Pawn/Drops/{YYYY-MM-DD}/`` is the source of truth for the
text; ``portal_drops`` only holds structure (threads, nesting, proposals).
Every entry point (portal, ``/drop``, voice, ``note_drop`` tool) calls
``ingest_drop``. See docs/PORTAL.md "Drops".
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pawn_agent.utils.config import AgentConfig
from pawn_core.vault import dump_frontmatter
from pawn_core import vault_config

DROPS_FOLDER = "Drops"
SOURCES = ("portal", "voice", "chat", "matrix", "obsidian")
DEDUPE_WINDOW = timedelta(seconds=120)
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_SLUG_MAX = 40
_EXTRACT_PREFIX = re.compile(r"^\s*!task\b[:\s]*", re.IGNORECASE)


_VOICE_PREFIX = re.compile(
    r"^\s*(?:drop|nota|note|appunta|annota|segna)\s*[:,]\s*(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_ACK = {
    "it": ("Annotato.", "Già annotato."),
    "en": ("Noted.", "Already noted."),
}


def parse_voice_drop(message: str) -> Optional[str]:
    """Text after a spoken ``nota:`` / ``drop:`` / ``note:`` prefix, else None.

    A colon or comma is required so ordinary questions ("note che…") still
    reach the agent. The prefix is what the clients' transcripts produce when
    the user says "nota, chiama Anna".
    """
    match = _VOICE_PREFIX.match(message or "")
    if not match:
        return None
    body = match.group("body").strip()
    return body or None


def drop_ack(lang: str, duplicate: bool = False) -> str:
    """Short spoken confirmation in the user's language (Italian fallback)."""
    pair = _ACK.get((lang or "it")[:2].lower(), _ACK["it"])
    return pair[1] if duplicate else pair[0]


def drops_root(cfg: AgentConfig) -> str:
    root = (getattr(cfg.vault, "agent_root", "") or "Pawn").strip("/")
    return f"{root}/{DROPS_FOLDER}"


def _tz(cfg: AgentConfig) -> Any:
    name = (getattr(cfg.coworker, "timezone", "") or "UTC").strip() or "UTC"
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return timezone.utc


def split_prefix(text: str) -> tuple[str, bool]:
    """Strip a leading ``!task`` marker; it opts the drop into extraction."""
    raw = (text or "").strip()
    if _EXTRACT_PREFIX.match(raw):
        return _EXTRACT_PREFIX.sub("", raw, count=1).strip(), True
    return raw, False


def slug(text: str) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    cleaned = _UNSAFE.sub("", line).strip().lstrip("#").strip()
    return cleaned[:_SLUG_MAX].strip() or "drop"


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).encode()).hexdigest()[:24]


def drop_note_key(cfg: AgentConfig, text: str, when: datetime) -> str:
    local = when.astimezone(_tz(cfg))
    return f"{drops_root(cfg)}/{local:%Y-%m-%d}/{local:%H%M%S} {slug(text)}.md"


def render_drop_note(
    *,
    text: str,
    source: str,
    device: Optional[str],
    captured_at: datetime,
    thread: str = "",
    title: str = "",
) -> str:
    meta: dict[str, Any] = {
        "pawn": "drop",
        "tags": ["pawn/drop"],
        "source": source,
        "captured_at": captured_at.isoformat(),
    }
    if device:
        meta["device"] = device
    if thread:
        meta["thread"] = thread
    if title:
        meta["title"] = title
    return dump_frontmatter(meta, text.strip() + "\n")


def _naive_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def ingest_drop(
    cfg: AgentConfig,
    text: str,
    *,
    source: str = "portal",
    device: Optional[str] = None,
    extract: bool = False,
    store: Any = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Save one drop. Returns ``{id, note_key, status, duplicate}``.

    A repeat of the same text inside ``DEDUPE_WINDOW`` returns the earlier drop
    with ``duplicate: true`` and writes nothing.
    """
    body, prefixed = split_prefix(text)
    if not body:
        raise ValueError("A drop needs some text.")
    source = source if source in SOURCES else "portal"
    extract = bool(extract or prefixed)
    when = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    from pawn_core.database import _get_session  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalDrop  # noqa: PLC0415

    digest = content_hash(body)
    with _get_session(cfg.db_dsn) as db:
        prior = (
            db.query(PortalDrop)
            .filter(PortalDrop.content_hash == digest, PortalDrop.kind == "drop")
            .order_by(PortalDrop.captured_at.desc())
            .first()
        )
        if prior is not None and prior.captured_at is not None:
            if _naive_utc(when) - prior.captured_at <= DEDUPE_WINDOW:
                return {
                    "id": prior.id,
                    "note_key": prior.note_key,
                    "status": prior.status,
                    "duplicate": True,
                }

    vault = store if store is not None else vault_config.vault_store_from_config(cfg)
    key = drop_note_key(cfg, body, when)
    vault.write(
        key,
        render_drop_note(text=body, source=source, device=device, captured_at=when),
        skip_guards=True,
    )

    drop_id = uuid4().hex
    stamp = _naive_utc(when)
    with _get_session(cfg.db_dsn) as db:
        db.add(
            PortalDrop(
                id=drop_id,
                kind="drop",
                note_key=key,
                content_hash=digest,
                source=source,
                device=device,
                title="",
                status="raw",
                extract=extract,
                captured_at=stamp,
                created_at=stamp,
                updated_at=stamp,
            )
        )
        db.commit()
    return {"id": drop_id, "note_key": key, "status": "raw", "duplicate": False}
