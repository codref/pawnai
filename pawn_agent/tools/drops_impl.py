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
    remind_at: Optional[str] = None,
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
    if remind_at:
        meta["remind_at"] = remind_at
        meta["remind_state"] = "pending"
        meta["tags"] = ["pawn/drop", "pawn/reminder"]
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
    remind_at: Optional[datetime] = None,
    when_text: Optional[str] = None,
    remind_guess: bool = False,
) -> dict[str, Any]:
    """Save one drop. Returns ``{id, note_key, status, duplicate, remind_at}``.

    With *remind_at* (aware) the drop is also a reminder: the ``reminders``
    loop delivers it when due (``pawn_server/core/drops.py``).

    A repeat of the same text (and due time) inside ``DEDUPE_WINDOW`` returns
    the earlier drop with ``duplicate: true`` and writes nothing.
    """
    body, prefixed = split_prefix(text)
    if not body:
        raise ValueError("A drop needs some text.")
    source = source if source in SOURCES else "portal"
    extract = bool(extract or prefixed)
    when = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    due = _naive_utc(remind_at) if remind_at is not None else None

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
            same_due = (prior.remind_at is None) == (due is None) and (
                due is None or abs((prior.remind_at - due).total_seconds()) < 120
            )
            if _naive_utc(when) - prior.captured_at <= DEDUPE_WINDOW and same_due:
                return {
                    "id": prior.id,
                    "note_key": prior.note_key,
                    "status": prior.status,
                    "duplicate": True,
                    "remind_at": _iso_utc(prior.remind_at),
                }

    vault = store if store is not None else vault_config.vault_store_from_config(cfg)
    key = drop_note_key(cfg, body, when)
    with _get_session(cfg.db_dsn) as db:
        taken = {
            k
            for (k,) in db.query(PortalDrop.note_key).filter(
                PortalDrop.note_key.like(key[: -len(".md")] + "%")
            )
        }
    n = 2
    while key in taken:  # same second, same slug: "093015 text 2.md"
        key = drop_note_key(cfg, body, when)[: -len(".md")] + f" {n}.md"
        n += 1
    vault.write(
        key,
        render_drop_note(
            text=body,
            source=source,
            device=device,
            captured_at=when,
            remind_at=remind_at.astimezone(_tz(cfg)).isoformat() if remind_at else None,
        ),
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
                remind_at=due,
                remind_state="pending" if due else None,
                remind_device=device if due else None,
                when_text=(when_text or None) if due else None,
                remind_guess=bool(remind_guess) if due else False,
            )
        )
        db.commit()
    return {
        "id": drop_id,
        "note_key": key,
        "status": "raw",
        "duplicate": False,
        "remind_at": _iso_utc(due),
    }


def _iso_utc(dt: Optional[datetime]) -> Optional[str]:
    return dt.replace(tzinfo=timezone.utc).isoformat() if dt else None


# ── reminders ────────────────────────────────────────────────────────────────


def ingest_reminder(
    cfg: AgentConfig,
    text: str,
    *,
    when: str = "",
    remind_at: Optional[datetime] = None,
    source: str = "voice",
    device: Optional[str] = None,
    lang: str = "it",
    store: Any = None,
    now: Optional[datetime] = None,
    complete: Any = None,
) -> tuple[dict[str, Any], str]:
    """Save a reminder drop; returns ``(receipt, speak)``.

    *remind_at* wins when given. Otherwise *when* (the spoken time phrase, may
    be empty) is resolved by ``reminder_time.resolve_when``: rule, then the
    background model, then a flagged guess.
    """
    from pawn_agent.tools import reminder_time  # noqa: PLC0415

    tz = _tz(cfg)
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    guess = False
    if remind_at is not None:
        due = remind_at if remind_at.tzinfo else remind_at.replace(tzinfo=tz)
        due = due.astimezone(timezone.utc)
        if due <= current:
            raise ValueError("remind_at must be in the future.")
    else:
        spoken = reminder_time.SpokenReminder(
            when_text=(when or "").strip(), body=text.strip(), utterance=f"{when} {text}".strip()
        )
        resolved = reminder_time.resolve_when(
            cfg, spoken, tz=tz, now=current, lang=lang, complete=complete
        )
        due, guess = resolved.at, resolved.guess
    receipt = ingest_drop(
        cfg,
        text,
        source=source,
        device=device,
        store=store,
        now=current,
        remind_at=due,
        when_text=when,
        remind_guess=guess,
    )
    speak = reminder_time.reminder_ack(
        due, tz=tz, now=current, lang=lang, duplicate=receipt["duplicate"]
    )
    return receipt, speak
