"""ORM models for the Pawn portal (chats, folders, clips, annotations, workspace).

The portal keeps its own transcript mirror (``portal_messages``) so messages
have stable ids for annotations, clips and forks, and the raw user text stays
separate from the context injected into the agent prompt. sallm remains the
model's memory; nothing here is read by the agent loop. See docs/PORTAL.md.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from pawn_core.database import Base


class PortalChatFolder(Base):
    """A (nestable) folder that groups saved chats in the left sidebar."""

    __tablename__ = "portal_chat_folders"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    parent_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("portal_chat_folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(String, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalChat(Base):
    """One portal conversation; ``conversation_key`` is the sallm session id."""

    __tablename__ = "portal_chats"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    conversation_key: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    folder_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("portal_chat_folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    parent_chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    fork_from_message_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # Side chats: what the chat was spawned from ({kind, ref, quote, anchor}).
    origin: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # Auto-naming: the background model may (re)write title/tags until the
    # user edits them; autoname_seq is the message seq it last ran at.
    title_auto: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    tags_auto: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    autoname_seq: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    last_message_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalMessage(Base):
    """One user or assistant turn as the portal shows it."""

    __tablename__ = "portal_messages"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        String, ForeignKey("portal_chats.id", ondelete="CASCADE"), nullable=False, index=True
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # Notes, selection, image metadata, origin, written_files.
    context: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Set by "/archive <date>": hidden from the chat view, still searchable.
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalClip(Base):
    """A saved portion of a chat (a few messages, or a selection across them)."""

    __tablename__ = "portal_clips"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    message_ids: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    content_md: Mapped[str] = mapped_column(Text, nullable=False, default="")
    vault_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalAnnotation(Base):
    """Highlight + note on any target (message, file, item, session, clip, capture)."""

    __tablename__ = "portal_annotations"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    target_kind: Mapped[str] = mapped_column(String, nullable=False, index=True)
    target_ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # Text-quote selector {exact, prefix, suffix} plus optional {start, end} hint.
    anchor: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    body_md: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    color: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    side_chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class AnnotationInk(Base):
    """Pen strokes of an annotation made in Pawn Reader (docs/READER.md).

    ``strokes`` is ``{w, h, strokes: [[x, y, p, …], …]}`` relative to the
    passage it was written beside. ``state``: none (no ink) | pending | done |
    unclear | failed; ``answer_state``: none | queued | working | done | failed.
    """

    __tablename__ = "annotation_ink"

    annotation_id: Mapped[str] = mapped_column(String, primary_key=True)
    device_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    strokes: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # What Pawn read. The user edited it when the annotation's body differs.
    transcript: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    state: Mapped[str] = mapped_column(String, nullable=False, default="none", index=True)
    tries: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    answer_state: Mapped[str] = mapped_column(String, nullable=False, default="none", index=True)
    answer_md: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # The question the answer belongs to, so an edited one is asked again.
    asked: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # When the night shift last compared the note with open subjects.
    night_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalWorkspace(Base):
    """Serialized dockview layout (tiles, floating windows, pins)."""

    __tablename__ = "portal_workspaces"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False, default="default")
    layout: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalBoard(Base):
    """One brainmap board: what is on it (seed + pins - hidden) and its layout.

    ``name`` is the board id used in URLs (``items`` is built in; user boards
    are ``b-…``). Meaning (links, parents, subjects) stays in the emergence
    tables; a board only stores membership, note cards and positions.
    """

    __tablename__ = "portal_boards"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    # items | lens | manual | question
    kind: Mapped[str] = mapped_column(String, nullable=False, default="manual")
    # Lens seed: {q, kinds, statuses, tags, people, subject_ids, sources}
    spec: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    pins: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    hidden: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    # Accepted note cards: [{id, title, body, sources: [node_id]}]
    notes: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    folder_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # Question boards: the em_subjects row the night shift works on.
    subject_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # {node_id: {x, y, pinned}}
    positions: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # {x, y, zoom}
    viewport: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Boards v2 (migration 0049). draft (no question) | open | stalled | concluded | dropped
    state: Mapped[str] = mapped_column(String, nullable=False, default="draft")
    # full | propose | off; None = the global default
    autonomy: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    budget: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    sources: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    verdict: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # case | matrix | web
    view: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # When a lens last added its new matches to the tray.
    refreshed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalBoardEntry(Base):
    """One card's membership of a board (the ledger; replaces ``pins``/``hidden``).

    ``tray`` = dropped, not sorted yet; ``placed`` = on the wall; ``discarded``
    = off the board, with the reason. Context cards (people, tapes, one-hop
    subjects) and a question board's evidence are not entries.
    """

    __tablename__ = "portal_board_entries"
    __table_args__ = (UniqueConstraint("board", "ref", name="uq_portal_board_entries_board_ref"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    ref: Mapped[str] = mapped_column(String, nullable=False)
    # tray | placed | merged | discarded
    state: Mapped[str] = mapped_column(String, nullable=False, default="tray")
    claim_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # merged: the card this one restates (drawn stacked behind it)
    fact_ref: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # for | against | resolves | context
    side: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # user | lens | shift | night
    added_by: Mapped[str] = mapped_column(String, nullable=False, default="user")
    shift_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalBoardLog(Base):
    """Everything done on a board, by the user or by Pawn, with what it changed."""

    __tablename__ = "portal_board_log"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    shift_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    # user | pawn
    actor: Mapped[str] = mapped_column(String, nullable=False, default="user")
    action: Mapped[str] = mapped_column(String, nullable=False)
    target_ref: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    before: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    after: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_refs: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    url: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    undone_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    undone_by: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class PortalBoardRating(Base):
    """How one card bears on one claim (the evidence × claims matrix)."""

    __tablename__ = "portal_board_ratings"
    __table_args__ = (
        UniqueConstraint("board", "ref", "claim_ref", name="uq_portal_board_ratings_cell"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    ref: Mapped[str] = mapped_column(String, nullable=False)
    claim_ref: Mapped[str] = mapped_column(String, nullable=False)
    # for | against | resolves | neutral
    rating: Mapped[str] = mapped_column(String, nullable=False)
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    by: Mapped[str] = mapped_column(String, nullable=False, default="pawn")
    shift_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalBoardShift(Base):
    """One working session by Pawn on a board (docs/plans/BOARDS_V2.md, phase 3)."""

    __tablename__ = "portal_board_shifts"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # drop | manual | night
    trigger: Mapped[str] = mapped_column(String, nullable=False)
    # queued | running | done | stopped | failed | undone | skipped
    status: Mapped[str] = mapped_column(String, nullable=False, default="queued")
    progress: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    job_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    budget_used: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    stats: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    report_md: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    verdict_before: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    verdict_after: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    state_before: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    state_after: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class PortalBoardRead(Base):
    """A web page a shift read for a board (migration 0051). Cited pages are
    the evidence cards ``read:{id}``; the others are the shift's reading log."""

    __tablename__ = "portal_board_reads"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    shift_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    url: Mapped[str] = mapped_column(String, nullable=False)
    host: Mapped[str] = mapped_column(String, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # cited | read | refused
    status: Mapped[str] = mapped_column(String, nullable=False, default="cited")
    note_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalBoardProposal(Base):
    """A ghost card / string / group / pin proposed for a board, until decided."""

    __tablename__ = "portal_board_proposals"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    board: Mapped[str] = mapped_column(String, nullable=False, index=True)
    chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # chat | night
    origin: Mapped[str] = mapped_column(String, nullable=False, default="chat")
    # string | card | group | pin
    kind: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # proposed | accepted | rejected
    status: Mapped[str] = mapped_column(String, nullable=False, default="proposed")
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalDrop(Base):
    """One quick drop (or a thread that groups drops) on the Drops timeline.

    The text lives in the vault note ``note_key`` (the source of truth); this
    row only holds structure: where the drop nests and what the background
    model proposed. Thread rows have ``kind == "thread"`` and no note.
    """

    __tablename__ = "portal_drops"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    # drop | thread
    kind: Mapped[str] = mapped_column(String, nullable=False, default="drop")
    note_key: Mapped[Optional[str]] = mapped_column(String, nullable=True, unique=True)
    content_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # portal | voice | chat | matrix | obsidian
    source: Mapped[str] = mapped_column(String, nullable=False, default="portal")
    device: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    thread_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    parent_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # raw | proposed | nested
    status: Mapped[str] = mapped_column(String, nullable=False, default="raw")
    # {action, thread_id, parent_id, title, confidence}
    proposal: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    extract: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    captured_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Reminder drops (docs/QUICK_DROP.md "Reminders"): due time in naive UTC.
    remind_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    # pending | fired | done | failed (None for plain notes)
    remind_state: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    fired_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    remind_device: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # The spoken time phrase ("tra qualche ora"), kept for display.
    when_text: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # True when the time was a fallback guess, not resolved.
    remind_guess: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    remind_tries: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class EventAlert(Base):
    """What was already done before a planner event (``event_alerts.py``)."""

    __tablename__ = "event_alerts"
    __table_args__ = (UniqueConstraint("event_id", "start", "kind", name="uq_event_alerts_once"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    event_id: Mapped[str] = mapped_column(String, nullable=False)
    # The event's local start as written in the note: a moved event is a new alert.
    start: Mapped[str] = mapped_column(String, nullable=False)
    # prep | ping
    kind: Mapped[str] = mapped_column(String, nullable=False)
    # working | pending (try again) | done | failed
    state: Mapped[str] = mapped_column(String, nullable=False, default="working")
    # prep | assistant | phone
    channel: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    tries: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class PortalFileTags(Base):
    """Tags for vault files whose body Pawn can't or shouldn't rewrite."""

    __tablename__ = "portal_file_tags"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalFileIndex(Base):
    """Searchable text extracted from one vault file (see file_index.py)."""

    __tablename__ = "portal_file_index"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    etag: Mapped[str] = mapped_column(String, nullable=False, default="")
    size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    modified: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String, nullable=False, default="other")
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class PortalDocEdit(Base):
    """A document the user edited in the portal ("Latest edited")."""

    __tablename__ = "portal_doc_edits"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    # The title the last save stamped; a different one in the note is the user's.
    auto_title: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    encrypted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    edited_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)


class PortalNoteCrypto(Base):
    """Public parameters of the encrypted-notes passphrase (one row).

    ``check`` is an envelope only the right passphrase can open, so a typo is
    caught in the browser. No key or passphrase is ever stored.
    """

    __tablename__ = "portal_note_crypto"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    kdf: Mapped[str] = mapped_column(String, nullable=False)
    iterations: Mapped[int] = mapped_column(Integer, nullable=False)
    salt: Mapped[str] = mapped_column(String, nullable=False)
    check: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalEntryStyle(Base):
    """Appearance of one sidebar entry: custom icon, icon tint, header banner.

    ``target_kind`` is chat | board | folder | file; ``target_ref`` is the chat
    id, board name, folder id or vault key. Colours are palette keys (see
    ``portal_styles.py``), never raw CSS, so light/dark variants stay in CSS.
    """

    __tablename__ = "portal_entry_styles"

    target_kind: Mapped[str] = mapped_column(String, primary_key=True)
    target_ref: Mapped[str] = mapped_column(String, primary_key=True)
    icon: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    icon_tint: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # {type: solid|gradient, swatch?: key, gradient?: key}
    header: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalTagStyle(Base):
    """A palette colour for one tag path; children inherit it in the UI."""

    __tablename__ = "portal_tag_styles"

    tag: Mapped[str] = mapped_column(String, primary_key=True)
    color: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class WebPage(Base):
    """One page in the browser history (Trail, docs/BROWSER_COMPANION.md#trail).

    Keyed by canonical URL. ``excerpt`` is the readable text of a page the user
    stayed on (capped by ``web_trail.max_text_chars``); it is also chunked into
    ``knowledge_chunks`` (``source_kind: web_page``, ``source_ref: web:{id}``)
    for semantic search.
    """

    __tablename__ = "web_pages"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    url_canonical: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    url: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    domain: Mapped[str] = mapped_column(String, nullable=False, default="", index=True)
    first_seen: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_seen: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    visit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dwell_total_s: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    text_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    text_chars: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    excerpt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    library_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class WebVisit(Base):
    """One visit to a :class:`WebPage`; ``id`` is the client's visit id (idempotent)."""

    __tablename__ = "web_visits"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    page_id: Mapped[str] = mapped_column(
        String, ForeignKey("web_pages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    visited_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    left_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    dwell_s: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    referrer: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    transition: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    device: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class PortalShare(Base):
    """One "dead drop": a read-only public link to a chat, vault file, library
    item or session (docs/SHARING.md). Only the sha256 of the link token is
    stored. ``snapshot`` holds the frozen document and is cleared once the share
    is revoked, expired or burnt."""

    __tablename__ = "portal_shares"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # chat|file|library|session
    ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    token_hash: Mapped[str] = mapped_column(String, nullable=False, unique=True, index=True)
    mode: Mapped[str] = mapped_column(String, nullable=False, default="frozen")  # frozen|live
    options: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    password_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    grant_key: Mapped[str] = mapped_column(String, nullable=False)
    snapshot: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    max_opens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    opens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    revoked_reason: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    last_opened_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PortalShareAccess(Base):
    """One attempt to open a share."""

    __tablename__ = "portal_share_access"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    share_id: Mapped[str] = mapped_column(
        String, ForeignKey("portal_shares.id", ondelete="CASCADE"), nullable=False, index=True
    )
    at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ip: Mapped[str] = mapped_column(String, nullable=False, default="")
    user_agent: Mapped[str] = mapped_column(String, nullable=False, default="")
    outcome: Mapped[str] = mapped_column(String, nullable=False)


PORTAL_TABLES = [
    PortalShare.__table__,
    PortalShareAccess.__table__,
    PortalChatFolder.__table__,
    PortalChat.__table__,
    PortalMessage.__table__,
    PortalClip.__table__,
    PortalAnnotation.__table__,
    AnnotationInk.__table__,
    PortalWorkspace.__table__,
    PortalBoard.__table__,
    PortalBoardProposal.__table__,
    PortalBoardEntry.__table__,
    PortalBoardLog.__table__,
    PortalBoardRating.__table__,
    PortalBoardShift.__table__,
    PortalBoardRead.__table__,
    PortalDrop.__table__,
    EventAlert.__table__,
    PortalFileTags.__table__,
    PortalFileIndex.__table__,
    PortalDocEdit.__table__,
    PortalNoteCrypto.__table__,
    PortalEntryStyle.__table__,
    PortalTagStyle.__table__,
    WebPage.__table__,
    WebVisit.__table__,
]
