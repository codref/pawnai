"""ORM models and DB session factory for pawn-agent."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional, Tuple

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger as sa_BigInteger
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from pawn_core.database import Base as _Base  # noqa: F401
from pawn_core.database import (
    GraphTriple,
    SessionAnalysis,
    SpeakerName,
    TranscriptionSegment,
    _get_session,
    get_engine,
    make_db_session,
)
from pawn_core.vault import normalize_vault_key


class AgentRun(_Base):
    """Persists every agent execution for history / auditability."""

    __tablename__ = "agent_runs"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    message_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="queue", index=True)
    schedule_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    scheduled_fire_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    command: Mapped[str] = mapped_column(String, nullable=False)
    prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    model: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    parent_run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    depth: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    event_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)


class UsageLlmCall(_Base):
    """One LLM call (agent step or one-shot), recorded by ``pawn_agent/core/usage.py``."""

    __tablename__ = "usage_llm_calls"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    model: Mapped[str] = mapped_column(String, nullable=False, default="")
    provider: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="other")
    purpose: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reasoning_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    elapsed_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ok: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    error_kind: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class UsageToolCall(_Base):
    """One CliTool run inside an agent turn, recorded by ``pawn_agent/core/usage.py``."""

    __tablename__ = "usage_tool_calls"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="other")
    tool: Mapped[str] = mapped_column(String, nullable=False, index=True)
    skill: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    returncode: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ok: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    elapsed_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    output_chars: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class AgentRunWrite(_Base):
    """One vault write made during an agent run (``pawn_agent/core/run_writes.py``).

    ``op`` is ``write|move|delete``; ``dst_key`` is the destination of a move.
    Read by the portal's chat Resources dock (migration 0057).
    """

    __tablename__ = "agent_run_writes"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    run_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    key: Mapped[str] = mapped_column(String, nullable=False)
    op: Mapped[str] = mapped_column(String, nullable=False, default="write")
    dst_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class QualityTurn(_Base):
    """Evidence of one agent turn (``pawn_agent/core/quality``, migration 0065)."""

    __tablename__ = "quality_turns"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="other")
    model: Mapped[str] = mapped_column(String, nullable=False, default="")
    skill: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    stopped: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Raw replies, nudges and tool calls with their output (trimmed).
    steps: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    # Fingerprints of the checks that fired.
    checks: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    # Code versions and harness settings of the turn.
    info: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class QualityIssue(_Base):
    """One kind of failure, however often it happens; shown as a System chat."""

    __tablename__ = "quality_issues"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    # "{check}:{key}", or "user:{flag id}" for one only the user saw.
    fingerprint: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    # Fingerprints of issues merged into this one.
    aliases: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    title: Mapped[str] = mapped_column(String, nullable=False)
    # open | fixed | dismissed
    status: Mapped[str] = mapped_column(String, nullable=False, default="open", index=True)
    count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    models: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    # Came back after it was marked fixed.
    regressed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    first_seen: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    last_seen: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    closed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class QualityFlag(_Base):
    """A turn that belongs to an issue, found by a check or flagged by the user."""

    __tablename__ = "quality_flags"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    issue_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # The flagged portal message (user flags only).
    message_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # broken | wrong | undone | tool | other
    reason: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # check | portal | slash
    surface: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class AgentMemoryLog(_Base):
    """One change to ``About me.md`` made by the agent (``core/about_me.py``).

    ``op`` is ``add|replace|remove``. ``undone_at`` set means the user took it
    back, so the fact is never learned again (migration 0063).
    """

    __tablename__ = "agent_memory_log"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    op: Mapped[str] = mapped_column(String, nullable=False, default="add")
    section: Mapped[str] = mapped_column(String, nullable=False, default="")
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    old_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    undone_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentSelfState(_Base):
    """Last version of the agent's own note (``core/self_space.py``, migration 0063).

    The vault copy is a mirror: when it differs from ``text`` somebody else
    edited it, and the next access puts this version back.
    """

    __tablename__ = "agent_self_state"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    rev: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_by: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class AgentSchedule(_Base):
    """A durable schedule for future pawn-agent turns."""

    __tablename__ = "agent_schedules"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    session_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    model: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="active", index=True)
    schedule_kind: Mapped[str] = mapped_column(String, nullable=False)
    timezone: Mapped[str] = mapped_column(String, nullable=False)
    run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    interval_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cron_expression: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    next_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[str] = mapped_column(String, nullable=False, default="user")
    created_from_proposal_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    metadata_json: Mapped[Optional[Any]] = mapped_column("metadata", JSON, nullable=True)
    output_note: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class AgentScheduleProposal(_Base):
    """A model- or user-created proposal for a schedule mutation."""

    __tablename__ = "agent_schedule_proposals"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    action: Mapped[str] = mapped_column(String, nullable=False, index=True)
    schedule_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("agent_schedules.id"), nullable=True, index=True
    )
    proposed_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    rationale: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="proposed", index=True)
    proposed_by_run_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("agent_runs.id"), nullable=True
    )
    proposed_by_session_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    reviewed_by: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class AgentScheduleFire(_Base):
    """One due execution attempt for an agent schedule."""

    __tablename__ = "agent_schedule_fires"
    __table_args__ = (
        UniqueConstraint("schedule_id", "scheduled_for", name="uq_agent_schedule_fire_once"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    schedule_id: Mapped[str] = mapped_column(
        String, ForeignKey("agent_schedules.id"), nullable=False, index=True
    )
    scheduled_for: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="claimed", index=True)
    agent_run_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("agent_runs.id"), nullable=True, index=True
    )
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    claimed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class ApiIpBlacklist(_Base):
    """Client IPs blocked by API brute-force / scan heuristics."""

    __tablename__ = "api_ip_blacklist"

    ip: Mapped[str] = mapped_column(String, primary_key=True)
    reason: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class VaultTask(_Base):
    """Durable lifecycle for one vault-sourced agent task note."""

    __tablename__ = "vault_tasks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    key: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="queued", index=True)
    conversation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    instruction_hash: Mapped[str] = mapped_column(String, nullable=False)
    etag: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    via: Mapped[str] = mapped_column(String, nullable=False, default="vault")
    agent_run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    matrix_notify_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    instruction_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    note_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Job kind: ask | push_note | upload (vault-watcher tasks are always ask).
    kind: Mapped[str] = mapped_column(String, nullable=False, default="ask")
    # Kind-specific request data and outcome (e.g. upload target key).
    payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    result_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class CoworkerItem(_Base):
    """One extracted decision, commitment, question, or follow-up proposal."""

    __tablename__ = "coworker_items"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    short_id: Mapped[str] = mapped_column(String, nullable=False, unique=True, index=True)
    source_kind: Mapped[str] = mapped_column(String, nullable=False, index=True)
    source_ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    owner: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    due: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    thread: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    interrupt: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    movement: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    fingerprint: Mapped[str] = mapped_column(String, nullable=False, index=True)
    recurrence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String, nullable=False, default="new", index=True)
    # inbox | approvals | watch | ledger | feed (coworker/admission.py, migration 0046)
    lane: Mapped[str] = mapped_column(
        String, nullable=False, default="inbox", server_default="inbox", index=True
    )
    snooze_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # When an untouched open item becomes ``expired`` (migration 0047).
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    note_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CoworkerItemEffect(_Base):
    """A triage side effect waiting for the background worker (outbox).

    ``effect`` is ``note`` (render the item note from the row), ``note_delete``
    (``args.key``), ``thread_append`` (``args.thread``/``heading``/``line``) or
    ``label_embed`` (embed the item's emergence label). See
    ``pawn_agent/core/coworker/effects.py``.
    """

    __tablename__ = "coworker_item_effects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    effect: Mapped[str] = mapped_column(String, nullable=False)
    args: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    next_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    done_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CoworkerSuppression(_Base):
    """Fingerprints the user asked Pawn to stop surfacing."""

    __tablename__ = "coworker_suppressions"

    fingerprint: Mapped[str] = mapped_column(String, primary_key=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CoworkerSourceMute(_Base):
    """A source (session, note) the user muted: it stops feeding the inbox,
    boards and night jobs. ``state`` records what the mute changed."""

    __tablename__ = "coworker_source_mutes"

    source_kind: Mapped[str] = mapped_column(String, primary_key=True)
    source_ref: Mapped[str] = mapped_column(String, primary_key=True)
    reason: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    state: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class AgentUserSkill(_Base):
    """Approval and switches for one skill (``pawn_agent/core/user_skills.py``).

    User skills are vault notes under ``{agent_root}/Skills/``; a note is live
    only while its hash equals ``sha256_approved`` and ``enabled`` is set.
    ``origin='builtin'`` rows only override a built-in skill's ``enabled`` /
    ``auto_select``.
    """

    __tablename__ = "agent_user_skills"

    slug: Mapped[str] = mapped_column(String, primary_key=True)
    origin: Mapped[str] = mapped_column(String, nullable=False, default="user")
    path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auto_select: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    autonomy: Mapped[str] = mapped_column(String, nullable=False, default="confirm")
    sha256_approved: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    sha256_seen: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class VaultNoteState(_Base):
    """Etag ledger so the vault scanner does not reprocess quiet notes."""

    __tablename__ = "vault_note_state"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    etag: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_processed_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class KnowledgeChunk(_Base):
    """Shared embedding of a note, transcript, analysis, or coworker item."""

    __tablename__ = "knowledge_chunks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    source_kind: Mapped[str] = mapped_column(String, nullable=False, index=True)
    source_ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    heading: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list] = mapped_column(Vector(1024), nullable=False)
    content_hash: Mapped[str] = mapped_column(String, nullable=False, index=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class Device(_Base):
    """A registered phone (pawn-assistant) that pushes context and runs tools."""

    __tablename__ = "devices"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    token_hash: Mapped[str] = mapped_column(String, nullable=False)
    unifiedpush_endpoint: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    enabled_categories: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    # Live tools the device will run (location_now, status_now, sms_send, notify, speak, …).
    capabilities: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_seen: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # phone (UnifiedPush wake-ups) | desktop (SSE command stream). See docs/ASSISTANTS.md.
    kind: Mapped[str] = mapped_column(
        String, nullable=False, default="phone", server_default="phone"
    )
    platform: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # Last reported presence: {state: active|idle|away, headset?, on_call?, last_wake_at?}.
    presence: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    presence_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Media player state from the last progress report (docs/LIBRARY.md#voice-playback):
    # {state, item_id, title, position_s, seconds, at}.
    media_state: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class VoiceThread(_Base):
    """One ``voice:`` conversation and the device that currently holds it."""

    __tablename__ = "voice_threads"

    conversation: Mapped[str] = mapped_column(String, primary_key=True)
    device_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("devices.id", ondelete="SET NULL"), nullable=True, index=True
    )
    access: Mapped[str] = mapped_column(String, nullable=False, default="chat")
    lang: Mapped[str] = mapped_column(String, nullable=False, default="it")
    # active | handed_off | ended
    state: Mapped[str] = mapped_column(String, nullable=False, default="active", index=True)
    turns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_user: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    portal_chat_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_turn_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)


class AccessRequest(_Base):
    """A request for full voice access on one device, approved on another (phone)."""

    __tablename__ = "access_requests"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    requester_device_id: Mapped[str] = mapped_column(
        String, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    approver_device_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("devices.id", ondelete="CASCADE"), nullable=True
    )
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=15)
    # pending | approved | denied | expired | error
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending", index=True)
    command_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    access_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class WakeClip(_Base):
    """A labelled 2 s wake-word clip uploaded by an assistant for retraining."""

    __tablename__ = "wake_clips"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    device_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("devices.id", ondelete="CASCADE"), nullable=True, index=True
    )
    label: Mapped[str] = mapped_column(String, nullable=False, index=True)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    path: Mapped[str] = mapped_column(String, nullable=False)
    size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    meta: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    captured_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)


class WakeModel(_Base):
    """A published wake-word model; the ``active`` one is what assistants download."""

    __tablename__ = "wake_models"

    version: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False, default="hey_pawn")
    path: Mapped[str] = mapped_column(String, nullable=False)
    sha256: Mapped[str] = mapped_column(String, nullable=False)
    size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Suggested {wake, barge_in} thresholds from `wake-train calibrate`.
    thresholds: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PhoneEvent(_Base):
    """One opt-in phone event (call, sms, notification, location, status)."""

    __tablename__ = "phone_events"
    __table_args__ = (UniqueConstraint("device_id", "dedup_key", name="uq_phone_events_dedup"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    device_id: Mapped[str] = mapped_column(
        String, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String, nullable=False, index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    dedup_key: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    received_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class DeviceCommand(_Base):
    """A tool call queued for a phone (live read or gated action)."""

    __tablename__ = "device_commands"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    device_id: Mapped[str] = mapped_column(
        String, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tool: Mapped[str] = mapped_column(String, nullable=False)
    args: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending", index=True)
    result: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class BrowseWorkflow(_Base):
    """Approval and switches for one browser workflow (``kind: workflow``
    recipe note). See ``pawn_server/core/browser/workflows.py``."""

    __tablename__ = "browse_workflows"

    slug: Mapped[str] = mapped_column(String, primary_key=True)
    sha256_approved: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    autonomy: Mapped[str] = mapped_column(String, nullable=False, default="confirm")
    runs_on: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class BrowseWorkflowRun(_Base):
    """One workflow action: a run, an open tab, a slot write/read, a close.

    ``status`` is ``awaiting_approval`` until the user approves an action that
    needs it, then ``ok`` / ``error`` / ``rejected`` / ``expired``. ``args``
    holds the device command args (param values included); ``result`` what the
    browser returned.
    """

    __tablename__ = "browse_workflow_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    slug: Mapped[str] = mapped_column(String, nullable=False, index=True)
    sha256: Mapped[str] = mapped_column(String, nullable=False)
    op: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, index=True)
    args: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    result: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    device: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    tab: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    item_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    actor: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class BrowsePulse(_Base):
    """A recipe run on a schedule; alerts when its output changes (docs/BROWSE.md).

    ``sha256`` is the recipe hash the user approved: unattended runs refuse any
    other. ``pending_sha256`` waits for approval after an edit or a repair.
    ``state`` holds the last output, seen ids and counters.
    """

    __tablename__ = "browse_pulses"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    recipe: Mapped[str] = mapped_column(String, nullable=False, index=True)
    sha256: Mapped[str] = mapped_column(String, nullable=False)
    pending_sha256: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    device: Mapped[str] = mapped_column(String, nullable=False, default="")
    schedule_kind: Mapped[str] = mapped_column(String, nullable=False, default="interval")
    interval_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cron_expression: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    timezone: Mapped[str] = mapped_column(String, nullable=False, default="UTC")
    condition_kind: Mapped[str] = mapped_column(String, nullable=False, default="new")
    condition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    interrupt: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # proposed | active | paused | rejected
    status: Mapped[str] = mapped_column(String, nullable=False, default="proposed", index=True)
    paused_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    state: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    repairs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_alert_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # The conversation that proposed it (``chat:{uuid}``, ``matrix:…``): its
    # events are posted there and the agent in it manages the pulse.
    origin_conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    # How its feed renders (title/link field, typed columns, sort, view,
    # charts). Not part of the recipe hash: changing it needs no approval.
    display: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class BrowsePulseEntry(_Base):
    """One entry a pulse has seen (its feed): latest data, when, and a numeric history.

    ``key`` is the recipe's id field (``_page`` for one-object recipes).
    ``gone_at`` is set while the entry is missing from the latest output.
    ``read_at`` / ``saved`` are the user's (and the agent's) reading state.
    ``history`` is a capped list of ``{"t": iso, field: number, ...}`` points,
    appended only when a number changed.
    """

    __tablename__ = "browse_pulse_entries"
    __table_args__ = (UniqueConstraint("pulse_id", "key", name="uq_browse_pulse_entries_key"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    pulse_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    key: Mapped[str] = mapped_column(String, nullable=False)
    data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    history: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    first_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    changed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    gone_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    alerted_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    read_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    saved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class BrowsePulseRun(_Base):
    """One successful pulse run: counts and numeric aggregates (the feed's chart)."""

    __tablename__ = "browse_pulse_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    pulse_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    new: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    changed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gone: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    alerted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class BrowsePulseSubscription(_Base):
    """Who else gets a pulse's news: a chat or a board (docs/BROWSE.md#feeds).

    ``mode``: ``alert`` (every alert) or ``digest`` (a batch of unread entries
    at ``cron``). ``react``: a chat runs an agent turn about it; a board runs a
    board-chat turn that may only propose. The origin chat is an implicit
    ``chat`` / ``alert`` subscription without a row.
    """

    __tablename__ = "browse_pulse_subscriptions"
    __table_args__ = (
        UniqueConstraint(
            "pulse_id", "target_kind", "target_ref", name="uq_browse_pulse_subscriptions"
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    pulse_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    target_kind: Mapped[str] = mapped_column(String, nullable=False)  # chat | board
    target_ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String, nullable=False, default="alert")
    cron_expression: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    react: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_delivered_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    next_digest_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class BrowsePulseEvent(_Base):
    """What happened to a pulse: shown as chat cards, in the Pulses tab, and to the agent.

    ``kind``: proposed | approved | rejected | alert | repaired | repair_pending |
    recipe_changed | paused | resumed | offline | edited | deleted | run | undone.
    ``actor``: agent | user | system. ``edited`` rows keep ``data.before`` /
    ``data.after`` for Undo. ``delivered_at`` is set once the origin
    conversation's agent has been told about it (next turn).
    """

    __tablename__ = "browse_pulse_events"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    pulse_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    actor: Mapped[str] = mapped_column(String, nullable=False, default="system")
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    item_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    conversation: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    delivered_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)


class LibraryItem(_Base):
    """One saved web article (docs/LIBRARY.md). The vault note at ``note_path``
    holds the content; this row is the index the Library console queries.

    ``status`` is unread | read | archived. ``triaged_at`` is set by the first
    operator action (tag, collection, read, archive), which takes the item off
    the Intake shelf. ``auto_tags`` are the tags enrich chose (shown as
    suggestions to accept or reject); ``check_status`` is the last link check
    (ok | dead | moved | changed).
    """

    __tablename__ = "library_items"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    url: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    source_url: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    site: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    author: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    published: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    lang: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    image: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    note_path: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="unread", index=True)
    collection: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    position: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    tags: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    auto_tags: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_points: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    entities: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    relevance: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    content_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    enrich_status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    enrich_log: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    narration_status: Mapped[str] = mapped_column(String, nullable=False, default="none")
    audio_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    audio_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # ``article`` (a saved web page, audio is its narration), ``audio`` (an
    # uploaded track: music, a podcast; ``audio_path`` is the file itself) or
    # ``book`` (an EPUB or PDF read on the e-reader; text in ``library_parts``).
    kind: Mapped[str] = mapped_column(String, nullable=False, default="article", index=True)
    # Audio items: artist, album, track, mime, original filename. Also holds
    # ``pending_play`` ({device_id, mode}) while a narration waits to be played.
    media_meta: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    # Where playback stopped (seconds), for resume; None when finished/never played.
    play_position_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    played_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    check_status: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    origin: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    saved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    read_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    triaged_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class LibraryPart(_Base):
    """The text of one chapter (or page range) of a ``kind: book`` item.

    It lives here and never in the vault note, so nothing that reads notes can
    pull a whole book into a prompt (docs/LIBRARY.md#books). ``markdown`` is
    empty until the reader has sent it; ``summary_state`` is
    none | wanted | done | failed.
    """

    __tablename__ = "library_parts"

    item_id: Mapped[str] = mapped_column(String, primary_key=True)
    idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    level: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    page_from: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_to: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # Where each page of the part starts in its text (PDF), for "p. 123".
    page_starts: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    chars: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hash: Mapped[str] = mapped_column(String, nullable=False, default="")
    # The hash whose text is in the knowledge index.
    indexed: Mapped[str] = mapped_column(String, nullable=False, default="")
    markdown: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_state: Mapped[str] = mapped_column(String, nullable=False, default="none")
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class LibraryCollection(_Base):
    """A user-ordered shelf in the Library (``position`` orders the rail)."""

    __tablename__ = "library_collections"

    name: Mapped[str] = mapped_column(String, primary_key=True)
    position: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    color: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class LibraryPlaylist(_Base):
    """A playlist: an ordered list of library items, repeats allowed
    (docs/LIBRARY.md#playlists). Database only; no vault note."""

    __tablename__ = "library_playlists"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    color: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    position: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class LibraryPlaylistEntry(_Base):
    """One track's place in a playlist."""

    __tablename__ = "library_playlist_entries"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    playlist_id: Mapped[str] = mapped_column(
        String, ForeignKey("library_playlists.id", ondelete="CASCADE"), nullable=False, index=True
    )
    item_id: Mapped[str] = mapped_column(
        String, ForeignKey("library_items.id", ondelete="CASCADE"), nullable=False, index=True
    )
    position: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    added_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class PlayerQueue(_Base):
    """The one shared play queue (row ``main``, docs/LIBRARY.md#player).

    ``rev`` changes with edits, ``command_seq`` with transport commands the
    holder must obey; position reports change neither. ``clients`` are the
    portals currently listening to the stream."""

    __tablename__ = "player_queue"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    entries: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)  # [{key, item_id}]
    original: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)  # keys before shuffle
    current_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    position_s: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    state: Mapped[str] = mapped_column(String, nullable=False, default="paused")
    shuffle: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    repeat: Mapped[str] = mapped_column(String, nullable=False, default="off")
    holder_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    holder_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    pickup: Mapped[Optional[str]] = mapped_column(String, nullable=True)  # device handed the queue
    clients: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    rev: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    command_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    changed_by: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CoworkerThread(_Base):
    """Movement tracking for one goals thread."""

    __tablename__ = "coworker_threads"

    slug: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="active", index=True)
    last_movement_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_mention_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    open_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CoworkerDecision(_Base):
    """Audit row for an autonomy or notification decision."""

    __tablename__ = "coworker_decisions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    event_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    event_kind: Mapped[str] = mapped_column(String, nullable=False)
    proposed_action: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    policy_decision: Mapped[str] = mapped_column(String, nullable=False)
    outcome: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    agent_run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmSource(_Base):
    """One processed source for the emergence layer (session, note, mail, …)."""

    __tablename__ = "em_sources"
    __table_args__ = (UniqueConstraint("kind", "ref", name="uq_em_sources_kind_ref"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    ref: Mapped[str] = mapped_column(String, nullable=False, index=True)
    occurred_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    pipeline_version: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    run_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="done")
    stats: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmWindow(_Base):
    """One slice of a source with its triage scores (latest run only)."""

    __tablename__ = "em_windows"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    source_id: Mapped[str] = mapped_column(
        String, ForeignKey("em_sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[str] = mapped_column(String, nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    start_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    end_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    content_hash: Mapped[str] = mapped_column(String, nullable=False, index=True)
    triage: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    triage_model: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    embedding: Mapped[Optional[list]] = mapped_column(Vector(1024), nullable=True)


class EmObservation(_Base):
    """One atomic, typed, quoted claim extracted from a window."""

    __tablename__ = "em_observations"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    source_id: Mapped[str] = mapped_column(
        String, ForeignKey("em_sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    window_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("em_windows.id", ondelete="SET NULL"), nullable=True
    )
    run_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    type: Mapped[str] = mapped_column(String, nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    speaker_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    speaker_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    quote_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    start_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fields: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    extractor: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    embedding: Mapped[Optional[list]] = mapped_column(Vector(1024), nullable=True)
    # live | rejected | superseded
    status: Mapped[str] = mapped_column(String, nullable=False, default="live", index=True)
    reject_reason: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmLabel(_Base):
    """A user's verdict on an observation, item or review line (training row)."""

    __tablename__ = "em_labels"
    __table_args__ = (UniqueConstraint("target_kind", "target_id", name="uq_em_labels_target"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    # item | observation | review | window | api | link | subject | pulse
    target_kind: Mapped[str] = mapped_column(String, nullable=False)
    target_id: Mapped[str] = mapped_column(String, nullable=False)
    # accept | reject | edit | missed
    verdict: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # inbox | matrix | note | chat | review | bulk | api
    surface: Mapped[str] = mapped_column(String, nullable=False)
    # Observation type (decision, commitment, question, …).
    type: Mapped[str] = mapped_column(String, nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_ref: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    start_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    observation_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    item_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    extractor: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    features: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    before: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    after: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    embedding: Mapped[Optional[list]] = mapped_column(Vector(1024), nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmSubject(_Base):
    """A long-lived subject: thread, question, decision, commitment, …"""

    __tablename__ = "em_subjects"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    # thread | question | decision | commitment | prediction | hypothesis
    kind: Mapped[str] = mapped_column(String, nullable=False, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    slug: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # goal | emergent | user | extracted | dream
    origin: Mapped[str] = mapped_column(String, nullable=False)
    # proposed | active | open | done | dismissed | expired | resolved
    status: Mapped[str] = mapped_column(String, nullable=False, index=True)
    state_md: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    fields: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    momentum: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source_ref: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    parent_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    last_evidence_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    state_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    review_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    note_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    centroid: Mapped[Optional[list]] = mapped_column(Vector(1024), nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmLink(_Base):
    """An observation attached to a subject with a role."""

    __tablename__ = "em_links"
    __table_args__ = (
        UniqueConstraint("observation_id", "subject_id", name="uq_em_links_obs_subject"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    observation_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    subject_id: Mapped[str] = mapped_column(
        String, ForeignKey("em_subjects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # mentions | evidence_for | evidence_against | updates | resolves | contradicts | origin
    role: Mapped[str] = mapped_column(String, nullable=False)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # embedding | model | directed | cluster | user | ledger
    linked_by: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # One line on why the observation bears on the subject (migration 0048).
    why: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class EmSubjectEvent(_Base):
    """Append-only history of a subject."""

    __tablename__ = "em_subject_events"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    subject_id: Mapped[str] = mapped_column(
        String, ForeignKey("em_subjects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    diff: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    cause_observation_ids: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)


class EmProvocation(_Base):
    """A surfaced change in a subject, phrased as a question to the user."""

    __tablename__ = "em_provocations"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    short_id: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    day: Mapped[str] = mapped_column(String, nullable=False, index=True)
    subject_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    features: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    fingerprint: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # candidate | shown | skipped
    status: Mapped[str] = mapped_column(String, nullable=False, default="candidate", index=True)
    shown_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # useful | wrong | not_now
    verdict: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    verdict_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


def get_session_analysis(session_id: str, dsn: str) -> Optional[SessionAnalysis]:
    """Return the most recent SessionAnalysis row for *session_id*, or None."""
    from sqlalchemy import select

    with Session(get_engine(dsn)) as db:
        row = db.scalars(
            select(SessionAnalysis)
            .where(SessionAnalysis.session_id == session_id)
            .order_by(SessionAnalysis.analyzed_at.desc())
            .limit(1)
        ).first()
        if row is None:
            return None
        db.expunge(row)
        from sqlalchemy.orm import make_transient

        make_transient(row)
        return row


def save_session_analysis(
    session_id: Optional[str],
    source: str,
    model: str,
    title: Optional[str],
    summary: Optional[str],
    key_topics: Optional[str],
    speaker_highlights: Optional[str],
    sentiment: Optional[str],
    sentiment_tags: Optional[List[str]],
    tags: Optional[List[str]],
    dsn: str,
) -> str:
    """Insert a new row into ``session_analysis`` and return its UUID."""
    row_id = str(uuid.uuid4())
    row = SessionAnalysis(
        id=row_id,
        session_id=session_id,
        source=source,
        model=model,
        title=title,
        summary=summary,
        key_topics=key_topics,
        speaker_highlights=speaker_highlights,
        sentiment=sentiment,
        sentiment_tags=sentiment_tags,
        tags=tags,
        analyzed_at=datetime.now(timezone.utc),
    )
    with _get_session(dsn) as db:
        db.add(row)
    return row_id


def save_graph_triples(
    session_id: str,
    triples: List[Tuple[str, str, str]],
    model: str,
    dsn: str,
) -> int:
    """Delete existing triples for *session_id* and bulk-insert new ones.

    Returns the number of triples inserted.
    """
    from sqlalchemy import delete

    now = datetime.now(timezone.utc)
    rows = [
        GraphTriple(
            id=str(uuid.uuid4()),
            session_id=session_id,
            subject=s,
            relation=r,
            object=o,
            model=model,
            extracted_at=now,
        )
        for s, r, o in triples
    ]
    with _get_session(dsn) as db:
        db.execute(delete(GraphTriple).where(GraphTriple.session_id == session_id))
        db.add_all(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# AgentRun helpers
# ---------------------------------------------------------------------------


def create_agent_run(
    dsn: str,
    *,
    message_id: Optional[str] = None,
    source: str = "queue",
    schedule_id: Optional[str] = None,
    scheduled_fire_id: Optional[str] = None,
    command: str,
    prompt: Optional[str] = None,
    session_id: Optional[str] = None,
    model: str,
    parent_run_id: Optional[str] = None,
    depth: int = 0,
    event_id: Optional[str] = None,
) -> str:
    """Insert a new ``agent_runs`` row with status ``pending``. Returns the UUID."""
    row_id = str(uuid.uuid4())
    row = AgentRun(
        id=row_id,
        message_id=message_id,
        source=source,
        schedule_id=schedule_id,
        scheduled_fire_id=scheduled_fire_id,
        command=command,
        prompt=prompt,
        session_id=session_id,
        model=model,
        status="pending",
        created_at=datetime.now(timezone.utc),
        parent_run_id=parent_run_id,
        depth=depth,
        event_id=event_id,
    )
    with _get_session(dsn) as db:
        db.add(row)
    return row_id


def update_agent_run(
    dsn: str,
    run_id: str,
    status: str,
    *,
    response: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    """Update an ``agent_runs`` row's status and optional response/error."""
    now = datetime.now(timezone.utc)
    with _get_session(dsn) as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            return
        row.status = status
        if status == "running":
            row.started_at = now
        if status in ("completed", "failed"):
            row.completed_at = now
        if response is not None:
            row.response = response
        if error is not None:
            row.error = error


# ---------------------------------------------------------------------------
# Vault task helpers
# ---------------------------------------------------------------------------


def upsert_vault_task(
    dsn: str,
    *,
    task_id: str,
    key: str,
    instruction_hash: str,
    conversation_id: str,
    instruction_text: Optional[str] = None,
    note_path: Optional[str] = None,
    etag: Optional[str] = None,
    via: str = "vault",
    status: str = "queued",
    kind: str = "ask",
    payload: Optional[dict] = None,
) -> str:
    """Insert or refresh a task for *key* + *instruction_hash*."""
    now = datetime.now(timezone.utc)
    with _get_session(dsn) as db:
        by_hash = (
            db.query(VaultTask).filter_by(key=key, instruction_hash=instruction_hash).one_or_none()
        )
        if by_hash is not None:
            return by_hash.id

        open_queued = (
            db.query(VaultTask)
            .filter_by(key=key, status="queued")
            .order_by(VaultTask.created_at.desc())
            .first()
        )
        if open_queued is not None:
            open_queued.instruction_hash = instruction_hash
            open_queued.instruction_text = instruction_text
            open_queued.note_path = note_path
            open_queued.etag = etag
            open_queued.conversation_id = conversation_id
            open_queued.updated_at = now
            return open_queued.id

        effective_id = task_id
        if db.get(VaultTask, effective_id) is not None:
            effective_id = str(uuid.uuid4())

        row = VaultTask(
            id=effective_id,
            key=key,
            instruction_hash=instruction_hash,
            status=status,
            conversation_id=conversation_id,
            instruction_text=instruction_text,
            note_path=note_path,
            etag=etag,
            via=via,
            kind=kind,
            payload=payload,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
    return effective_id


def get_vault_task(dsn: str, task_id: str) -> Optional[VaultTask]:
    """Return a detached vault task row or None."""
    with Session(get_engine(dsn)) as db:
        row = db.get(VaultTask, task_id)
        if row is None:
            return None
        db.expunge(row)
        from sqlalchemy.orm import make_transient

        make_transient(row)
        return row


def get_vault_task_by_key(dsn: str, key: str) -> Optional[VaultTask]:
    """Return the vault task row for *key*, or None."""
    with Session(get_engine(dsn)) as db:
        row = db.query(VaultTask).filter_by(key=normalize_vault_key(key)).one_or_none()
        if row is None:
            return None
        db.expunge(row)
        from sqlalchemy.orm import make_transient

        make_transient(row)
        return row


def list_vault_tasks(
    dsn: str,
    *,
    status: Optional[str] = None,
    statuses: Optional[List[str]] = None,
    conversation_id: Optional[str] = None,
    newest_first: bool = False,
    limit: int = 50,
) -> List[VaultTask]:
    """List vault task rows, optionally filtered."""
    with Session(get_engine(dsn)) as db:
        q = db.query(VaultTask)
        if status:
            q = q.filter(VaultTask.status == status)
        if statuses:
            q = q.filter(VaultTask.status.in_(statuses))
        if conversation_id:
            q = q.filter(VaultTask.conversation_id == conversation_id)
        order = VaultTask.created_at.desc() if newest_first else VaultTask.created_at.asc()
        rows = q.order_by(order).limit(limit).all()
        out: List[VaultTask] = []
        from sqlalchemy.orm import make_transient

        for row in rows:
            db.expunge(row)
            make_transient(row)
            out.append(row)
        return out


def update_vault_task(
    dsn: str,
    task_id: str,
    *,
    status: Optional[str] = None,
    agent_run_id: Optional[str] = None,
    matrix_notify_id: Optional[str] = None,
    error_code: Optional[str] = None,
    indexed_at: Optional[datetime] = None,
    etag: Optional[str] = None,
    result_text: Optional[str] = None,
    payload: Optional[dict] = None,
) -> None:
    """Patch mutable fields on a vault task."""
    now = datetime.now(timezone.utc)
    with _get_session(dsn) as db:
        row = db.get(VaultTask, task_id)
        if row is None:
            return
        if status is not None:
            row.status = status
        if agent_run_id is not None:
            row.agent_run_id = agent_run_id
        if matrix_notify_id is not None:
            row.matrix_notify_id = matrix_notify_id
        if error_code is not None:
            row.error_code = error_code
        if indexed_at is not None:
            row.indexed_at = indexed_at
        if etag is not None:
            row.etag = etag
        if result_text is not None:
            row.result_text = result_text
        if payload is not None:
            row.payload = payload
        row.updated_at = now


def claim_vault_task(dsn: str, task_id: str) -> bool:
    """Atomically move ``queued`` → ``claimed``. Returns False if not claimable."""
    now = datetime.now(timezone.utc)
    with _get_session(dsn) as db:
        row = db.get(VaultTask, task_id)
        if row is None or row.status != "queued":
            return False
        row.status = "claimed"
        row.updated_at = now
        return True


def delete_vault_task(dsn: str, task_id: str) -> bool:
    """Delete one vault task row. Returns True if a row was removed."""
    with _get_session(dsn) as db:
        row = db.get(VaultTask, task_id)
        if row is None:
            return False
        db.delete(row)
        return True


# ---------------------------------------------------------------------------
# API IP blacklist helpers
# ---------------------------------------------------------------------------


def _blacklist_active(row: ApiIpBlacklist, now: datetime) -> bool:
    if row.expires_at is None:
        return True
    expires = row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires > now


def is_ip_blacklisted(dsn: str, ip: str) -> bool:
    """Return True if *ip* has an active blacklist row."""
    now = datetime.now(timezone.utc)
    with Session(get_engine(dsn)) as db:
        row = db.get(ApiIpBlacklist, ip)
        if row is None:
            return False
        if not _blacklist_active(row, now):
            db.delete(row)
            db.commit()
            return False
        return True


def add_ip_blacklist(
    dsn: str,
    ip: str,
    *,
    reason: str,
    ttl_seconds: Optional[int] = None,
    hit_count: int = 0,
) -> ApiIpBlacklist:
    """Insert or refresh a blacklist entry. Returns a detached row."""
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=ttl_seconds) if ttl_seconds else None
    with _get_session(dsn) as db:
        row = db.get(ApiIpBlacklist, ip)
        if row is None:
            row = ApiIpBlacklist(
                ip=ip,
                reason=reason,
                created_at=now,
                expires_at=expires,
                hit_count=hit_count,
            )
            db.add(row)
        else:
            row.reason = reason
            row.expires_at = expires
            if hit_count:
                row.hit_count = hit_count
        db.flush()
        db.expunge(row)
        from sqlalchemy.orm import make_transient

        make_transient(row)
        return row


def remove_ip_blacklist(dsn: str, ip: str) -> bool:
    """Delete a blacklist row. Returns True if a row was removed."""
    with _get_session(dsn) as db:
        row = db.get(ApiIpBlacklist, ip)
        if row is None:
            return False
        db.delete(row)
        return True


def list_ip_blacklist(dsn: str, *, include_expired: bool = False) -> List[ApiIpBlacklist]:
    """Return blacklist rows, optionally including expired ones."""
    now = datetime.now(timezone.utc)
    with Session(get_engine(dsn)) as db:
        rows = db.query(ApiIpBlacklist).order_by(ApiIpBlacklist.created_at.desc()).all()
        out: List[ApiIpBlacklist] = []
        from sqlalchemy.orm import make_transient

        for row in rows:
            active = _blacklist_active(row, now)
            if not active and not include_expired:
                continue
            db.expunge(row)
            make_transient(row)
            out.append(row)
        return out


def clear_ip_blacklist(dsn: str) -> int:
    """Delete every blacklist row. Returns the number removed."""
    with _get_session(dsn) as db:
        rows = db.query(ApiIpBlacklist).all()
        count = len(rows)
        for row in rows:
            db.delete(row)
        return count


class BackupRun(_Base):
    """One backup attempt (docs/BACKUP.md): CLI, cron loop or portal button."""

    __tablename__ = "backup_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    trigger: Mapped[str] = mapped_column(String, nullable=False)  # cli | cron | portal
    # running | ok | failed
    status: Mapped[str] = mapped_column(String, nullable=False, default="running", index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    remote_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    size_bytes: Mapped[Optional[int]] = mapped_column(sa_BigInteger, nullable=True)
    sections: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    warnings: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
