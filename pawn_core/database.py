"""Shared PostgreSQL ORM models and session factory for the pawn suite.

All packages (pawn_diarize, pawn_agent, pawn_server) share a single
``Base`` and the table definitions here.  Package-specific models
(e.g. ``Embedding`` in pawn_diarize, ``AgentRun`` in pawn_agent) are
defined in their respective modules and inherit from this ``Base``.

Shared tables
-------------
transcription_segments
    One diarized+transcribed segment per row.
speaker_names
    Human-readable names assigned to pyannote speaker labels.
session_analysis
    Structured analysis results (title, summary, topics, sentiment, tags).
graph_triples
    Knowledge-graph triples extracted from session transcripts.
vault_notes
    Mapping from diarization session_id to vault object key + content hash.
session_captures
    Notes and screenshots attached to a diarization session, keyed by item id.
speakers
    Curated people registry used for speaker identification.
speaker_enrollments
    Manually approved voiceprints for each speaker (never auto-written).
session_speaker_map
    Per-session mapping from local SPEAKER_XX labels to gallery people.
session_meta
    User-owned session metadata: display title and trash state.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# ──────────────────────────────────────────────────────────────────────────────
# Shared declarative base
# ──────────────────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Single declarative base for the entire pawn suite."""


# ──────────────────────────────────────────────────────────────────────────────
# Shared ORM models
# ──────────────────────────────────────────────────────────────────────────────


class TranscriptionSegment(Base):
    """One diarized+transcribed segment stored for a session."""

    __tablename__ = "transcription_segments"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    audio_file: Mapped[str] = mapped_column(String, nullable=False)
    original_speaker_label: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    words: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, default=lambda: datetime.now(timezone.utc)
    )


class SpeakerName(Base):
    """Human-readable name assigned to a speaker in a specific audio file."""

    __tablename__ = "speaker_names"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    audio_file: Mapped[str] = mapped_column(String, nullable=False)
    local_speaker_label: Mapped[str] = mapped_column(String, nullable=False)
    speaker_name: Mapped[str] = mapped_column(String, nullable=False)
    labeled_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class SessionAnalysis(Base):
    """Persisted analysis result for a transcription session or file."""

    __tablename__ = "session_analysis"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_topics: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    speaker_highlights: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sentiment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sentiment_tags: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    tags: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    analyzed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, default=lambda: datetime.now(timezone.utc)
    )


class GraphTriple(Base):
    """A knowledge-graph triple extracted from a session transcript."""

    __tablename__ = "graph_triples"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    relation: Mapped[str] = mapped_column(Text, nullable=False)
    object: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    extracted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, default=lambda: datetime.now(timezone.utc)
    )


class VaultNote(Base):
    """Stable vault object mapping for a diarization session transcript."""

    __tablename__ = "vault_notes"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    key: Mapped[str] = mapped_column(String, nullable=False)
    content_hash: Mapped[str] = mapped_column(String, nullable=False, default="")
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True, default=lambda: datetime.now(timezone.utc)
    )


class SessionCapture(Base):
    """One recorder note or screenshot for a diarization session.

    ``(session_id, item_id)`` is the identity. A retried queue message inserts
    nothing when that pair already exists. ``at`` is stored in UTC;
    ``at_offset_minutes`` keeps the clock offset the recorder sent so the vault
    line can still show 22:10 instead of the UTC equivalent. ``received_at`` and
    ``chunk_audio_start`` are the accept-time snapshot used to place the item
    on the transcript timeline, and they are not updated on conflict.
    """

    __tablename__ = "session_captures"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    item_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    at_offset_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    s3_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    region: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    vault_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    audio_offset_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    chunk_audio_start: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SessionMeta(Base):
    """User-owned metadata for one diarization session.

    ``title`` overrides the analysis title (``None`` = use the automatic one).
    ``deleted_at`` set means the session is in the trash: hidden from lists
    and search until it is restored or purged after ``purge_after``.
    ``trash_state`` records what trashing changed (``muted_by_trash``) so a
    restore undoes only that.
    """

    __tablename__ = "session_meta"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    purge_after: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    trash_state: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=lambda: datetime.now(timezone.utc),
    )


class Speaker(Base):
    """A curated person in the Speakers gallery.

    Runtime diarization never creates these rows.  Humans (or the agent, after
    an explicit user confirmation) enroll people via ``pawn-diarize speakers``.
    """

    __tablename__ = "speakers"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    display_name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    aliases: Mapped[Any] = mapped_column(JSONB, nullable=False, default=list)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=lambda: datetime.now(timezone.utc),
    )


class SpeakerEnrollment(Base):
    """One manually approved voiceprint for a gallery speaker.

    Store a small set of high-quality enrollments (roughly 3–5) rather than
    dumping every diarization turn.  ``embedding`` is a JSON list of floats
    (L2-normalised) so model dimension changes do not require a schema rewrite.
    """

    __tablename__ = "speaker_enrollments"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    speaker_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("speakers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    embedding: Mapped[Any] = mapped_column(JSONB, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String, nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    source_session_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source_audio_file: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    start_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    end_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    quality_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=lambda: datetime.now(timezone.utc),
    )


class SessionSpeakerMap(Base):
    """Maps a local diarization label in one session to a gallery speaker.

    ``match_method`` is one of ``gallery`` (auto from enrollments), ``manual``
    (session-relabel / enroll), ``prior`` (carried from session_state), or
    ``ignore`` (noise / skip — does not count toward needs-training).
    """

    __tablename__ = "session_speaker_map"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    local_label: Mapped[str] = mapped_column(String, primary_key=True)
    speaker_id: Mapped[Optional[str]] = mapped_column(
        String,
        ForeignKey("speakers.id", ondelete="SET NULL"),
        nullable=True,
    )
    display_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    match_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    match_method: Mapped[str] = mapped_column(String, nullable=False, default="manual")
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=lambda: datetime.now(timezone.utc),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Session factory helpers
# ──────────────────────────────────────────────────────────────────────────────


_engines: dict[str, Engine] = {}
_engines_lock = threading.Lock()


def get_engine(dsn: str) -> Engine:
    """Return a process-wide cached :class:`Engine` for *dsn*.

    Creating a new engine on every call leaks connection pools (each orphaned
    engine keeps idle pooled connections until GC, which may never reclaim them
    while the process lives). Long-running ``pawn-server`` workers (scheduler,
    agent runner, queue) must reuse one engine per DSN.
    """
    with _engines_lock:
        engine = _engines.get(dsn)
        if engine is None:
            engine = create_engine(dsn, pool_pre_ping=True)
            _engines[dsn] = engine
        return engine


def dispose_engines() -> None:
    """Dispose and clear all cached engines (tests / process shutdown)."""
    with _engines_lock:
        engines = list(_engines.values())
        _engines.clear()
    for engine in engines:
        engine.dispose()


def make_db_session(dsn: str) -> Session:
    """Return a new :class:`Session` bound to the shared engine for *dsn*.

    Caller must ``close()`` the session (or use it as a context manager).
    """
    return sessionmaker(bind=get_engine(dsn))()


@contextmanager
def _get_session(dsn: str) -> Generator[Session, None, None]:
    """Context manager that yields a committed-or-rolled-back :class:`Session`."""
    with Session(get_engine(dsn)) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
