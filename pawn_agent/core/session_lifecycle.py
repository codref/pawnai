"""Session lifecycle: user title, trash (soft delete), restore and purge.

A diarization session is identified by its ``session_id`` across many tables,
the vault and S3. This module owns the user-facing operations on it:

* **Rename** (:func:`set_title`) stores a display title in ``session_meta``.
  The id never changes; ``None`` / empty goes back to the analysis title.
* **Trash** (:func:`trash_session`) sets ``deleted_at`` and ``purge_after``
  (``sessions.trash_days``). The session disappears from every list built on
  ``list_session_candidates_impl`` (Sessions tab, search, planner, agent
  ``sessions_list``) and its items/observations leave the inbox, boards and
  night jobs through a source mute (``coworker/mute.py``) unless the user had
  already muted it.
* **Restore** (:func:`restore_session`) undoes exactly what trash changed.
* **Purge** (:func:`purge_session`) deletes the session for good: transcript
  segments, analyses, state, captures, graph triples, speaker map, vault note
  mapping, coworker items (and their notes), emergence sources with their
  windows/observations/links, knowledge chunks, the vault transcript note,
  screenshot files and the session's S3 audio (objects no other session
  references). :func:`purge_expired` runs from ``run_session_trash_loop`` in
  ``pawn-server serve``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session as OrmSession

from pawn_core.database import (
    GraphTriple,
    SessionAnalysis,
    SessionCapture,
    SessionMeta,
    SessionSpeakerMap,
    TranscriptionSegment,
    VaultNote,
    get_engine,
)

logger = logging.getLogger(__name__)

SOURCE_KIND = "session"
TITLE_MAX = 200


class SessionLifecycleError(ValueError):
    """Domain error with an HTTP-ish status code."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── helpers ──────────────────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: Optional[datetime]) -> Optional[datetime]:
    """Aware UTC datetime (naive values are taken as UTC)."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    dt = _utc(value)
    return dt.isoformat() if dt is not None else None


def _clean_id(session_id: str) -> str:
    sid = (session_id or "").strip()
    if not sid:
        raise SessionLifecycleError("session id must not be empty")
    return sid


def trash_days(cfg: Any) -> int:
    sessions = getattr(cfg, "sessions", None)
    try:
        return max(0, int(getattr(sessions, "trash_days", 30)))
    except (TypeError, ValueError):
        return 30


def _meta_dict(row: Optional[SessionMeta]) -> dict[str, Any]:
    if row is None:
        return {"title": None, "deleted_at": None, "purge_after": None}
    return {
        "title": row.title or None,
        "deleted_at": _iso(row.deleted_at),
        "purge_after": _iso(row.purge_after),
    }


def session_exists(dsn: str, session_id: str) -> bool:
    """True when any transcript, state or analysis row carries *session_id*."""
    from pawn_diarize.core.database import SessionState  # noqa: PLC0415

    with OrmSession(get_engine(dsn)) as db:
        if db.scalar(
            select(TranscriptionSegment.id)
            .where(TranscriptionSegment.session_id == session_id)
            .limit(1)
        ):
            return True
        if db.get(SessionState, session_id) is not None:
            return True
        return (
            db.scalar(
                select(SessionAnalysis.id).where(SessionAnalysis.session_id == session_id).limit(1)
            )
            is not None
        )


def meta_for(dsn: str, session_ids: list[str]) -> dict[str, dict[str, Any]]:
    """session_id → ``{title, deleted_at, purge_after}`` (best effort)."""
    ids = [s for s in session_ids if s]
    if not ids:
        return {}
    try:
        with OrmSession(get_engine(dsn)) as db:
            rows = db.scalars(select(SessionMeta).where(SessionMeta.session_id.in_(ids))).all()
            return {str(r.session_id): _meta_dict(r) for r in rows}
    except Exception as exc:  # noqa: BLE001 - table missing before migration 0052
        logger.debug("session_meta lookup failed: %s", exc)
        return {}


def trashed_ids(dsn: str) -> set[str]:
    """Ids of sessions in the trash (empty before migration 0052)."""
    try:
        with OrmSession(get_engine(dsn)) as db:
            return set(
                db.scalars(
                    select(SessionMeta.session_id).where(SessionMeta.deleted_at.is_not(None))
                ).all()
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("session trash lookup failed: %s", exc)
        return set()


def is_trashed(dsn: str, session_id: str) -> bool:
    return bool(meta_for(dsn, [session_id]).get(session_id, {}).get("deleted_at"))


# ── rename ───────────────────────────────────────────────────────────────────


def set_title(dsn: str, session_id: str, title: Optional[str]) -> dict[str, Any]:
    """Set (or clear with ``None`` / blank) the user title of a session."""
    sid = _clean_id(session_id)
    text = " ".join(str(title or "").split())
    if len(text) > TITLE_MAX:
        raise SessionLifecycleError(f"title must be at most {TITLE_MAX} characters")
    if not session_exists(dsn, sid):
        raise SessionLifecycleError(f"Unknown session: {sid}", status_code=404)
    with OrmSession(get_engine(dsn)) as db:
        row = db.get(SessionMeta, sid)
        if row is None:
            row = SessionMeta(session_id=sid)
            db.add(row)
        row.title = text or None
        row.updated_at = _now()
        db.commit()
        out = _meta_dict(row)
    out["session_id"] = sid
    return out


# ── trash / restore ──────────────────────────────────────────────────────────


def trash_session(cfg: Any, session_id: str, *, store: Any = None) -> dict[str, Any]:
    """Move one session to the trash. Idempotent (keeps the first dates)."""
    sid = _clean_id(session_id)
    dsn = cfg.db_dsn
    if not session_exists(dsn, sid):
        raise SessionLifecycleError(f"Unknown session: {sid}", status_code=404)
    with OrmSession(get_engine(dsn)) as db:
        row = db.get(SessionMeta, sid)
        if row is not None and row.deleted_at is not None:
            out = _meta_dict(row)
            out["session_id"] = sid
            return out

    muted_by_trash = False
    try:
        from pawn_agent.core.coworker.mute import is_muted, mute_source  # noqa: PLC0415

        if not is_muted(dsn, SOURCE_KIND, sid):
            mute_source(cfg, SOURCE_KIND, sid, reason="trash", store=store)
            muted_by_trash = True
    except Exception as exc:  # noqa: BLE001 - coworker tables optional
        logger.warning("trash %s: source mute failed: %s", sid, exc)

    now = _now()
    with OrmSession(get_engine(dsn)) as db:
        row = db.get(SessionMeta, sid)
        if row is None:
            row = SessionMeta(session_id=sid)
            db.add(row)
        row.deleted_at = now
        row.purge_after = now + timedelta(days=trash_days(cfg))
        row.trash_state = {"muted_by_trash": muted_by_trash}
        row.updated_at = now
        db.commit()
        out = _meta_dict(row)
    out["session_id"] = sid
    try:
        from pawn_server.core import shares  # noqa: PLC0415

        shares.revoke_source(cfg, "session", sid, reason="trash")
    except ImportError:  # server package absent
        pass
    logger.info("session %s moved to trash (purge after %s)", sid, out["purge_after"])
    return out


def trash_sessions(cfg: Any, session_ids: list[str], *, store: Any = None) -> dict[str, Any]:
    """Trash several sessions; unknown ids are reported, not fatal."""
    trashed: list[str] = []
    errors: dict[str, str] = {}
    for raw in session_ids:
        sid = str(raw or "").strip()
        if not sid or sid in trashed:
            continue
        try:
            trash_session(cfg, sid, store=store)
            trashed.append(sid)
        except SessionLifecycleError as exc:
            errors[sid] = str(exc)
    return {"trashed": trashed, "errors": errors}


def restore_session(cfg: Any, session_id: str, *, store: Any = None) -> dict[str, Any]:
    """Take a session out of the trash and undo the mute trash added."""
    sid = _clean_id(session_id)
    dsn = cfg.db_dsn
    with OrmSession(get_engine(dsn)) as db:
        row = db.get(SessionMeta, sid)
        if row is None or row.deleted_at is None:
            raise SessionLifecycleError(f"Session {sid} is not in the trash", status_code=404)
        state = dict(row.trash_state or {})
        row.deleted_at = None
        row.purge_after = None
        row.trash_state = None
        row.updated_at = _now()
        db.commit()
        out = _meta_dict(row)
    if state.get("muted_by_trash"):
        try:
            from pawn_agent.core.coworker.mute import unmute_source  # noqa: PLC0415

            unmute_source(cfg, SOURCE_KIND, sid, store=store)
        except Exception as exc:  # noqa: BLE001
            logger.warning("restore %s: unmute failed: %s", sid, exc)
    out["session_id"] = sid
    logger.info("session %s restored from trash", sid)
    return out


def list_trash(cfg: Any) -> list[dict[str, Any]]:
    """Trashed sessions, most recently deleted first."""
    dsn = cfg.db_dsn
    now = _now()
    with OrmSession(get_engine(dsn)) as db:
        rows = db.scalars(
            select(SessionMeta)
            .where(SessionMeta.deleted_at.is_not(None))
            .order_by(SessionMeta.deleted_at.desc())
        ).all()
        metas = [(str(r.session_id), _meta_dict(r)) for r in rows]
        ids = [sid for sid, _ in metas]
        stats: dict[str, Any] = {}
        titles: dict[str, str] = {}
        if ids:
            for sid, count, first, last, created in db.execute(
                select(
                    TranscriptionSegment.session_id,
                    func.count(TranscriptionSegment.id),
                    func.min(TranscriptionSegment.start_time),
                    func.max(TranscriptionSegment.end_time),
                    func.min(TranscriptionSegment.created_at),
                )
                .where(TranscriptionSegment.session_id.in_(ids))
                .group_by(TranscriptionSegment.session_id)
            ).all():
                stats[str(sid)] = (int(count or 0), float((last or 0.0) - (first or 0.0)), created)
            for sid, title in db.execute(
                select(SessionAnalysis.session_id, SessionAnalysis.title)
                .where(SessionAnalysis.session_id.in_(ids))
                .order_by(SessionAnalysis.session_id, SessionAnalysis.analyzed_at.desc())
            ).all():
                if sid and title and str(sid) not in titles:
                    titles[str(sid)] = str(title)
    out: list[dict[str, Any]] = []
    for sid, meta in metas:
        segs, duration, created = stats.get(sid, (0, 0.0, None))
        purge_after = meta.get("purge_after")
        days_left = None
        if purge_after:
            delta = datetime.fromisoformat(purge_after) - now
            days_left = max(0, delta.days + (1 if delta.seconds else 0))
        out.append(
            {
                "session_id": sid,
                "title": meta.get("title") or titles.get(sid) or sid,
                "title_user": bool(meta.get("title")),
                "deleted_at": meta.get("deleted_at"),
                "purge_after": purge_after,
                "days_left": days_left,
                "segments": segs,
                "duration_seconds": duration,
                "created_at": _iso(created),
            }
        )
    return out


# ── purge ────────────────────────────────────────────────────────────────────


def _vault_store(cfg: Any) -> Any:
    try:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        return vault_store_from_config(cfg)
    except Exception as exc:  # noqa: BLE001
        logger.debug("purge: no vault store: %s", exc)
        return None


def _audio_client(cfg: Any) -> Any:
    try:
        s3 = getattr(cfg, "s3", None)
        if s3 is None:
            return None
        data = s3.model_dump() if hasattr(s3, "model_dump") else dict(s3)
        from pawn_diarize.core.s3 import S3Client  # noqa: PLC0415

        return S3Client.from_dict(data)
    except Exception as exc:  # noqa: BLE001
        logger.debug("purge: no audio S3 client: %s", exc)
        return None


def _exclusive_audio(db: Any, session_id: str) -> list[str]:
    """``s3://`` audio of *session_id* that no other session references."""
    from pawn_diarize.core.database import SessionState  # noqa: PLC0415

    paths: list[str] = []
    for (path,) in db.execute(
        select(TranscriptionSegment.audio_file)
        .where(TranscriptionSegment.session_id == session_id)
        .where(TranscriptionSegment.audio_file.is_not(None))
        .distinct()
    ).all():
        if path and path not in paths:
            paths.append(str(path))
    state = db.get(SessionState, session_id)
    for path in (state.processed_files if state and state.processed_files else []) or []:
        if path and str(path) not in paths:
            paths.append(str(path))
    out: list[str] = []
    for path in paths:
        if not path.startswith("s3://"):
            continue
        shared = db.scalar(
            select(TranscriptionSegment.id)
            .where(TranscriptionSegment.audio_file == path)
            .where(TranscriptionSegment.session_id != session_id)
            .limit(1)
        )
        if shared is None:
            try:
                shared = db.scalar(
                    select(SessionState.session_id)
                    .where(SessionState.session_id != session_id)
                    .where(SessionState.processed_files.contains([path]))
                    .limit(1)
                )
            except Exception:  # noqa: BLE001 - non-JSONB backends
                shared = None
        if shared is None:
            out.append(path)
    return out


def _delete_count(db: Any, stmt: Any) -> int:
    return int(getattr(db.execute(stmt), "rowcount", 0) or 0)


def purge_session(
    cfg: Any,
    session_id: str,
    *,
    store: Any = None,
    audio_client: Any = None,
    files: bool = True,
) -> dict[str, Any]:
    """Delete everything Pawn holds for *session_id*. Idempotent.

    DB rows go in one transaction; vault notes and S3 objects are deleted
    afterwards, best effort (failures are logged and counted in ``errors``).
    *files* = False keeps the vault note and audio (DB only).
    """
    from pawn_agent.utils.db import (  # noqa: PLC0415
        CoworkerItem,
        CoworkerItemEffect,
        CoworkerSourceMute,
        EmLink,
        EmObservation,
        EmSource,
        EmWindow,
    )
    from pawn_diarize.core.database import SessionState  # noqa: PLC0415

    sid = _clean_id(session_id)
    dsn = cfg.db_dsn
    counts: dict[str, int] = {}
    vault_keys: list[str] = []
    s3_uris: list[str] = []
    item_ids: list[str] = []

    with OrmSession(get_engine(dsn)) as db:
        # 1. external targets, collected before their rows disappear
        note = db.get(VaultNote, sid)
        if note is not None and note.key:
            vault_keys.append(str(note.key))
        for key, uri in db.execute(
            select(SessionCapture.vault_key, SessionCapture.s3_uri).where(
                SessionCapture.session_id == sid
            )
        ).all():
            if key:
                vault_keys.append(str(key))
            if uri and str(uri).startswith("s3://"):
                s3_uris.append(str(uri))
        s3_uris.extend(_exclusive_audio(db, sid))

        # 2. coworker items + emergence for this source
        try:
            items = db.execute(
                select(CoworkerItem.id, CoworkerItem.note_key).where(
                    CoworkerItem.source_kind == SOURCE_KIND, CoworkerItem.source_ref == sid
                )
            ).all()
            item_ids = [str(r[0]) for r in items]
            vault_keys.extend(str(r[1]) for r in items if r[1])
            if item_ids:
                _delete_count(
                    db, delete(CoworkerItemEffect).where(CoworkerItemEffect.item_id.in_(item_ids))
                )
                counts["items"] = _delete_count(
                    db, delete(CoworkerItem).where(CoworkerItem.id.in_(item_ids))
                )
            src_ids = list(
                db.scalars(
                    select(EmSource.id).where(EmSource.kind == SOURCE_KIND, EmSource.ref == sid)
                ).all()
            )
            if src_ids:
                obs_ids = list(
                    db.scalars(
                        select(EmObservation.id).where(EmObservation.source_id.in_(src_ids))
                    ).all()
                )
                if obs_ids:
                    _delete_count(db, delete(EmLink).where(EmLink.observation_id.in_(obs_ids)))
                counts["observations"] = _delete_count(
                    db, delete(EmObservation).where(EmObservation.source_id.in_(src_ids))
                )
                _delete_count(db, delete(EmWindow).where(EmWindow.source_id.in_(src_ids)))
                counts["em_sources"] = _delete_count(
                    db, delete(EmSource).where(EmSource.id.in_(src_ids))
                )
            _delete_count(
                db,
                delete(CoworkerSourceMute).where(
                    CoworkerSourceMute.source_kind == SOURCE_KIND,
                    CoworkerSourceMute.source_ref == sid,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - coworker/emergence tables optional
            logger.warning("purge %s: coworker/emergence cleanup failed: %s", sid, exc)
            db.rollback()
            item_ids = []

        # 3. the session's own rows
        counts["segments"] = _delete_count(
            db, delete(TranscriptionSegment).where(TranscriptionSegment.session_id == sid)
        )
        counts["analyses"] = _delete_count(
            db, delete(SessionAnalysis).where(SessionAnalysis.session_id == sid)
        )
        counts["session_state"] = _delete_count(
            db, delete(SessionState).where(SessionState.session_id == sid)
        )
        counts["graph_triples"] = _delete_count(
            db, delete(GraphTriple).where(GraphTriple.session_id == sid)
        )
        counts["captures"] = _delete_count(
            db, delete(SessionCapture).where(SessionCapture.session_id == sid)
        )
        counts["speaker_map"] = _delete_count(
            db, delete(SessionSpeakerMap).where(SessionSpeakerMap.session_id == sid)
        )
        counts["vault_notes"] = _delete_count(
            db, delete(VaultNote).where(VaultNote.session_id == sid)
        )
        try:
            with db.begin_nested():
                _delete_count(db, delete(SessionMeta).where(SessionMeta.session_id == sid))
        except Exception as exc:  # noqa: BLE001 - table missing before migration 0052
            logger.debug("purge %s: session_meta delete skipped: %s", sid, exc)
        db.commit()

    # 4. knowledge index
    try:
        from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

        for ref in [sid, *vault_keys, *item_ids]:
            delete_source(dsn, ref)
    except Exception as exc:  # noqa: BLE001
        logger.debug("purge %s: knowledge index cleanup skipped: %s", sid, exc)

    try:
        from pawn_server.core.sessions_api import invalidate_session_files  # noqa: PLC0415

        invalidate_session_files(sid)
    except Exception:  # noqa: BLE001
        pass

    # 5. files
    errors: list[str] = []
    removed_notes = 0
    removed_objects = 0
    if files:
        if vault_keys:
            vault = store if store is not None else _vault_store(cfg)
            for key in dict.fromkeys(vault_keys):
                if vault is None:
                    errors.append(f"vault note kept (no vault configured): {key}")
                    continue
                try:
                    vault.delete(key)
                    removed_notes += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"vault note {key}: {exc}")
        if s3_uris:
            client = audio_client if audio_client is not None else _audio_client(cfg)
            from pawn_diarize.core.s3 import parse_s3_uri  # noqa: PLC0415

            for uri in dict.fromkeys(s3_uris):
                if client is None:
                    errors.append(f"object kept (no S3 configured): {uri}")
                    continue
                try:
                    bucket, key = parse_s3_uri(uri, client.bucket)
                    client.delete_object(key, bucket)
                    removed_objects += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"object {uri}: {exc}")
    for err in errors:
        logger.warning("purge %s: %s", sid, err)
    counts["vault_files"] = removed_notes
    counts["s3_objects"] = removed_objects
    logger.info("session %s purged: %s", sid, counts)
    return {"session_id": sid, "deleted": counts, "errors": errors}


def _newest_segment(db: Any, session_id: str) -> Optional[datetime]:
    return _utc(
        db.scalar(
            select(func.max(TranscriptionSegment.created_at)).where(
                TranscriptionSegment.session_id == session_id
            )
        )
    )


def purge_expired(
    cfg: Any,
    *,
    now: Optional[datetime] = None,
    purge: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Purge trashed sessions past ``purge_after``.

    A session that received new segments after it was trashed (the recorder
    kept writing to that id) is restored instead of purged.
    """
    run_purge = purge or purge_session
    moment = _utc(now) or _now()
    purged: list[str] = []
    restored: list[str] = []
    failed: dict[str, str] = {}
    with OrmSession(get_engine(cfg.db_dsn)) as db:
        rows = db.execute(
            select(SessionMeta.session_id, SessionMeta.deleted_at, SessionMeta.purge_after).where(
                SessionMeta.deleted_at.is_not(None)
            )
        ).all()
        due: list[tuple[str, Optional[datetime], bool]] = []
        for sid, deleted_at, purge_after in rows:
            deleted = _utc(deleted_at)
            newest = _newest_segment(db, str(sid))
            fresh = bool(newest and deleted and newest > deleted)
            after = _utc(purge_after)
            if fresh or after is None or after <= moment:
                due.append((str(sid), deleted, fresh))
    for sid, _deleted, fresh in due:
        try:
            if fresh:
                restore_session(cfg, sid)
                restored.append(sid)
                logger.info("session %s got new audio while in the trash: restored", sid)
            else:
                run_purge(cfg, sid)
                purged.append(sid)
        except Exception as exc:  # noqa: BLE001
            failed[sid] = str(exc) or type(exc).__name__
            logger.warning("trash purge of %s failed: %s", sid, exc)
    return {"purged": purged, "restored": restored, "failed": failed}


def empty_trash(cfg: Any, *, store: Any = None) -> dict[str, Any]:
    """Purge every trashed session now."""
    purged: list[str] = []
    failed: dict[str, str] = {}
    for sid in sorted(trashed_ids(cfg.db_dsn)):
        try:
            purge_session(cfg, sid, store=store)
            purged.append(sid)
        except Exception as exc:  # noqa: BLE001
            failed[sid] = str(exc) or type(exc).__name__
    return {"purged": purged, "failed": failed}


async def run_session_trash_loop(cfg: Any) -> None:
    """Purge expired trash forever (``sessions.purge_interval_seconds``)."""
    sessions = getattr(cfg, "sessions", None)
    interval = int(getattr(sessions, "purge_interval_seconds", 3600) or 0)
    if interval <= 0:
        return
    from pawn_agent.core import worker_status  # noqa: PLC0415

    worker_status.started("session_trash", interval_seconds=interval)
    try:
        await asyncio.sleep(30)
        while True:
            try:
                stats = await asyncio.to_thread(purge_expired, cfg)
                if stats["purged"] or stats["restored"] or stats["failed"]:
                    logger.info("session trash pass: %s", stats)
                worker_status.tick("session_trash", last_pass=stats)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - db hiccups retry next pass
                logger.warning("session trash pass failed: %s", exc)
                worker_status.tick("session_trash", error=str(exc) or type(exc).__name__)
            await asyncio.sleep(interval)
    finally:
        worker_status.stopped("session_trash")
