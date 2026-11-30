"""Muting: "this is not important", as opposed to "this is wrong".

Two levels:

* **Item mute** (``mute`` / ``unmute`` triage actions, in ``actions.py``):
  the item leaves the inbox with status ``muted``. It records the
  ``background`` label verdict, which the ranker does not train on, and it
  does not suppress the fingerprint.
* **Source mute** (this module): a whole session or note stops feeding the
  attention layers. Its open items become ``muted``, its live emergence
  observations become ``muted`` (every board, brainmap, route and night query
  reads ``status == "live"`` only), and subjects left with no live evidence
  become ``muted``. Transcripts, People notes and search are untouched.
  Re-extraction of a muted source is skipped. Unmute restores exactly what
  the mute changed (kept in ``coworker_source_mutes.state``).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import func, select

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerSourceMute,
    EmLink,
    EmObservation,
    EmSource,
    EmSubject,
    _get_session,
)

logger = logging.getLogger(__name__)

MUTED = "muted"
# Subjects the user or Goals.md made are never muted by a source.
_KEEP_ORIGINS = ("goal", "user")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _mute_dict(row: CoworkerSourceMute) -> dict[str, Any]:
    state = row.state or {}
    return {
        "source_kind": row.source_kind,
        "source_ref": row.source_ref,
        "reason": row.reason or "",
        "items": len(state.get("items") or []),
        "observations": int(state.get("observations") or 0),
        "subjects": len(state.get("subjects") or {}),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def is_muted(dsn: str, source_kind: str, source_ref: str) -> bool:
    with _get_session(dsn) as db:
        return db.get(CoworkerSourceMute, (source_kind, source_ref)) is not None


def list_muted(dsn: str) -> list[dict[str, Any]]:
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(CoworkerSourceMute).order_by(CoworkerSourceMute.created_at.desc())
        ).all()
        return [_mute_dict(r) for r in rows]


def _source_ids(db: Any, source_kind: str, source_ref: str) -> list[str]:
    return list(
        db.scalars(
            select(EmSource.id).where(EmSource.kind == source_kind, EmSource.ref == source_ref)
        ).all()
    )


def _live_evidence(db: Any, subject_id: str) -> int:
    return int(
        db.scalar(
            select(func.count())
            .select_from(EmLink)
            .join(EmObservation, EmObservation.id == EmLink.observation_id)
            .where(EmLink.subject_id == subject_id, EmObservation.status == "live")
        )
        or 0
    )


def _mute_db(
    dsn: str, source_kind: str, source_ref: str, reason: str
) -> tuple[dict[str, Any], list[str]]:
    """DB half of a source mute. Returns the mute row and the muted item ids."""
    with _get_session(dsn) as db:
        row = db.get(CoworkerSourceMute, (source_kind, source_ref))
        state: dict[str, Any] = dict((row.state if row else None) or {})
        item_ids: list[str] = list(state.get("items") or [])
        subjects: dict[str, str] = dict(state.get("subjects") or {})

        items = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.source_kind == source_kind,
                CoworkerItem.source_ref == source_ref,
                CoworkerItem.status.in_(itemdb.OPEN_STATUSES),
            )
        ).all()
        now = _now()
        newly: list[str] = []
        for it in items:
            it.status = MUTED
            it.updated_at = now
            newly.append(it.id)
        item_ids.extend(i for i in newly if i not in item_ids)

        src_ids = _source_ids(db, source_kind, source_ref)
        obs_ids: list[str] = []
        if src_ids:
            obs = db.scalars(
                select(EmObservation).where(
                    EmObservation.source_id.in_(src_ids), EmObservation.status == "live"
                )
            ).all()
            for o in obs:
                o.status = MUTED
                obs_ids.append(o.id)
        db.flush()

        candidates: set[str] = set()
        if obs_ids:
            candidates.update(
                db.scalars(
                    select(EmLink.subject_id).where(EmLink.observation_id.in_(obs_ids))
                ).all()
            )
        candidates.update(
            db.scalars(select(EmSubject.id).where(EmSubject.source_ref == source_ref)).all()
        )
        from pawn_agent.core.emergence.subjects import OPEN_STATUSES  # noqa: PLC0415

        for sid in candidates:
            subj = db.get(EmSubject, sid)
            if subj is None or subj.status not in OPEN_STATUSES or subj.origin in _KEEP_ORIGINS:
                continue
            if _live_evidence(db, sid):
                continue
            subjects.setdefault(sid, subj.status)
            subj.status = MUTED
            subj.updated_at = now

        state = {
            "items": item_ids,
            "observations": int(state.get("observations") or 0) + len(obs_ids),
            "subjects": subjects,
        }
        if row is None:
            row = CoworkerSourceMute(
                source_kind=source_kind,
                source_ref=source_ref,
                reason=reason or None,
                state=state,
                created_at=now,
            )
            db.add(row)
        else:
            row.state = state
            if reason:
                row.reason = reason
        db.flush()
        return _mute_dict(row), newly


def _unmute_db(
    dsn: str, source_kind: str, source_ref: str
) -> tuple[Optional[dict[str, Any]], list[str]]:
    with _get_session(dsn) as db:
        row = db.get(CoworkerSourceMute, (source_kind, source_ref))
        if row is None:
            return None, []
        out = _mute_dict(row)
        state = row.state or {}
        now = _now()
        restored: list[str] = []
        for item_id in state.get("items") or []:
            it = db.get(CoworkerItem, item_id)
            if it is not None and it.status == MUTED:
                it.status = "new"
                it.updated_at = now
                restored.append(it.id)
        src_ids = _source_ids(db, source_kind, source_ref)
        if src_ids:
            for o in db.scalars(
                select(EmObservation).where(
                    EmObservation.source_id.in_(src_ids), EmObservation.status == MUTED
                )
            ).all():
                o.status = "live"
        for sid, previous in (state.get("subjects") or {}).items():
            subj = db.get(EmSubject, sid)
            if subj is not None and subj.status == MUTED:
                subj.status = previous or "active"
                subj.updated_at = now
        db.delete(row)
        return out, restored


def _rewrite_notes(cfg: Any, item_ids: list[str], status: str, store: Any) -> None:
    if not item_ids:
        return
    from pawn_agent.core.coworker.actions import _rewrite_note, _store  # noqa: PLC0415

    try:
        vault = _store(cfg, store)
    except Exception as exc:
        logger.warning("source mute has no vault: %s", exc)
        return
    for item_id in item_ids:
        item = itemdb.get_item(cfg.db_dsn, item_id)
        if item is None:
            continue
        try:
            _rewrite_note(vault, item, status=status)
        except Exception as exc:
            logger.warning("could not rewrite item note %s: %s", item.get("note_key"), exc)


def mute_source(
    cfg: Any,
    source_kind: str,
    source_ref: str,
    *,
    reason: str = "",
    store: Any = None,
) -> dict[str, Any]:
    """Mute one source. Idempotent: muting again picks up anything new."""
    out, newly = _mute_db(cfg.db_dsn, source_kind, source_ref, reason)
    _rewrite_notes(cfg, newly, MUTED, store)
    return out


def unmute_source(
    cfg: Any, source_kind: str, source_ref: str, *, store: Any = None
) -> Optional[dict[str, Any]]:
    """Reverse a source mute. Returns ``None`` when the source was not muted."""
    out, restored = _unmute_db(cfg.db_dsn, source_kind, source_ref)
    _rewrite_notes(cfg, restored, "new", store)
    return out
