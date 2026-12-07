"""The board ledger and the activity log (docs/plans/BOARDS_V2.md, phase 1).

Membership of a user board lives in ``portal_board_entries``. Each card is in
one of three states:

- ``tray``: dropped on the board (from the picker, the Inbox, a lens refresh)
  and not sorted yet. It is not on the wall.
- ``placed``: on the wall.
- ``merged``: on the board as a restatement of another card (``fact_ref``),
  drawn stacked behind it (phase 3).
- ``discarded``: off the board, with the reason. A lens does not bring it back.

Shifts (phase 3) also write ``portal_board_ratings``: how a card bears on each
claim. Ratings, claims Pawn added or retired, a question it set and the
board's state changes are logged and undoable like card moves.

Every change, by the user or by Pawn, is a row in ``portal_board_log`` with
what it changed (``before`` / ``after``), so the Activity panel can show it and
:func:`undo` can put it back. Undo works on entry changes, note cards and
Pawn's links; other rows (ties, cuts, lassos, proposal verdicts) are a record
only, and are undone on the board itself.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Optional

from sqlalchemy import delete, select

from pawn_server.core.brainmap import BrainmapError

STATES = ("tray", "placed", "merged", "discarded")
ENTRY_ACTIONS = ("drop", "place", "merge", "discard", "remove", "restore")
CLAIM_ACTIONS = ("claim_add", "claim_retire")
BOARD_ACTIONS = ("question_set", "conclude", "stall", "reopen")
# Phase 4: the board's Sources, and a stalled question split off into new drafts.
SHAPE_ACTIONS = ("sources", "split")
RATINGS = ("for", "against", "resolves", "neutral")
# Actions undo can reverse; the rest of the log is a record.
UNDOABLE = (
    *ENTRY_ACTIONS,
    "note_add",
    "note_remove",
    "link",
    "rate",
    *CLAIM_ACTIONS,
    *BOARD_ACTIONS,
    *SHAPE_ACTIONS,
)
# Actions that change the same thing: a later one in the group blocks undoing an earlier one.
UNDO_GROUPS = (
    ENTRY_ACTIONS,
    ("note_add", "note_remove"),
    ("link",),
    ("rate",),
    CLAIM_ACTIONS,
    BOARD_ACTIONS,
    ("sources",),
    ("split",),
)
ACTION_FOR_STATE = {"tray": "drop", "placed": "place", "merged": "merge", "discarded": "discard"}


class LedgerError(BrainmapError):
    """A refused ledger change (HTTP status in ``status``, like the board errors)."""


def _now() -> datetime:
    """Naive UTC, like the rest of the portal tables."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _models() -> Any:
    from pawn_server.core import portal_models  # noqa: PLC0415

    return portal_models


def _session(dsn: str) -> Any:
    from pawn_core.database import _get_session as core_session  # noqa: PLC0415

    return core_session(dsn)


@contextmanager
def _use(dsn: str, db: Any = None) -> Iterator[Any]:
    """The caller's session when it passes one (same transaction), else a new one."""
    if db is not None:
        yield db
        return
    with _session(dsn) as own:
        yield own


# ── entries ──────────────────────────────────────────────────────────────────


def entry_out(row: Any) -> dict[str, Any]:
    return {
        "ref": row.ref,
        "state": row.state,
        "claim_id": row.claim_id,
        "side": row.side,
        "fact_ref": row.fact_ref,
        "why": row.why,
        "added_by": row.added_by,
        "shift_id": row.shift_id,
        "created_at": _iso(row.created_at),
        "decided_at": _iso(row.decided_at),
    }


def entries(
    dsn: str, board: str, *, states: Optional[Iterable[str]] = None, db: Any = None
) -> list[dict[str, Any]]:
    """The board's entries, oldest first (optionally only some *states*)."""
    m = _models()
    with _use(dsn, db) as db:
        stmt = select(m.PortalBoardEntry).where(m.PortalBoardEntry.board == board)
        if states:
            stmt = stmt.where(m.PortalBoardEntry.state.in_(list(states)))
        rows = db.scalars(stmt.order_by(m.PortalBoardEntry.created_at)).all()
        return [entry_out(r) for r in rows]


def entries_for(
    dsn: str, boards: Iterable[str], *, db: Any = None
) -> dict[str, list[dict[str, Any]]]:
    names = list(set(boards))
    out: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    if not names:
        return out
    m = _models()
    with _use(dsn, db) as db:
        rows = db.scalars(
            select(m.PortalBoardEntry)
            .where(m.PortalBoardEntry.board.in_(names))
            .order_by(m.PortalBoardEntry.created_at)
        ).all()
        for r in rows:
            out.setdefault(r.board, []).append(entry_out(r))
    return out


def membership(rows: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """``pins`` (placed), ``tray`` and ``hidden`` (discarded) refs from entry rows."""
    out: dict[str, list[str]] = {"pins": [], "tray": [], "hidden": [], "merged": []}
    key = {"placed": "pins", "tray": "tray", "discarded": "hidden", "merged": "merged"}
    for e in rows:
        out[key.get(e["state"], "tray")].append(e["ref"])
    return out


def _entry_state(row: Any) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    out = {"state": row.state, "why": row.why, "added_by": row.added_by}
    for key in ("claim_id", "side", "fact_ref"):
        if getattr(row, key, None):
            out[key] = getattr(row, key)
    return out


def set_state(
    dsn: str,
    board: str,
    refs: Iterable[str],
    state: str,
    *,
    actor: str = "user",
    action: Optional[str] = None,
    why: Optional[str] = None,
    added_by: Optional[str] = None,
    shift_id: Optional[str] = None,
    keep_placed: bool = False,
    keep_discarded: bool = False,
    claim_id: Optional[str] = None,
    side: Optional[str] = None,
    fact_ref: Optional[str] = None,
    db: Any = None,
) -> list[dict[str, Any]]:
    """Move *refs* to *state*, one log row per card that changed.

    *keep_placed* leaves cards already on the wall there (a drop never pulls a
    card back into the tray); *keep_discarded* leaves discarded cards out (a
    lens refresh never brings back what the user threw away). Returns the log
    rows written.
    """
    if state not in STATES:
        raise LedgerError(f"state must be one of {', '.join(STATES)}")
    action = action or ACTION_FOR_STATE[state]
    m = _models()
    now = _now()
    written: list[dict[str, Any]] = []
    with _use(dsn, db) as db:
        for ref in dict.fromkeys(r for r in refs if r):
            row = db.scalar(
                select(m.PortalBoardEntry).where(
                    m.PortalBoardEntry.board == board, m.PortalBoardEntry.ref == ref
                )
            )
            before = _entry_state(row)
            if row is not None:
                if row.state == state:
                    continue
                if keep_placed and row.state == "placed":
                    continue
                if keep_discarded and row.state == "discarded":
                    continue
                row.state = state
                row.claim_id, row.side = claim_id, side
                row.fact_ref = fact_ref if state == "merged" else None
                row.why = why if why is not None else (row.why if state != "tray" else None)
                row.decided_at = now if state != "tray" else None
                if state == "tray":
                    row.created_at = now  # re-dropped: newest in the tray
            else:
                row = m.PortalBoardEntry(
                    id=str(uuid.uuid4()),
                    board=board,
                    ref=ref[:300],
                    state=state,
                    why=why,
                    added_by=added_by or actor,
                    shift_id=shift_id,
                    claim_id=claim_id,
                    side=side,
                    fact_ref=fact_ref if state == "merged" else None,
                    created_at=now,
                    decided_at=now if state != "tray" else None,
                )
                db.add(row)
            written.append(
                _log_row(
                    db,
                    board,
                    action=action,
                    actor=actor,
                    target_ref=ref,
                    before=before,
                    after=_entry_state(row),
                    why=why,
                    shift_id=shift_id,
                    at=now,
                )
            )
        db.flush()
    return written


def delete_board(dsn: str, board: str, *, db: Any = None) -> None:
    m = _models()
    with _use(dsn, db) as db:
        for model in (
            m.PortalBoardEntry,
            m.PortalBoardLog,
            m.PortalBoardRating,
            m.PortalBoardShift,
            m.PortalBoardRead,
        ):
            db.execute(delete(model).where(model.board == board))


# ── ratings: the evidence × claims matrix ────────────────────────────────────


def rating_out(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "ref": row.ref,
        "claim_ref": row.claim_ref,
        "rating": row.rating,
        "why": row.why,
        "by": row.by,
        "shift_id": row.shift_id,
    }


def ratings(dsn: str, board: str, *, db: Any = None) -> list[dict[str, Any]]:
    m = _models()
    with _use(dsn, db) as db:
        rows = db.scalars(
            select(m.PortalBoardRating)
            .where(m.PortalBoardRating.board == board)
            .order_by(m.PortalBoardRating.created_at)
        ).all()
        return [rating_out(r) for r in rows]


def rate(
    dsn: str,
    board: str,
    ref: str,
    claim_ref: str,
    rating: str,
    *,
    actor: str = "pawn",
    why: Optional[str] = None,
    shift_id: Optional[str] = None,
    db: Any = None,
) -> Optional[dict[str, Any]]:
    """Set how *ref* bears on *claim_ref*; logs ``rate`` when it changed."""
    if rating not in RATINGS:
        raise LedgerError(f"rating must be one of {', '.join(RATINGS)}")
    m = _models()
    R = m.PortalBoardRating
    with _use(dsn, db) as db:
        row = db.scalar(select(R).where(R.board == board, R.ref == ref, R.claim_ref == claim_ref))
        before = {"rating": row.rating, "why": row.why, "by": row.by} if row else None
        if row is not None and row.rating == rating:
            return None
        if row is None:
            row = R(
                id=str(uuid.uuid4()),
                board=board,
                ref=ref[:300],
                claim_ref=claim_ref,
                created_at=_now(),
            )
            db.add(row)
        row.rating, row.why, row.by, row.shift_id = rating, (why or None), actor, shift_id
        db.flush()
        return _log_row(
            db,
            board,
            action="rate",
            actor=actor,
            at=_now(),
            target_ref=ref,
            before=before,
            after={"claim_ref": claim_ref, "rating": rating, "why": why},
            why=why,
            evidence_refs=[claim_ref],
            shift_id=shift_id,
        )


# ── the log ──────────────────────────────────────────────────────────────────


def log_out(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "board": row.board,
        "shift_id": row.shift_id,
        "at": _iso(row.at),
        "actor": row.actor,
        "action": row.action,
        "target_ref": row.target_ref,
        "before": row.before,
        "after": row.after,
        "why": row.why,
        "evidence_refs": list(row.evidence_refs or []),
        "url": row.url,
        "undone_at": _iso(row.undone_at),
        "undone_by": row.undone_by,
        "undoable": row.action in UNDOABLE and row.undone_at is None,
    }


def _log_row(db: Any, board: str, *, action: str, actor: str, at: datetime, **fields: Any) -> dict:
    m = _models()
    row = m.PortalBoardLog(id=str(uuid.uuid4()), board=board, action=action, actor=actor, at=at)
    for key, value in fields.items():
        if value is not None:
            setattr(row, key, value)
    db.add(row)
    db.flush()
    return log_out(row)


def log(
    dsn: str,
    board: str,
    action: str,
    *,
    actor: str = "user",
    target_ref: Optional[str] = None,
    before: Optional[dict[str, Any]] = None,
    after: Optional[dict[str, Any]] = None,
    why: Optional[str] = None,
    evidence_refs: Optional[list[str]] = None,
    url: Optional[str] = None,
    shift_id: Optional[str] = None,
    db: Any = None,
) -> dict[str, Any]:
    """Record one action on *board*."""
    with _use(dsn, db) as db:
        return _log_row(
            db,
            board,
            action=action,
            actor=actor,
            at=_now(),
            target_ref=target_ref,
            before=before,
            after=after,
            why=(why or "").strip()[:500] or None,
            evidence_refs=list(evidence_refs or []) or None,
            url=url,
            shift_id=shift_id,
        )


def list_log(
    dsn: str,
    board: str,
    *,
    limit: int = 100,
    before: Optional[str] = None,
    actor: Optional[str] = None,
    target_ref: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Newest first; *before* is an ISO time to page back from."""
    m = _models()
    L = m.PortalBoardLog
    with _session(dsn) as db:
        stmt = select(L).where(L.board == board)
        if before:
            try:
                stmt = stmt.where(L.at < datetime.fromisoformat(before))
            except ValueError:
                pass
        if actor:
            stmt = stmt.where(L.actor == actor)
        if target_ref:
            stmt = stmt.where(L.target_ref == target_ref)
        if shift_id:
            stmt = stmt.where(L.shift_id == shift_id)
        rows = db.scalars(stmt.order_by(L.at.desc()).limit(max(1, min(limit, 500)))).all()
        return [log_out(r) for r in rows]


def since(dsn: str, board: str, seen_at: Optional[str]) -> dict[str, int]:
    """What others (Pawn, a lens) did on the board after *seen_at*, by action.

    Feeds the "Since you last looked" line; the user's own actions and undone
    rows are left out.
    """
    if not seen_at:
        return {}
    try:
        after = datetime.fromisoformat(seen_at)
    except ValueError:
        return {}
    if after.tzinfo is not None:
        after = after.astimezone(timezone.utc).replace(tzinfo=None)
    m = _models()
    L = m.PortalBoardLog
    with _session(dsn) as db:
        rows = db.execute(
            select(L.action).where(
                L.board == board, L.at > after, L.actor != "user", L.undone_at.is_(None)
            )
        ).all()
    out: dict[str, int] = {}
    for (action,) in rows:
        out[action] = out.get(action, 0) + 1
    return out


# ── undo ─────────────────────────────────────────────────────────────────────


def undo(cfg: Any, board: str, log_id: str, *, actor: str = "user") -> dict[str, Any]:
    """Reverse one log row. Refused when a later change to the same card stands."""
    m = _models()
    L = m.PortalBoardLog
    dsn = cfg.db_dsn
    with _session(dsn) as db:
        row = db.get(L, log_id)
        if row is None or row.board != board:
            raise LedgerError("No such action on this board.", 404)
        if row.undone_at is not None:
            raise LedgerError("Already undone.", 409)
        if row.action not in UNDOABLE:
            raise LedgerError("This one is undone on the board itself (tie or cut the string).")
        group = next((g for g in UNDO_GROUPS if row.action in g), (row.action,))
        if row.target_ref:
            laters = db.scalars(
                select(L).where(
                    L.board == board,
                    L.target_ref == row.target_ref,
                    L.at > row.at,
                    L.undone_at.is_(None),
                    L.action.in_(group),
                )
            ).all()
            if row.action == "rate":  # a rating on another claim does not block
                cell = (row.after or {}).get("claim_ref")
                laters = [x for x in laters if (x.after or {}).get("claim_ref") == cell]
            later = laters[0] if laters else None
            if later is not None:
                raise LedgerError(
                    f"The card changed after this ({later.action} by {later.actor}); "
                    "undo that first.",
                    409,
                )
        action, ref = row.action, row.target_ref
        before, after = dict(row.before or {}), dict(row.after or {})
    receipt = _reverse(cfg, board, action, ref, before, after)
    with _session(dsn) as db:
        row = db.get(L, log_id)
        row.undone_at = _now()
        row.undone_by = actor
        db.flush()
        out = log_out(row)
    if out["actor"] == "pawn" and actor == "user":
        # Phase 5: an undo of Pawn's work is a lesson (never fails the undo).
        try:
            from pawn_server.core import board_learn  # noqa: PLC0415

            board_learn.on_undo(cfg, board, out)
        except Exception as exc:  # noqa: BLE001
            import logging  # noqa: PLC0415

            logging.getLogger(__name__).info("no label for undo on %s: %s", board, exc)
    return {"receipt": receipt, "entry": out}


def _reverse(
    cfg: Any, board: str, action: str, ref: Optional[str], before: dict, after: dict
) -> str:
    dsn = cfg.db_dsn
    m = _models()
    if action in ENTRY_ACTIONS:
        with _session(dsn) as db:
            row = db.scalar(
                select(m.PortalBoardEntry).where(
                    m.PortalBoardEntry.board == board, m.PortalBoardEntry.ref == ref
                )
            )
            if not before.get("state"):
                if row is not None:
                    db.delete(row)
                return "Undone: it is off the board again."
            if row is None:
                row = m.PortalBoardEntry(
                    id=str(uuid.uuid4()), board=board, ref=ref, created_at=_now()
                )
                db.add(row)
            row.state = before["state"]
            row.claim_id, row.side = before.get("claim_id"), before.get("side")
            row.fact_ref = before.get("fact_ref")
            row.why = before.get("why")
            row.added_by = before.get("added_by") or row.added_by or "user"
            row.decided_at = _now() if row.state != "tray" else None
            return f"Undone: back to the {'wall' if row.state == 'placed' else row.state}."
    if action in ("note_add", "note_remove"):
        from pawn_server.core import boards  # noqa: PLC0415

        if action == "note_add":
            boards.drop_note(dsn, board, str((after.get("note") or {}).get("id") or ""))
            return "Undone: the note is gone."
        note = before.get("note") or {}
        boards.restore_note(dsn, board, note)
        return "Undone: the note is back."
    if action == "link":
        from pawn_server.core import brainmap as bm  # noqa: PLC0415

        link_id = str(after.get("link_id") or "")
        try:
            bm.cut(cfg, f"link:{link_id}")
        except bm.BrainmapError as exc:
            if exc.status != 404:
                raise
            return "Already cut."
        return "Undone: cut. Pawn will not tie these two again."
    if action == "rate":
        R = m.PortalBoardRating
        claim_ref = str(after.get("claim_ref") or "")
        with _session(dsn) as db:
            row = db.scalar(
                select(R).where(R.board == board, R.ref == ref, R.claim_ref == claim_ref)
            )
            if not before:
                if row is not None:
                    db.delete(row)
                return "Undone: the rating is gone."
            if row is not None:
                row.rating, row.why, row.by = before["rating"], before.get("why"), before["by"]
            return f"Undone: back to {before['rating']}."
    if action in CLAIM_ACTIONS:
        from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

        sid = (ref or "").removeprefix("subject:")
        status = "dismissed" if action == "claim_add" else str(before.get("status") or "active")
        subj.set_status(dsn, sid, status, reason="undone on the board")
        return (
            "Undone: the claim is gone." if action == "claim_add" else "Undone: the claim is back."
        )
    if action in BOARD_ACTIONS:
        with _session(dsn) as db:
            row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == board))
            if row is None:
                raise LedgerError("No such board.", 404)
            for key in ("state", "kind", "subject_id"):
                if key in before:
                    setattr(row, key, before[key])
            row.updated_at = _now()
        return f"Undone: the board is {before.get('state') or 'back'}."
    if action == "sources":
        with _session(dsn) as db:
            row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == board))
            if row is None:
                raise LedgerError("No such board.", 404)
            row.sources = before.get("sources") or None
            row.updated_at = _now()
        return "Undone: the board's sources are back."
    if action == "split":
        # The spun-off drafts go to the archive (not deleted: they may have been used).
        names = [str(n) for n in after.get("boards") or []]
        with _session(dsn) as db:
            for r in db.scalars(select(m.PortalBoard).where(m.PortalBoard.name.in_(names))).all():
                r.archived = True
                r.updated_at = _now()
            row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == board))
            if row is not None and before.get("state"):
                row.state = before["state"]
        return f"Undone: {len(names)} spun-off board(s) archived."
    raise LedgerError("Cannot undo this action.")
