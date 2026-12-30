"""User boards: brainmap corkboards you create, fill, and talk to.

A board is *seed + pins - hidden* (see :class:`PortalBoard`):

- ``lens``     — a saved query (``spec``) that keeps itself up to date
- ``manual``   — only what is pinned
- ``question`` — an em_subjects question the night shift works on (v2)
- ``items``    — the built-in Items board (built by :mod:`brainmap`)

Meaning stays in the emergence tables (links, parents, subjects); a board only
stores membership, note cards, layout and its chat. The board chat and the
night shift never change a board directly: they write
``portal_board_proposals`` rows that show as ghost cards and strings until the
user accepts (through the same tie / lasso / pin code as a gesture, so
``em_labels`` keep training, surface ``board_chat``) or burns them.

Extra node ids on top of :mod:`brainmap`'s: ``note:{id}`` (an accepted note
card) and ``prop:{id}`` (a proposal). Edge ids: ``notesrc:{note}:{node}`` and
``propsrc:{proposal}:{node}``.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Iterable, Optional

from sqlalchemy import delete, select

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.emergence import labels
from pawn_agent.core.emergence import subjects as subj
from pawn_agent.utils.db import EmLink, EmObservation, _get_session
from pawn_server.core import board_ledger as ledger
from pawn_server.core import board_stack
from pawn_server.core import brainmap as bm
from pawn_server.core.brainmap import BrainmapError

logger = logging.getLogger(__name__)

KINDS = ("lens", "manual", "question")
WIRE_PER_PULSE = 12
PROPOSAL_KINDS = ("string", "card", "group", "pin")
SURFACE = "board_chat"
MAX_NODES = 400
SNAPSHOT_CHARS = 8000
LENS_DISTANCE = 0.45
LENS_REFRESH = timedelta(minutes=10)
VIEWS = ("case", "matrix", "web")
AUTONOMY = ("full", "propose", "off")


def _now() -> datetime:
    return bm._now()


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _parse_time(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    try:
        return datetime.fromisoformat(str(value)).replace(tzinfo=None)
    except ValueError:
        return None


def _models() -> Any:
    from pawn_server.core import portal_models  # noqa: PLC0415

    return portal_models


def _session(dsn: str) -> Any:
    from pawn_core.database import _get_session as core_session  # noqa: PLC0415

    return core_session(dsn)


def _clean_ids(ids: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for i in ids or []:
        v = str(i or "").strip()[:300]
        if v and v not in out:
            out.append(v)
    return out


# ── rows ─────────────────────────────────────────────────────────────────────


def board_out(
    row: Any, db: Any = None, *, entries: Optional[list[dict[str, Any]]] = None
) -> dict[str, Any]:
    """A board as the API shows it. Membership comes from the ledger:
    ``pins`` = placed, ``tray`` = dropped and not sorted, ``hidden`` = discarded."""
    if entries is None:
        # *db* is the caller's session, so the ledger reads in the same transaction.
        entries = [] if row.kind == "items" else ledger.entries("", row.name, db=db)
    members = ledger.membership(entries)
    return {
        "name": row.name,
        "title": row.title or row.name,
        "kind": row.kind or "manual",
        "spec": row.spec or {},
        "pins": members["pins"],
        "tray": members["tray"],
        "hidden": members["hidden"],
        "merged": members["merged"],
        "tray_count": len(members["tray"]),
        "state": row.state or ("open" if row.kind == "question" else "draft"),
        "autonomy": row.autonomy,
        "sources": row.sources or None,
        "budget": row.budget or None,
        "verdict": row.verdict or None,
        "view": row.view,
        "notes": list(row.notes or []),
        "folder_id": row.folder_id,
        "tags": list(row.tags or []),
        "pinned": bool(row.pinned),
        "archived": bool(row.archived),
        "chat_id": row.chat_id,
        "subject_id": row.subject_id,
        "seen_at": _iso(row.seen_at),
        "refreshed_at": _iso(row.refreshed_at),
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def _items_row(db: Any) -> Any:
    m = _models()
    row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == "items"))
    if row is None:
        row = m.PortalBoard(
            id=str(uuid.uuid4()), name="items", title="Items", kind="items", created_at=_now()
        )
        db.add(row)
        db.flush()
    return row


def _row(db: Any, name: str) -> Any:
    m = _models()
    if name == "items":
        return _items_row(db)
    row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == name))
    if row is None:
        raise BrainmapError(f"no such board {name!r}", 404)
    return row


def exists(dsn: str, name: str) -> bool:
    if name == "items":
        return True
    m = _models()
    with _session(dsn) as db:
        return db.scalar(select(m.PortalBoard.id).where(m.PortalBoard.name == name)) is not None


def get_board(dsn: str, name: str) -> dict[str, Any]:
    with _session(dsn) as db:
        return board_out(_row(db, name), db)


def list_boards(dsn: str, *, archived: bool = False) -> list[dict[str, Any]]:
    m = _models()
    with _session(dsn) as db:
        _items_row(db)
        rows = db.scalars(select(m.PortalBoard).where(m.PortalBoard.archived == archived)).all()
        by_board = ledger.entries_for(dsn, [r.name for r in rows], db=db)
        out = [board_out(r, db, entries=by_board.get(r.name, [])) for r in rows]
    out.sort(key=lambda b: (b["kind"] != "items", -(_ts(b["updated_at"] or b["created_at"]))))
    return out


def filed_item_ids(dsn: str) -> dict[str, list[dict[str, str]]]:
    """Item id → the live user boards it was sent to (on the wall or in the tray).

    Those items leave the Items board.
    """
    m = _models()
    out: dict[str, list[dict[str, str]]] = {}
    with _session(dsn) as db:
        rows = db.scalars(
            select(m.PortalBoard).where(
                m.PortalBoard.kind != "items", m.PortalBoard.archived.is_(False)
            )
        ).all()
        titles = {r.name: r.title or r.name for r in rows}
        by_board = ledger.entries_for(dsn, list(titles), db=db)
        for name, rows_ in by_board.items():
            for e in rows_:
                if e["ref"].startswith("item:") and e["state"] in ("placed", "tray"):
                    out.setdefault(e["ref"][5:], []).append({"name": name, "title": titles[name]})
    return out


def _ts(value: Optional[str]) -> float:
    t = _parse_time(value)
    return t.timestamp() if t else 0.0


def create_board(
    cfg: Any,
    *,
    title: str,
    kind: str = "manual",
    spec: Optional[dict[str, Any]] = None,
    nodes: Optional[list[str]] = None,
    folder_id: Optional[str] = None,
    tags: Optional[list[str]] = None,
    chat_id: Optional[str] = None,
    question: str = "",
    subject_id: Optional[str] = None,
    store: Any = None,
) -> dict[str, Any]:
    """Create a board; a ``question`` board also gets (or reuses) its subject."""
    from pawn_server.core.portal_api import clean_tags  # noqa: PLC0415

    if kind not in KINDS:
        raise BrainmapError(f"kind must be one of {', '.join(KINDS)}")
    name_title = " ".join((title or question or "").split())[:200]
    if not name_title:
        raise BrainmapError("Name the board.")
    dsn = cfg.db_dsn
    if kind == "question":
        subject_id = _question_subject(cfg, question or name_title, subject_id, store)
    m = _models()
    name = f"b-{uuid.uuid4().hex[:10]}"
    now = _now()
    with _session(dsn) as db:
        if chat_id:
            chat = db.get(m.PortalChat, chat_id)
            if chat is None:
                raise BrainmapError("no such chat", 404)
            # The chat becomes this board's chat; it stays in the sidebar.
            chat.origin = {**(chat.origin or {}), "board": name}
        row = m.PortalBoard(
            id=str(uuid.uuid4()),
            name=name,
            title=name_title,
            kind=kind,
            # New boards show what is on them, not one hop of everything it
            # feeds (docs/plans/BOARDS_V2.md, phase 0); older boards keep expanding.
            spec=_clean_spec({"expand": False, **(spec or {})}),
            pins=[],
            hidden=[],
            notes=[],
            state="open" if kind == "question" else "draft",
            folder_id=folder_id,
            tags=clean_tags(tags or []),
            chat_id=chat_id,
            subject_id=subject_id,
            seen_at=now,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
        db.flush()
        ledger.log(dsn, name, "create", why=f"{kind} board “{name_title}”", db=db)
        # Cards the user chose for the new board (a lasso, search results) go on the wall.
        ledger.set_state(dsn, name, _clean_ids(nodes or []), "placed", db=db)
        if subject_id:
            s = subj.get_subject(dsn, subject_id)
            if s is not None and not (s.get("fields") or {}).get("board"):
                subj.update_subject(
                    dsn, subject_id, fields={**(s.get("fields") or {}), "board": name}
                )
        return board_out(row, db)


def _question_subject(cfg: Any, question: str, subject_id: Optional[str], store: Any) -> str:
    dsn = cfg.db_dsn
    if not bm.emergence_enabled(cfg):
        raise BrainmapError("Question boards need the emergence layer (emergence.enabled).", 409)
    if subject_id:
        s = subj.get_subject(dsn, subject_id)
        if s is None:
            raise BrainmapError("no such subject", 404)
        if s["kind"] not in ("question", "thread", "hypothesis", "decision"):
            raise BrainmapError("A question board grows around a question, thread or decision.")
        return str(s["id"])
    text = " ".join(question.split())[:300]
    vector = (labels.embed_many(cfg, [text]) or [None])[0]
    s = subj.create_subject(
        dsn,
        kind="question",
        title=text,
        origin="user",
        status="active",
        state_md="",
        fields={"from": "board"},
        centroid=vector,
    )
    if store is not None:
        try:
            from pawn_agent.core.emergence import vault_notes  # noqa: PLC0415

            vault_notes.render_subject(cfg, store, s)
        except Exception as exc:  # the board must not fail on a vault hiccup
            logger.warning("question note not rendered for %s: %s", s["id"], exc)
    return str(s["id"])


_SPEC_KEYS = {
    "q": str,
    "subject_ids": list,
    "subject_kinds": list,
    "subject_statuses": list,
    "item_kinds": list,
    "item_statuses": list,
    "people": list,
    "sources": list,
    "threads": list,
    "days": int,
    "expand": bool,
    # Muted sources, items and subjects are left out unless this is set.
    "include_muted": bool,
}


def _clean_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, typ in _SPEC_KEYS.items():
        if key not in spec or spec[key] in (None, "", []):
            continue
        value = spec[key]
        if typ is list:
            value = _clean_ids(value if isinstance(value, list) else [value])
        elif typ is int:
            try:
                value = max(1, min(int(value), 3650))
            except (TypeError, ValueError):
                continue
        elif typ is bool:
            value = bool(value)
        else:
            value = str(value).strip()[:500]
        out[key] = value
    return out


def patch_board(dsn: str, name: str, **fields: Any) -> dict[str, Any]:
    from pawn_server.core.portal_api import clean_tags  # noqa: PLC0415

    with _session(dsn) as db:
        row = _row(db, name)
        old_spec = dict(row.spec or {})
        if fields.get("title") is not None:
            t = " ".join(str(fields["title"]).split())[:200]
            if t:
                row.title = t
        if fields.get("unfile"):
            row.folder_id = None
        elif fields.get("folder_id") is not None:
            row.folder_id = fields["folder_id"]
        if fields.get("tags") is not None:
            row.tags = clean_tags(fields["tags"])
        for flag in ("pinned", "archived"):
            if fields.get(flag) is not None:
                setattr(row, flag, bool(fields[flag]))
        if "autonomy" in fields:
            value = fields["autonomy"] or None
            if value not in (None, *AUTONOMY):
                raise BrainmapError(f"autonomy must be one of {', '.join(AUTONOMY)}")
            if value != row.autonomy:
                ledger.log(
                    dsn,
                    name,
                    "autonomy",
                    before={"autonomy": row.autonomy},
                    after={"autonomy": value},
                    db=db,
                )
                row.autonomy = value
        if "budget" in fields and fields["budget"] is not None:
            from pawn_server.core.board_shift import LIMIT_KEYS  # noqa: PLC0415

            budget = {
                k: float(v)
                for k, v in dict(fields["budget"]).items()
                if k in LIMIT_KEYS and isinstance(v, (int, float)) and v >= 0
            }
            if budget != (row.budget or {}):
                ledger.log(
                    dsn,
                    name,
                    "budget",
                    before={"budget": row.budget},
                    after={"budget": budget or None},
                    db=db,
                )
                row.budget = budget or None
        if fields.get("view") is not None:
            if fields["view"] not in VIEWS:
                raise BrainmapError(f"view must be one of {', '.join(VIEWS)}")
            row.view = fields["view"]
        if fields.get("spec") is not None and row.kind == "lens":
            old = row.spec or {}
            wires = old.get("wires")
            spec = _clean_spec(fields["spec"])
            if "expand" not in spec and "expand" in old:
                spec["expand"] = old["expand"]
            row.spec = {**spec, **({"wires": wires} if wires else {})}
            if {k: v for k, v in row.spec.items() if k != "wires"} != {
                k: v for k, v in old_spec.items() if k != "wires"
            }:
                row.refreshed_at = None  # a new lens query: refill the tray on next load
                ledger.log(
                    dsn,
                    name,
                    "lens_edit",
                    before={"spec": old_spec},
                    after={"spec": row.spec},
                    db=db,
                )
        row.updated_at = _now()
        db.flush()
        return board_out(row, db)


def set_question(
    cfg: Any,
    name: str,
    question: str,
    *,
    store: Any = None,
    actor: str = "user",
    why: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    """Give a draft its question (it becomes an open question board), or
    rephrase the question of a board that has one."""
    dsn = cfg.db_dsn
    text = " ".join((question or "").split())[:300]
    if not text:
        raise BrainmapError("Type the question.")
    board = get_board(dsn, name)
    if board["kind"] == "items":
        raise BrainmapError("The Items board has no question.")
    if board["kind"] == "lens":
        raise BrainmapError(
            "A lens follows its query. Start a question board from its cards instead."
        )
    sid = board["subject_id"]
    if sid:
        before = (subj.get_subject(dsn, sid) or {}).get("title")
        subj.update_subject(dsn, sid, title=text)
        ledger.log(
            dsn,
            name,
            "question_edit",
            actor=actor,
            shift_id=shift_id,
            target_ref=f"subject:{sid}",
            before={"question": before},
            after={"question": text},
        )
        return get_board(dsn, name)
    sid = _question_subject(cfg, text, None, store)
    s = subj.get_subject(dsn, sid)
    if s is not None:
        subj.update_subject(dsn, sid, fields={**(s.get("fields") or {}), "board": name})
    with _session(dsn) as db:
        row = _row(db, name)
        before = {"kind": row.kind, "state": row.state, "subject_id": row.subject_id}
        row.kind = "question"
        row.subject_id = sid
        row.state = "open"
        row.updated_at = _now()
        db.flush()
        ledger.log(
            dsn,
            name,
            "question_set",
            actor=actor,
            target_ref="board",
            before=before,
            after={"kind": "question", "state": "open", "question": text, "subject_id": sid},
            why=why or "the board has a question now",
            shift_id=shift_id,
            evidence_refs=[f"subject:{sid}"],
            db=db,
        )
        return board_out(row, db)


def add_claim(
    cfg: Any,
    name: str,
    title: str,
    *,
    actor: str = "user",
    status: str = "active",
    why: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    """A candidate answer to the board's question (a ``hypothesis`` child)."""
    dsn = cfg.db_dsn
    text = " ".join((title or "").split())[:200]
    if not text:
        raise BrainmapError("Write the claim.")
    board = get_board(dsn, name)
    if not board["subject_id"]:
        raise BrainmapError("Set the board's question first: claims answer it.")
    vector = (labels.embed_many(cfg, [text]) or [None])[0]
    h = subj.create_subject(
        dsn,
        kind="hypothesis",
        title=text,
        origin=actor,
        status=status,
        state_md=text,
        fields={"board": name, **({"why": why} if why else {})},
        centroid=vector,
        parent_id=board["subject_id"],
    )
    ledger.log(
        dsn,
        name,
        "claim_add",
        actor=actor,
        target_ref=f"subject:{h['id']}",
        after={"title": text, "status": status},
        why=why,
        shift_id=shift_id,
    )
    return {"claim": bm.subject_node(h, enabled=True), "board": get_board(dsn, name)}


def set_state(
    dsn: str,
    name: str,
    state: str,
    *,
    action: str,
    actor: str = "user",
    why: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    """Move the board to *state* (``open``, ``stalled``, ``concluded``…), logged."""
    with _session(dsn) as db:
        row = _row(db, name)
        before = row.state or "draft"
        if before != state:
            row.state = state
            row.updated_at = _now()
            ledger.log(
                dsn,
                name,
                action,
                actor=actor,
                target_ref="board",
                before={"state": before},
                after={"state": state},
                why=why,
                shift_id=shift_id,
                db=db,
            )
        db.flush()
        return board_out(row, db)


def reopen(dsn: str, name: str, *, actor: str = "user", why: Optional[str] = None) -> dict:
    """A concluded or stalled board goes back to work."""
    board = get_board(dsn, name)
    target = "open" if board["subject_id"] else "draft"
    if board["state"] not in ("concluded", "stalled", "dropped"):
        return board
    return set_state(dsn, name, target, action="reopen", actor=actor, why=why or "reopened")


def autonomy_of(cfg: Any, board: dict[str, Any]) -> str:
    """The board's autonomy, or the global ``boards.autonomy`` default."""
    default = getattr(getattr(cfg, "boards", None), "autonomy", "full") or "full"
    return board.get("autonomy") or default


def delete_board(dsn: str, name: str) -> dict[str, Any]:
    if name == "items":
        raise BrainmapError("The Items board is built in.")
    m = _models()
    with _session(dsn) as db:
        row = _row(db, name)
        for p in db.scalars(
            select(m.PortalBoardProposal).where(m.PortalBoardProposal.board == name)
        ):
            db.delete(p)
        if row.chat_id:
            chat = db.get(m.PortalChat, row.chat_id)
            if chat is not None and chat.origin:
                # The conversation stays as an ordinary chat.
                chat.origin = {**chat.origin, "promoted": True}
        subject_id = row.subject_id
        ledger.delete_board(dsn, name, db=db)
        db.delete(row)
        db.execute(
            delete(m.PortalEntryStyle).where(
                m.PortalEntryStyle.target_kind == "board", m.PortalEntryStyle.target_ref == name
            )
        )
    if subject_id:
        s = subj.get_subject(dsn, subject_id)
        if s is not None and (s.get("fields") or {}).get("board") == name:
            fields = {k: v for k, v in (s.get("fields") or {}).items() if k != "board"}
            subj.update_subject(dsn, subject_id, fields=fields)
    return {"deleted": name}


def add_pins(
    dsn: str, name: str, node_ids: list[str], *, actor: str = "user", why: Optional[str] = None
) -> dict[str, Any]:
    """Put cards straight on the wall (the user placing them, an accepted proposal)."""
    return _move(dsn, name, node_ids, "placed", actor=actor, why=why)


def add_to_tray(
    dsn: str,
    name: str,
    node_ids: list[str],
    *,
    actor: str = "user",
    added_by: Optional[str] = None,
    why: Optional[str] = None,
) -> dict[str, Any]:
    """The one entry for every drop: cards wait in the tray until they are sorted.

    A card already on the wall stays there; a discarded card dropped again by
    the user comes back to the tray.
    """
    return _move(
        dsn,
        name,
        node_ids,
        "tray",
        actor=actor,
        added_by=added_by,
        why=why,
        keep_placed=True,
        keep_discarded=actor != "user",
    )


def sort_tray(
    dsn: str, name: str, node_ids: list[str], to: str, *, why: Optional[str] = None
) -> dict[str, Any]:
    """The user sorting: ``place`` on the wall, ``discard`` with a reason, or back to ``tray``."""
    state = {"place": "placed", "discard": "discarded", "tray": "tray"}.get(to)
    if state is None:
        raise BrainmapError("to must be place, discard or tray")
    action = "restore" if state == "tray" else None
    return _move(dsn, name, node_ids, state, action=action, why=why)


def _move(
    dsn: str,
    name: str,
    node_ids: list[str],
    state: str,
    *,
    actor: str = "user",
    action: Optional[str] = None,
    added_by: Optional[str] = None,
    why: Optional[str] = None,
    keep_placed: bool = False,
    keep_discarded: bool = False,
) -> dict[str, Any]:
    ids = [i for i in _clean_ids(node_ids) if not i.startswith(("prop:", "note:"))]
    with _session(dsn) as db:
        row = _row(db, name)
        if row.kind == "items":
            raise BrainmapError("The Items board shows open Items; make a board to pin cards.")
        written = ledger.set_state(
            dsn,
            name,
            ids,
            state,
            actor=actor,
            action=action,
            added_by=added_by,
            why=why,
            keep_placed=keep_placed,
            keep_discarded=keep_discarded,
            db=db,
        )
        if written:
            row.updated_at = _now()
        db.flush()
        out = board_out(row, db)
        out["changed"] = [w["target_ref"] for w in written]
    if written and actor == "user":
        # Phase 5: the user overruling a shift's call is a lesson.
        try:
            from pawn_server.core import board_learn  # noqa: PLC0415

            board_learn.on_user_move(dsn, name, out["changed"], state)
        except Exception as exc:  # noqa: BLE001 — never fails the move
            logger.info("no label for the move on %s: %s", name, exc)
    return out


def remove_nodes(dsn: str, name: str, node_ids: list[str]) -> dict[str, Any]:
    ids = _clean_ids(node_ids)
    props = [i[5:] for i in ids if i.startswith("prop:")]
    for pid in props:
        try:
            _set_proposal_status(dsn, name, pid, "rejected")
        except BrainmapError:
            pass
    with _session(dsn) as db:
        row = _row(db, name)
        if row.kind == "items":
            raise BrainmapError("The Items board shows open Items; triage them instead.")
        notes = {f"note:{n['id']}": n for n in row.notes or []}
        row.notes = [n for n in row.notes or [] if f"note:{n['id']}" not in ids]
        for nid in ids:
            if nid in notes:
                ledger.log(
                    dsn, name, "note_remove", target_ref=nid, before={"note": notes[nid]}, db=db
                )
        rest = [i for i in ids if not i.startswith("prop:") and i not in notes]
        ledger.set_state(
            dsn, name, rest, "discarded", action="remove", why="taken off by you", db=db
        )
        row.updated_at = _now()
        db.flush()
        return board_out(row, db)


def mark_seen(dsn: str, name: str) -> dict[str, Any]:
    with _session(dsn) as db:
        row = _row(db, name)
        row.seen_at = _now()
        db.flush()
        return board_out(row, db)


def ensure_chat(dsn: str, name: str) -> dict[str, Any]:
    """The board's chat, created on first use (origin ``{kind: board, ref}``)."""
    from pawn_server.core.portal_api import _chat_out, new_chat  # noqa: PLC0415

    m = _models()
    with _session(dsn) as db:
        row = _row(db, name)
        if row.chat_id:
            chat = db.get(m.PortalChat, row.chat_id)
            if chat is not None:
                return _chat_out(chat)
        chat = new_chat(
            db,
            title=f"Board: {row.title or name}"[:200],
            origin={"kind": "board", "ref": name, "quote": row.title or name},
        )
        row.chat_id = chat.id
        db.flush()
        return _chat_out(chat)


def board_for_origin(origin: Optional[dict[str, Any]]) -> Optional[str]:
    """Board name a chat belongs to (board chat, or a chat a board was made from)."""
    if not origin:
        return None
    if origin.get("board"):
        return str(origin["board"])
    if origin.get("kind") == "board" and origin.get("ref") and not origin.get("promoted"):
        return str(origin["ref"])
    return None


# ── notes (accepted note cards) ──────────────────────────────────────────────


def add_note(
    dsn: str,
    name: str,
    *,
    title: str,
    body: str = "",
    sources: Optional[list[str]] = None,
    note_id: Optional[str] = None,
    actor: str = "user",
) -> dict[str, Any]:
    note = {
        "id": note_id or uuid.uuid4().hex[:12],
        "title": " ".join((title or "").split())[:200] or "Note",
        "body": (body or "").strip()[:4000],
        "sources": _clean_ids(sources or []),
        "created_at": _iso(_now()),
    }
    with _session(dsn) as db:
        row = _row(db, name)
        if row.kind == "items":
            raise BrainmapError("Make a board to keep note cards.")
        row.notes = list(row.notes or []) + [note]
        row.updated_at = _now()
        ledger.log(
            dsn,
            name,
            "note_add",
            actor=actor,
            target_ref=f"note:{note['id']}",
            after={"note": note},
            why=note["title"],
            db=db,
        )
        db.flush()
    return note


def drop_note(dsn: str, name: str, note_id: str) -> None:
    """Take a note card off (undo of ``note_add``; not logged again)."""
    with _session(dsn) as db:
        row = _row(db, name)
        row.notes = [n for n in row.notes or [] if n.get("id") != note_id]
        row.updated_at = _now()


def restore_note(dsn: str, name: str, note: dict[str, Any]) -> None:
    """Put a removed note card back (undo of ``note_remove``)."""
    if not note.get("id"):
        return
    with _session(dsn) as db:
        row = _row(db, name)
        if not any(n.get("id") == note["id"] for n in row.notes or []):
            row.notes = list(row.notes or []) + [note]
            row.updated_at = _now()


def tie_note(dsn: str, name: str, frm: str, to: str) -> dict[str, Any]:
    note_end, other = (frm, to) if frm.startswith("note:") else (to, frm)
    if other.startswith("note:"):
        raise BrainmapError("Two notes make a list: lasso them instead.")
    nid = note_end[5:]
    with _session(dsn) as db:
        row = _row(db, name)
        notes = [dict(n) for n in row.notes or []]
        for n in notes:
            if n["id"] == nid:
                if other in n.get("sources", []):
                    raise BrainmapError("Already tied.", 409)
                n["sources"] = list(n.get("sources", [])) + [other]
                break
        else:
            raise BrainmapError("no such note", 404)
        row.notes = [dict(n) for n in notes]
        row.updated_at = _now()
        db.flush()
    eid = f"notesrc:{nid}:{other}"
    return {
        "edge": bm._edge(eid, note_end, other, "mentions", "user", cuttable=True),
        "receipt": "Pinned the note to it.",
    }


def cut_note_source(dsn: str, name: str, edge_id: str) -> dict[str, Any]:
    _, nid, other = edge_id.split(":", 2)
    with _session(dsn) as db:
        row = _row(db, name)
        notes = [dict(n) for n in row.notes or []]
        for n in notes:
            if n["id"] == nid:
                n["sources"] = [s for s in n.get("sources", []) if s != other]
        row.notes = notes
        row.updated_at = _now()
        db.flush()
    return {"receipt": "Unpinned."}


# ── proposals ────────────────────────────────────────────────────────────────


def proposal_out(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "board": row.board,
        "chat_id": row.chat_id,
        "run_id": row.run_id,
        "origin": row.origin,
        "kind": row.kind,
        "payload": row.payload or {},
        "status": row.status,
        "created_at": _iso(row.created_at),
        "decided_at": _iso(row.decided_at),
    }


def propose(
    dsn: str,
    name: str,
    kind: str,
    payload: dict[str, Any],
    *,
    run_id: Optional[str] = None,
    origin: str = "chat",
) -> dict[str, Any]:
    if kind not in PROPOSAL_KINDS:
        raise BrainmapError(f"kind must be one of {', '.join(PROPOSAL_KINDS)}")
    m = _models()
    with _session(dsn) as db:
        row = _row(db, name)
        # The same open proposal twice is one ghost.
        for p in db.scalars(
            select(m.PortalBoardProposal).where(
                m.PortalBoardProposal.board == name,
                m.PortalBoardProposal.status == "proposed",
                m.PortalBoardProposal.kind == kind,
            )
        ):
            if _same_payload(kind, p.payload or {}, payload):
                return proposal_out(p)
        prop = m.PortalBoardProposal(
            id=uuid.uuid4().hex[:12],
            board=name,
            chat_id=row.chat_id,
            run_id=run_id,
            origin=origin,
            kind=kind,
            payload=payload,
            status="proposed",
            created_at=_now(),
        )
        db.add(prop)
        db.flush()
        return proposal_out(prop)


def _same_payload(kind: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    if kind == "string":
        return {a.get("from"), a.get("to")} == {b.get("from"), b.get("to")}
    if kind == "pin":
        return a.get("node") == b.get("node")
    return (a.get("title") or "").strip().lower() == (b.get("title") or "").strip().lower()


def list_proposals(
    dsn: str,
    name: str,
    *,
    status: Optional[str] = "proposed",
    run_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    m = _models()
    with _session(dsn) as db:
        stmt = select(m.PortalBoardProposal).where(m.PortalBoardProposal.board == name)
        if status:
            stmt = stmt.where(m.PortalBoardProposal.status == status)
        if run_id:
            stmt = stmt.where(m.PortalBoardProposal.run_id == run_id)
        rows = db.scalars(stmt.order_by(m.PortalBoardProposal.created_at)).all()
        return [proposal_out(r) for r in rows]


def proposals_for_run(dsn: str, run_id: str) -> list[dict[str, Any]]:
    m = _models()
    with _session(dsn) as db:
        rows = db.scalars(
            select(m.PortalBoardProposal).where(m.PortalBoardProposal.run_id == run_id)
        ).all()
        return [proposal_out(r) for r in rows]


def _set_proposal_status(dsn: str, name: str, pid: str, status: str) -> dict[str, Any]:
    m = _models()
    with _session(dsn) as db:
        row = db.get(m.PortalBoardProposal, pid)
        if row is None or row.board != name:
            raise BrainmapError("no such proposal", 404)
        if row.status != "proposed":
            raise BrainmapError(f"Already {row.status}.", 409)
        row.status = status
        row.decided_at = _now()
        db.flush()
        return proposal_out(row)


def _get_proposal(dsn: str, name: str, pid: str) -> dict[str, Any]:
    m = _models()
    with _session(dsn) as db:
        row = db.get(m.PortalBoardProposal, pid)
        if row is None or row.board != name:
            raise BrainmapError("no such proposal", 404)
        if row.status != "proposed":
            raise BrainmapError(f"Already {row.status}.", 409)
        return proposal_out(row)


def decide_proposal(
    cfg: Any, name: str, pid: str, verdict: str, *, store: Any = None
) -> dict[str, Any]:
    """Accept (through the gesture code) or burn one proposal."""
    if verdict in ("confirm", "accept", "approve"):
        verdict = "accept"
    elif verdict in ("snip", "reject", "dismiss", "burn"):
        verdict = "reject"
    else:
        raise BrainmapError("verdict must be accept or reject")
    dsn = cfg.db_dsn
    prop = _get_proposal(dsn, name, pid)
    kind, p = prop["kind"], prop["payload"]
    receipt = "Burned. Pawn will learn from it."
    if verdict == "reject":
        if kind == "string":
            _reject_string_label(cfg, p)
        _set_proposal_status(dsn, name, pid, "rejected")
        ledger.log(
            dsn, name, "proposal_reject", target_ref=f"prop:{pid}", before={"kind": kind, **p}
        )
        return {"receipt": receipt, "proposal": {**prop, "status": "rejected"}}
    board = get_board(dsn, name)
    if kind == "string":
        frm, to = str(p.get("from") or ""), str(p.get("to") or "")
        if frm.startswith("note:") or to.startswith("note:"):
            receipt = tie_note(dsn, name, frm, to)["receipt"]
        elif frm.startswith("wire:") or to.startswith("wire:"):
            try:
                receipt = tie_wire(dsn, name, frm, to, str(p.get("role") or ""))["receipt"]
            except BrainmapError as exc:
                if exc.status != 409:
                    raise
                receipt = "Already tied."
        else:
            role = str(p.get("role") or "")
            if role not in bm.LINK_ROLES:
                role = "mentions"
            try:
                receipt = bm.tie(cfg, frm, to, role, surface=SURFACE)["receipt"]
            except BrainmapError as exc:
                if exc.status != 409:  # already tied: accepting is a no-op
                    raise
                receipt = "Already tied."
    elif kind == "card":
        add_note(
            dsn,
            name,
            title=str(p.get("title") or ""),
            body=str(p.get("body") or ""),
            sources=list(p.get("sources") or []),
            note_id=pid,
        )
        receipt = "Pinned the note."
    elif kind == "group":
        res = bm.lasso(
            cfg,
            list(p.get("nodes") or []),
            title=str(p.get("title") or ""),
            store=store,
            surface=SURFACE,
        )
        if board["kind"] != "items":
            add_pins(dsn, name, [res["subject"]["id"]])
        receipt = f"Grouped under “{res['subject']['title']}”."
    elif kind == "pin":
        add_pins(dsn, name, [str(p.get("node") or "")])
        receipt = "Pinned."
    _set_proposal_status(dsn, name, pid, "accepted")
    ledger.log(
        dsn,
        name,
        "proposal_accept",
        target_ref=f"prop:{pid}",
        after={"kind": kind, **p},
        why=receipt,
    )
    return {"receipt": receipt, "proposal": {**prop, "status": "accepted"}}


def _reject_string_label(cfg: Any, p: dict[str, Any]) -> None:
    """A burned obs ↔ subject string is a ``link`` reject, like a snipped ghost."""
    try:
        a = bm._resolve(cfg.db_dsn, str(p.get("from") or ""))
        b = bm._resolve(cfg.db_dsn, str(p.get("to") or ""))
    except BrainmapError:
        return
    if {a[0], b[0]} != {"obs", "subject"}:
        return
    oid, sid = (a[1], b[1]) if a[0] == "obs" else (b[1], a[1])
    subject = subj.get_subject(cfg.db_dsn, sid)
    obs = bm._observations(cfg.db_dsn, [oid]).get(oid)
    if subject is None or obs is None:
        return
    labels.record_link_label(
        cfg,
        subject=subject,
        observation=obs,
        verdict="reject",
        surface=SURFACE,
        role=str(p.get("role") or "suggested"),
    )


# ── building ─────────────────────────────────────────────────────────────────


class _Assembly:
    """Nodes and edges of one board as they are collected."""

    def __init__(self, cfg: Any, hidden: set[str], *, include_muted: bool = False) -> None:
        self.cfg = cfg
        self.dsn = cfg.db_dsn
        self.hidden = hidden
        self.include_muted = include_muted
        self.obs_statuses: tuple[str, ...] = ("live", "muted") if include_muted else ("live",)
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        self.obs_owner: dict[str, str] = {}  # observation id → node id
        self.subject_ids: list[str] = []
        self._open_items: Optional[list[dict[str, Any]]] = None
        self._owner_of: Optional[dict[str, dict[str, Any]]] = None

    def full(self) -> bool:
        return len(self.nodes) >= MAX_NODES

    def owner_of(self) -> dict[str, dict[str, Any]]:
        if self._owner_of is None:
            self._open_items = itemdb.list_open_items(self.dsn)
            self._owner_of = {}
            for item in self._open_items:
                for oid in bm._item_obs_ids(item):
                    self._owner_of.setdefault(oid, item)
        return self._owner_of

    def add_item(self, item: dict[str, Any]) -> None:
        nid = f"item:{item['id']}"
        if nid in self.hidden or nid in self.nodes or self.full():
            return
        node = bm.item_node(item)
        self.nodes[nid] = node
        for oid in bm._item_obs_ids(item):
            self.obs_owner.setdefault(oid, nid)
        bm.add_item_context(self.nodes, self.edges, item)
        for k in [k for k in self.nodes if k in self.hidden]:
            self.nodes.pop(k, None)

    def add_observations(self, oids: Iterable[str]) -> None:
        want = [o for o in dict.fromkeys(oids) if o and f"obs:{o}" not in self.hidden]
        owners = self.owner_of()
        loose = []
        for oid in want:
            item = owners.get(oid)
            if item is not None:
                self.add_item(item)
            else:
                loose.append(oid)
        for oid, o in bm._observations(self.dsn, loose).items():
            if o["status"] not in self.obs_statuses or self.full():
                continue
            nid = f"obs:{oid}"
            self.nodes[nid] = bm.obs_node(o)
            self.obs_owner.setdefault(oid, nid)

    def add_subject_ids(self, ids: Iterable[str]) -> None:
        for sid in ids:
            if sid and sid not in self.subject_ids and f"subject:{sid}" not in self.hidden:
                self.subject_ids.append(sid)

    def add_ref(self, node_id: str, notes: dict[str, dict[str, Any]]) -> None:
        kind, _, ref = node_id.partition(":")
        if not ref or node_id in self.hidden:
            return
        if kind == "item":
            item = itemdb.get_item(self.dsn, ref)
            if item is not None:
                self.add_item(item)
        elif kind == "subject":
            self.add_subject_ids([ref])
        elif kind == "obs":
            self.add_observations([ref])
        elif kind == "person":
            self.nodes.setdefault(
                node_id, {**bm.person_node(ref.replace("-", " ").title()), "id": node_id}
            )
        elif kind == "session":
            self.nodes.setdefault(node_id, bm.session_node(ref))
        elif kind == "note" and ref in notes:
            self.nodes[node_id] = note_node(notes[ref])
        elif kind == "wire":
            self.add_wires([ref])
        elif kind in ("read", "lib", "ann") and not self.full():
            node = _web_card(self.dsn, node_id)
            if node is not None:
                self.nodes[node_id] = node

    def add_wires(self, entry_ids: Iterable[str], pulses: Optional[dict[str, Any]] = None) -> None:
        from pawn_server.core import pulse_feed  # noqa: PLC0415

        want = [e for e in entry_ids if e and f"wire:{e}" not in self.hidden]
        found = pulse_feed.entries_by_id(
            self.dsn, [e for e in want if f"wire:{e}" not in self.nodes]
        )
        for eid, entry in found.items():
            if self.full():
                return
            self.nodes[f"wire:{eid}"] = wire_node(entry, (pulses or {}).get(entry["pulse_id"]))


def _pulse_names(dsn: str, ids: Iterable[str]) -> dict[str, Any]:
    from pawn_server.core import pulses as pulses_mod  # noqa: PLC0415

    out: dict[str, Any] = {}
    for pid in dict.fromkeys(ids):
        try:
            out[pid] = pulses_mod.get_pulse(dsn, pid)
        except Exception:  # noqa: BLE001 — deleted pulse
            continue
    return out


def wire_node(entry: dict[str, Any], pulse: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """A pulse entry on a board: external information, read-only, linked."""
    from pawn_server.core.pulse_feed import entry_line, entry_link, entry_title  # noqa: PLC0415

    display = (pulse or {}).get("display")
    data = entry["data"]
    status = "alert" if entry.get("alerted_at") else "new" if not entry.get("read") else "active"
    return {
        "id": f"wire:{entry['id']}",
        "kind": "wire",
        "title": entry_title(data, display)[:200],
        "body": entry_line(data, display),
        "quote": None,
        "status": status,
        "origin": "pulse",
        "proposed": False,
        "meta": {
            "pulse_id": entry["pulse_id"],
            "pulse_name": (pulse or {}).get("name"),
            "entry_key": entry["key"],
            "url": entry_link(data, display),
            "first_seen_at": entry.get("first_seen_at"),
            "alerted_at": entry.get("alerted_at"),
            "read": entry.get("read"),
            "saved": entry.get("saved"),
            "fields": {k: v for k, v in data.items() if not isinstance(v, (dict, list))},
            "history": entry.get("history") or [],
        },
        "actions": ["pin", "remove"],
    }


def _seed_pulses(a: _Assembly, name: str) -> None:
    """Wire cards from the pulses this board subscribes to."""
    from pawn_server.core import pulse_feed, pulse_subs  # noqa: PLC0415

    ids = pulse_subs.board_pulses(a.dsn, name)
    if not ids:
        return
    pulses = _pulse_names(a.dsn, ids)
    for pid in pulses:
        entries = pulse_feed.wire_entries(a.dsn, pid, limit=WIRE_PER_PULSE)
        a.add_wires([e["id"] for e in entries], pulses)


def _wire_links(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [w for w in spec.get("wires") or [] if isinstance(w, dict) and w.get("from")]


def tie_wire(dsn: str, name: str, frm: str, to: str, role: str = "mentions") -> dict[str, Any]:
    """A string from a wire card: kept on the board (the card gets pinned)."""
    wire, other = (frm, to) if frm.startswith("wire:") else (to, frm)
    if other.startswith("wire:"):
        raise BrainmapError("Two wire cards: tie each one to what it is about instead.")
    if role not in bm.LINK_ROLES:
        role = "mentions"
    with _session(dsn) as db:
        row = _row(db, name)
        if row.kind == "items":
            raise BrainmapError("The Items board shows open Items; make a board to pin cards.")
        spec = dict(row.spec or {})
        links = _wire_links(spec)
        if any(w["from"] == wire and w["to"] == other for w in links):
            raise BrainmapError("Already tied.", 409)
        spec["wires"] = links + [
            {"from": wire, "to": other, "role": role, "at": _now().isoformat()}
        ]
        row.spec = spec
        ledger.set_state(
            dsn,
            name,
            [i for i in (wire, other) if not i.startswith("note:")],
            "placed",
            keep_discarded=True,
            why="tied to a wire card",
            db=db,
        )
        row.updated_at = _now()
        db.flush()
    eid = f"wirelink:{wire[5:]}:{other}"
    return {
        "edge": bm._edge(eid, wire, other, role, "user", cuttable=True),
        "receipt": "Tied the wire card.",
    }


def cut_wire(dsn: str, name: str, edge_id: str) -> dict[str, Any]:
    _, entry_id, other = edge_id.split(":", 2)
    with _session(dsn) as db:
        row = _row(db, name)
        spec = dict(row.spec or {})
        spec["wires"] = [
            w
            for w in _wire_links(spec)
            if not (w["from"] == f"wire:{entry_id}" and w["to"] == other)
        ]
        row.spec = spec
        row.updated_at = _now()
        db.flush()
    return {"receipt": "Cut."}


def note_node(n: dict[str, Any], *, proposal: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    nid = f"prop:{proposal['id']}" if proposal else f"note:{n['id']}"
    return {
        "id": nid,
        "kind": "note",
        "title": n.get("title") or "Note",
        "body": n.get("body") or None,
        "quote": None,
        "status": "proposed" if proposal else "active",
        "origin": proposal["origin"] if proposal else "user",
        "proposed": bool(proposal),
        "meta": {
            "note_id": None if proposal else n["id"],
            "created_at": None if proposal else n.get("created_at"),
            "proposal_id": proposal["id"] if proposal else None,
            "sources": list(n.get("sources") or []),
            "reason": (proposal or {}).get("payload", {}).get("reason"),
        },
        "actions": ["accept", "dismiss"] if proposal else ["remove"],
    }


def _evidence_obs(
    dsn: str,
    subject_ids: list[str],
    per_subject: int = 25,
    statuses: tuple[str, ...] = ("live",),
) -> list[str]:
    out: list[str] = []
    if not subject_ids:
        return out
    with _get_session(dsn) as db:
        for sid in subject_ids:
            rows = db.execute(
                select(EmLink.observation_id)
                .join(EmObservation, EmObservation.id == EmLink.observation_id)
                .where(EmLink.subject_id == sid, EmObservation.status.in_(statuses))
                .order_by(EmLink.created_at.desc())
                .limit(per_subject)
            ).all()
            out += [r[0] for r in rows]
    return out


def _children(dsn: str, subject_ids: list[str]) -> list[dict[str, Any]]:
    ids = set(subject_ids)
    if not ids:
        return []
    return [
        s
        for s in subj.list_subjects(dsn)
        if s.get("parent_id") in ids and s.get("status") not in ("dismissed", "expired", "muted")
    ]


def _seed_lens(a: _Assembly, spec: dict[str, Any]) -> None:
    dsn, cfg = a.dsn, a.cfg
    days = int(spec.get("days") or 120)
    muted = ("muted",) if a.include_muted else ()
    # Subjects named, by kind/status, or near the query.
    sids = list(spec.get("subject_ids") or [])
    if spec.get("subject_kinds") or spec.get("subject_statuses"):
        found = subj.list_subjects(
            dsn,
            kinds=spec.get("subject_kinds") or None,
            statuses=spec.get("subject_statuses") or (*subj.OPEN_STATUSES, *muted),
        )
        sids += [s["id"] for s in found[:60]]
    q = (spec.get("q") or "").strip()
    q_vec = (labels.embed_many(cfg, [q]) or [None])[0] if q else None
    if q_vec is not None:
        hubs = [
            s
            for s in subj.list_subjects(dsn, kinds=bm.HUB_KINDS, statuses=subj.OPEN_STATUSES)
            if s.get("centroid") is not None
        ]
        sids += [s["id"] for d, s in subj.nearest(q_vec, hubs)[:12] if d <= LENS_DISTANCE]
    if sids and bm.emergence_enabled(cfg):
        children = _children(dsn, sids)
        a.add_subject_ids(sids + [c["id"] for c in children])
        a.add_observations(_evidence_obs(dsn, sids, statuses=a.obs_statuses))
    # Items by kind / person / source / goal thread.
    item_filters = any(spec.get(k) for k in ("item_kinds", "people", "sources", "threads"))
    if item_filters or spec.get("item_statuses"):
        items = itemdb.list_items(
            dsn,
            statuses=spec.get("item_statuses") or [*itemdb.ACTIVE_STATUSES, *muted],
            limit=400,
        )
        kinds = set(spec.get("item_kinds") or [])
        people = {p.lower() for p in spec.get("people") or []}
        sources = set(spec.get("sources") or [])
        threads = {subj.slugify(t) for t in spec.get("threads") or []}
        for item in items:
            if kinds and item.get("kind") not in kinds:
                continue
            if people and (item.get("owner") or "").strip().lower() not in people:
                continue
            if sources and item.get("source_ref") not in sources:
                continue
            if threads and subj.slugify(item.get("thread") or "") not in threads:
                continue
            a.add_item(item)
    # Observations near the query.
    if q_vec is not None and bm.emergence_enabled(cfg):
        pool = subj.recent_observations(dsn, days=days, limit=3000, statuses=a.obs_statuses)
        a.add_observations(
            o["id"]
            for d, o in subj.nearest(q_vec, pool, key="embedding")[:30]
            if d <= LENS_DISTANCE
        )
    if q and q_vec is None:
        # No embeddings: fall back to a text match on Items.
        for item in itemdb.list_items(dsn, statuses=[*itemdb.OPEN_STATUSES, *muted], q=q, limit=60):
            a.add_item(item)


def lens_matches(cfg: Any, spec: dict[str, Any]) -> list[str]:
    """The cards a lens query finds now: items, subjects and loose observations."""
    a = _Assembly(cfg, set(), include_muted=bool(spec.get("include_muted")))
    _seed_lens(a, spec)
    refs = [nid for nid, n in a.nodes.items() if n["kind"] not in ("person", "session")]
    return refs + [f"subject:{sid}" for sid in a.subject_ids]


def refresh_lens(
    cfg: Any, name: str, *, board: Optional[dict[str, Any]] = None, force: bool = False
) -> list[str]:
    """Drop a lens's new matches into the tray (at most every ``LENS_REFRESH``).

    Matches already on the wall or discarded stay where they are. A lens made
    before the ledger (``spec.legacy_place``, set by migration 0049) puts its
    first matches straight on the wall, so it looks as it did. Returns the refs
    that moved.
    """
    dsn = cfg.db_dsn
    board = board or get_board(dsn, name)
    if board["kind"] != "lens":
        return []
    last = _parse_time(board.get("refreshed_at"))
    if not force and last is not None and _now() - last < LENS_REFRESH:
        return []
    spec = dict(board["spec"] or {})
    matches = lens_matches(cfg, spec)
    q = (spec.get("q") or "").strip()
    why = f"matched the lens “{q[:80]}”" if q else "matched the lens"
    if spec.pop("legacy_place", None):
        written = ledger.set_state(
            dsn,
            name,
            matches,
            "placed",
            actor="pawn",
            added_by="lens",
            why=why,
            keep_discarded=True,
        )
    else:
        written = ledger.set_state(
            dsn,
            name,
            matches,
            "tray",
            actor="pawn",
            added_by="lens",
            why=why,
            keep_placed=True,
            keep_discarded=True,
        )
    with _session(dsn) as db:
        row = _row(db, name)
        row.refreshed_at = _now()
        if (row.spec or {}).get("legacy_place"):
            row.spec = spec
    return [w["target_ref"] for w in written]


def _seed_question(a: _Assembly, subject_id: str) -> None:
    s = subj.get_subject(a.dsn, subject_id)
    if s is None:
        return
    children = _children(a.dsn, [subject_id])
    a.add_subject_ids([subject_id] + [c["id"] for c in children])
    a.add_observations(_evidence_obs(a.dsn, [subject_id], per_subject=60))
    hyp_ids = [c["id"] for c in children if c["kind"] == "hypothesis"]
    a.add_observations(_evidence_obs(a.dsn, hyp_ids, per_subject=6))


def build(
    cfg: Any,
    name: str,
    *,
    focus: str = "",
    limit: int = 150,
    include_muted: Optional[bool] = None,
) -> dict[str, Any]:
    """The graph of one user board, in the shape of :func:`brainmap.build_items_board`.

    Muted material stays off unless the lens spec sets ``include_muted`` or the
    caller passes *include_muted* (the agent's ``board_read --include-muted``).
    """
    dsn = cfg.db_dsn
    board = get_board(dsn, name)
    if board["kind"] == "items":
        return bm.build_board(cfg, "items", focus=focus, limit=limit)
    if board["kind"] == "lens" and refresh_lens(cfg, name, board=board):
        board = get_board(dsn, name)
    enabled = bm.emergence_enabled(cfg)
    # Off the wall: what was discarded, and what waits in the tray.
    hidden = set(board["hidden"]) | set(board["tray"]) | set(board.get("merged") or [])
    notes = {n["id"]: n for n in board["notes"]}
    spec = board["spec"] or {}
    if include_muted is None:
        include_muted = bool(spec.get("include_muted"))
    a = _Assembly(cfg, hidden, include_muted=include_muted)
    if board["kind"] == "question" and board["subject_id"]:
        _seed_question(a, board["subject_id"])
    _seed_pulses(a, name)
    for nid in board["pins"]:
        a.add_ref(nid, notes)
    for n in notes.values():
        a.nodes[f"note:{n['id']}"] = note_node(n)
    if focus and focus not in a.nodes:
        a.add_ref(focus, notes)

    links: list[dict[str, Any]] = []
    suggestions: list[dict[str, Any]] = []
    if enabled:
        links = bm._links_for(dsn, a.obs_owner, a.obs_statuses)
        if spec.get("expand", True):
            # One hop: what the cards' observations feed.
            a.add_subject_ids(lk["subject_id"] for lk in links)
        subjects = bm._subjects_by_id(dsn, a.subject_ids) if a.subject_ids else {}
        subjects = {
            k: v
            for k, v in subjects.items()
            if v.get("status") != "dismissed"
            and (include_muted or v.get("status") != "muted")
            and f"subject:{k}" not in hidden
            and (k in a.subject_ids or spec.get("expand", True))
        }
        counts = bm._evidence_counts(dsn, subjects)
        for s in subjects.values():
            n = bm.subject_node(s, evidence_count=counts.get(s["id"], 0), enabled=enabled)
            a.nodes[n["id"]] = n
            parent = s.get("parent_id")
            if parent and parent in subjects:
                a.edges[f"parent:{s['id']}"] = bm._edge(
                    f"parent:{s['id']}",
                    n["id"],
                    f"subject:{parent}",
                    "parent",
                    "pawn",
                    cuttable=True,
                )
        for lk in links:
            frm = a.obs_owner.get(lk["observation_id"])
            to = f"subject:{lk['subject_id']}"
            if not frm or to not in a.nodes or frm not in a.nodes:
                continue
            if any(e["from"] == frm and e["to"] == to for e in a.edges.values()):
                continue
            a.edges[f"link:{lk['id']}"] = bm._edge(
                f"link:{lk['id']}",
                frm,
                to,
                lk["role"],
                bm._by(lk["linked_by"]),
                cuttable=True,
                score=lk["score"],
                why=lk.get("why"),
            )
        present = set(a.nodes)
        raw = bm._suggestions(
            cfg, {o: n for o, n in a.obs_owner.items() if n in a.nodes}, links, a.nodes
        )
        for k in set(a.nodes) - present:
            a.nodes.pop(k, None)
        suggestions = [s for s in raw if s["to"] in present]
    # Person and session cards only stay if something on the board ties to them.
    for nid, n in list(a.nodes.items()):
        if n["kind"] in ("person", "session") and nid not in board["pins"]:
            if not any(e["to"] == nid or e["from"] == nid for e in a.edges.values()):
                a.nodes.pop(nid, None)
    for n in notes.values():
        for src in n.get("sources") or []:
            if src in a.nodes:
                eid = f"notesrc:{n['id']}:{src}"
                a.edges[eid] = bm._edge(
                    eid, f"note:{n['id']}", src, "mentions", "user", cuttable=True
                )
    for w in _wire_links(spec):
        if w["from"] in a.nodes and w["to"] in a.nodes:
            eid = f"wirelink:{w['from'][5:]}:{w['to']}"
            a.edges[eid] = bm._edge(
                eid, w["from"], w["to"], w.get("role") or "mentions", "user", cuttable=True
            )
    _add_ratings(a, name)
    proposals = list_proposals(dsn, name)
    _add_proposals(a, proposals, suggestions, notes)
    _mark_new(a, board, links)
    bm.annotate_why(a.nodes, a.edges.values())
    _add_merged(a, name, notes)
    _add_also_on(a, name)
    aliases = _stack(a, keep=[*board["pins"], focus])
    if aliases:
        suggestions[:] = board_stack.remap(suggestions, aliases)
    nodes = list(a.nodes.values())
    truncated = len(nodes) > limit * 2 or len(a.nodes) >= MAX_NODES
    return {
        "board": name,
        "meta": {
            "name": name,
            "title": board["title"],
            "kind": board["kind"],
            "state": board["state"],
            "tray_count": board["tray_count"],
            "view": board["view"],
            "verdict": board["verdict"],
            "autonomy": board["autonomy"],
            # What Pawn (or a lens) did since the user last looked, by action.
            "since": ledger.since(dsn, name, board["seen_at"]),
            "chat_id": board["chat_id"],
            "subject_id": board["subject_id"],
            "seen_at": board["seen_at"],
            "spec": spec,
        },
        "nodes": nodes,
        "edges": list(a.edges.values()),
        "suggestions": suggestions,
        "proposals": proposals,
        "aliases": aliases,
        "emergence_enabled": enabled,
        "truncated": truncated,
    }


def wall(cfg: Any) -> dict[str, Any]:
    """The case wall (phase 5): one tile per live board, and the strings
    between boards that share cards on their walls."""
    from pawn_server.core import board_shift  # noqa: PLC0415

    dsn = cfg.db_dsn
    rows = [b for b in list_boards(dsn) if b["kind"] != "items"]
    names = [b["name"] for b in rows]
    m = _models()
    E, S = m.PortalBoardEntry, m.PortalBoardShift
    refs: dict[str, set[str]] = {n: set() for n in names}
    last: dict[str, dict[str, Any]] = {}
    with _session(dsn) as db:
        for ref, board in db.execute(
            select(E.ref, E.board).where(
                E.board.in_(names) if names else E.board.is_(None),
                E.state.in_(("placed", "merged")),
            )
        ).all():
            if not ref.startswith(("note:", "prop:")):
                refs[board].add(ref)
        for r in db.scalars(
            select(S)
            .where(S.board.in_(names) if names else S.board.is_(None))
            .order_by(S.started_at.desc())
        ).all():
            last.setdefault(r.board, board_shift.shift_out(r))
    questions = {}
    for b in rows:
        if b.get("subject_id"):
            s = subj.get_subject(dsn, b["subject_id"])
            if s is not None:
                questions[b["name"]] = s.get("title")
    tiles = []
    for b in rows:
        v = b.get("verdict") or {}
        sh = last.get(b["name"])
        tiles.append(
            {
                "name": b["name"],
                "title": b["title"],
                "kind": b["kind"],
                "state": b["state"],
                "autonomy": autonomy_of(cfg, b),
                "question": questions.get(b["name"]),
                "leading": v.get("leading_title"),
                "confidence": v.get("confidence"),
                "summary": v.get("summary"),
                "ask": v.get("ask") if b["state"] == "stalled" else None,
                "cards": len(refs.get(b["name"]) or ()),
                "tray_count": b["tray_count"],
                "last_shift": (
                    {
                        "status": sh["status"],
                        "trigger": sh["trigger"],
                        "at": sh["ended_at"] or sh["started_at"],
                    }
                    if sh
                    else None
                ),
                "updated_at": b.get("updated_at"),
                "pinned": b.get("pinned"),
            }
        )
    links = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = refs[a] & refs[b]
            if common:
                links.append({"a": a, "b": b, "count": len(common), "refs": sorted(common)[:8]})
    links.sort(key=lambda x: -x["count"])
    return {"boards": tiles, "links": links}


RATING_ROLE = {"for": "evidence_for", "against": "evidence_against", "resolves": "resolves"}


def _add_ratings(a: _Assembly, name: str) -> None:
    """Shift (or user) ratings as strings from a card to a claim, unless a
    string between the two is already there."""
    for r in ledger.ratings(a.dsn, name):
        role = RATING_ROLE.get(r["rating"])
        frm, to = r["ref"], r["claim_ref"]
        if not role or frm not in a.nodes or to not in a.nodes:
            continue
        if any({e["from"], e["to"]} == {frm, to} for e in a.edges.values()):
            continue
        eid = f"rate:{r['id']}"
        a.edges[eid] = bm._edge(
            eid,
            frm,
            to,
            role,
            "pawn" if r["by"] != "user" else "user",
            cuttable=False,
            why=r.get("why"),
        )


def _add_merged(a: _Assembly, name: str, notes: dict[str, dict[str, Any]]) -> None:
    """Cards a shift merged into another are drawn stacked behind it."""
    for e in ledger.entries(a.dsn, name, states=["merged"]):
        host = a.nodes.get(e.get("fact_ref") or "")
        if host is None:
            continue
        try:
            n = _resolve_ghost(a, e["ref"], notes)
        except Exception:
            n = None
        if n is None:
            continue
        meta = host.setdefault("meta", {})
        stack = list(meta.get("stack") or [])
        stack.append(
            {
                "id": n["id"],
                "title": n.get("title") or "",
                "quote": n.get("quote"),
                "speaker": (n.get("meta") or {}).get("speaker"),
                "source_ref": (n.get("meta") or {}).get("source_ref"),
                "start_sec": (n.get("meta") or {}).get("start_sec"),
                "why": e.get("why"),
            }
        )
        meta["stack"] = stack


def shared_refs(dsn: str, refs: Iterable[str], *, exclude: str = "") -> dict[str, list[str]]:
    """``{ref: [board names]}``: other live boards that have the card on the wall."""
    want = [r for r in dict.fromkeys(refs) if r and not r.startswith(("note:", "prop:"))]
    if not want:
        return {}
    m = _models()
    E, B = m.PortalBoardEntry, m.PortalBoard
    with _session(dsn) as db:
        rows = db.execute(
            select(E.ref, E.board)
            .join(B, B.name == E.board)
            .where(
                E.ref.in_(want),
                E.board != exclude,
                E.state.in_(("placed", "merged")),
                B.archived.is_(False),
            )
        ).all()
    out: dict[str, list[str]] = {}
    for ref, board in rows:
        out.setdefault(ref, []).append(board)
    return out


def _add_also_on(a: _Assembly, name: str) -> None:
    """Phase 5: a card that sits on other boards too says so (``meta.also_on``)."""
    shared = shared_refs(a.dsn, a.nodes, exclude=name)
    if not shared:
        return
    titles = {b["name"]: b["title"] for b in list_boards(a.dsn)}
    for ref, names in shared.items():
        node = a.nodes.get(ref)
        if node is None:
            continue
        node.setdefault("meta", {})["also_on"] = [
            {"name": n, "title": titles[n]} for n in names if n in titles
        ][:6]


def _stack(a: _Assembly, *, keep: Iterable[str]) -> dict[str, str]:
    """Fold restated scrap cards into stacks (:mod:`board_stack`)."""
    scraps = {
        n["meta"]["observation_id"]: nid
        for nid, n in a.nodes.items()
        if n.get("kind") == "scrap" and (n.get("meta") or {}).get("observation_id")
    }
    if len(scraps) < 2:
        return {}
    with _get_session(a.dsn) as db:
        rows = db.execute(
            select(EmObservation.id, EmObservation.embedding).where(
                EmObservation.id.in_(list(scraps))
            )
        ).all()
    vectors = {scraps[oid]: vec for oid, vec in rows if vec is not None}
    return board_stack.stack_scraps(a.nodes, a.edges, vectors, keep=[k for k in keep if k])


def tray_cards(
    cfg: Any, name: str, *, state: str = "tray", limit: int = 200
) -> list[dict[str, Any]]:
    """The cards waiting in the tray (or the ``discarded`` pile), newest first.

    Each is the ledger entry plus the card as the board would draw it; a card
    whose source is gone (a deleted item) comes back with ``node: null``.
    """
    if state not in ("tray", "discarded"):
        raise BrainmapError("state must be tray or discarded")
    board = get_board(cfg.db_dsn, name)
    notes = {n["id"]: n for n in board["notes"]}
    rows = ledger.entries(cfg.db_dsn, name, states=[state])
    rows.sort(key=lambda e: e.get("decided_at") or e.get("created_at") or "", reverse=True)
    a = _Assembly(cfg, set(), include_muted=True)
    out = []
    for e in rows[: max(1, min(limit, 500))]:
        try:
            node = _resolve_ghost(a, e["ref"], notes)
        except Exception:  # a broken source must not hide the rest of the tray
            node = None
        out.append({**e, "node": node})
    return out


def _resolve_ghost(
    a: _Assembly, node_id: str, notes: dict[str, dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """A card for a proposed pin, without pulling in its context."""
    kind, _, ref = node_id.partition(":")
    if kind == "item":
        item = itemdb.get_item(a.dsn, ref)
        return bm.item_node(item) if item else None
    if kind == "subject":
        s = subj.get_subject(a.dsn, ref)
        return bm.subject_node(s, enabled=bm.emergence_enabled(a.cfg)) if s else None
    if kind == "obs":
        o = bm._observations(a.dsn, [ref]).get(ref)
        return bm.obs_node(o) if o else None
    if kind == "session":
        return bm.session_node(ref)
    if kind == "person":
        return {**bm.person_node(ref.replace("-", " ").title()), "id": node_id}
    if kind == "wire":
        from pawn_server.core import pulse_feed  # noqa: PLC0415

        entry = pulse_feed.entries_by_id(a.dsn, [ref]).get(ref)
        if entry is None:
            return None
        return wire_node(entry, _pulse_names(a.dsn, [entry["pulse_id"]]).get(entry["pulse_id"]))
    if kind in ("read", "lib", "ann"):
        return _web_card(a.dsn, node_id)
    return None


def _web_card(dsn: str, node_id: str) -> Optional[dict[str, Any]]:
    """A web page a shift read (``read:``) or a saved article (``lib:``)."""
    from pawn_server.core import board_web  # noqa: PLC0415

    kind, _, ref = node_id.partition(":")
    if kind == "read":
        r = board_web.reads_by_id(dsn, [ref]).get(ref)
        return board_web.read_node(r) if r else None
    if kind == "ann":
        return board_web.annotation_node(dsn, ref)
    item = board_web.library_rows(dsn, [ref]).get(ref)
    return board_web.lib_node(item) if item else None


def _add_proposals(
    a: _Assembly,
    proposals: list[dict[str, Any]],
    suggestions: list[dict[str, Any]],
    notes: dict[str, dict[str, Any]],
) -> None:
    for p in proposals:
        pl, pid = p["payload"], p["id"]
        if p["kind"] in ("card", "group"):
            members = list(pl.get("sources") or pl.get("nodes") or [])
            if p["kind"] == "card":
                node = note_node(pl, proposal=p)
            else:
                node = {
                    **note_node(pl, proposal=p),
                    "kind": "thread",
                    "meta": {**note_node(pl, proposal=p)["meta"], "members": members},
                }
            a.nodes[node["id"]] = node
            for src in members:
                if src in a.nodes:
                    eid = f"propsrc:{pid}:{src}"
                    a.edges[eid] = bm._edge(
                        eid,
                        node["id"],
                        src,
                        "mentions" if p["kind"] == "card" else "parent",
                        "pawn",
                        cuttable=False,
                    )
        elif p["kind"] == "pin":
            nid = str(pl.get("node") or "")
            if not nid or nid in a.nodes:
                continue
            ghost = _resolve_ghost(a, nid, notes)
            if ghost is None:
                continue
            a.nodes[nid] = {
                **ghost,
                "proposed": True,
                "meta": {**ghost.get("meta", {}), "proposal_id": pid, "reason": pl.get("reason")},
                "actions": ["accept", "dismiss"],
            }
        elif p["kind"] == "string":
            frm, to = str(pl.get("from") or ""), str(pl.get("to") or "")
            if frm in a.nodes and to in a.nodes:
                suggestions.append(
                    {
                        "id": f"prop:{pid}",
                        "from": frm,
                        "to": to,
                        "role": pl.get("role") or "mentions",
                        "reason": pl.get("reason") or "Proposed in the board chat",
                        "score": None,
                        "by": p["origin"],
                    }
                )


def _mark_new(a: _Assembly, board: dict[str, Any], links: list[dict[str, Any]]) -> None:
    seen = _parse_time(board["seen_at"])
    if seen is None:
        return
    new_nodes: set[str] = set()
    for lk in links:
        eid = f"link:{lk['id']}"
        created = _parse_time(lk.get("created_at"))
        if eid in a.edges and created and created > seen:
            a.edges[eid]["new"] = True
            new_nodes.add(a.edges[eid]["from"])
    for nid, n in a.nodes.items():
        if nid.startswith("note:"):
            created = _parse_time(n.get("meta", {}).get("created_at"))
            if created and created > seen:
                new_nodes.add(nid)
    # Subjects created after the last look (a hypothesis dreamt overnight).
    if a.subject_ids:
        for sid, s in bm._subjects_by_id(a.dsn, [i for i in a.subject_ids]).items():
            created = _parse_time(s.get("created_at"))
            if created and created > seen and f"subject:{sid}" in a.nodes:
                new_nodes.add(f"subject:{sid}")
    for nid in new_nodes:
        if nid in a.nodes:
            a.nodes[nid]["meta"] = {**a.nodes[nid].get("meta", {}), "new": True}


# ── the board as text (board chat context) ───────────────────────────────────


def _card_line(n: dict[str, Any]) -> str:
    meta = n.get("meta") or {}
    bits = [f"[{n['id']}]", n["kind"].upper(), f"“{(n.get('title') or '')[:160]}”"]
    status = n.get("status")
    if status and status not in ("active", "live", "new"):
        bits.append(f"({status})")
    facts = []
    for key in ("owner", "due", "by_when", "speaker", "source_ref", "pulse_name", "url"):
        if meta.get(key):
            facts.append(f"{key}={meta[key]}")
    if n["kind"] == "wire" and meta.get("alerted_at"):
        facts.append("ALERTED")
    if meta.get("momentum") is not None:
        facts.append(
            f"momentum={meta['momentum']:.2f}" if isinstance(meta["momentum"], (int, float)) else ""
        )
    if meta.get("evidence_count"):
        facts.append(f"evidence={meta['evidence_count']}")
    shaky = [
        x["text"][:80]
        for x in meta.get("assumptions") or []
        if x.get("health") in ("weak", "broken")
    ]
    if shaky:
        facts.append("shaky assumptions: " + "; ".join(shaky))
    if meta.get("stack"):
        facts.append(f"restated {len(meta['stack'])} more time(s)")
    if meta.get("also_on"):
        facts.append("also on board(s): " + "; ".join(b["title"][:60] for b in meta["also_on"]))
    if meta.get("new"):
        facts.append("NEW since last look")
    if n.get("proposed"):
        facts.append("PROPOSED (not accepted)")
    line = " ".join(bits)
    if facts:
        line += " — " + ", ".join(f for f in facts if f)
    body = (n.get("quote") or n.get("body") or "").strip().replace("\n", " ")
    if body:
        line += f"\n    > {body[:260]}"
    if meta.get("why"):
        line += f"\n    why here: {str(meta['why'])[:200]}"
    return line


EVIDENCE_SIDE = {
    "evidence_for": "for",
    "evidence_against": "against",
    "contradicts": "against",
    "resolves": "resolves",
}


def case_claims(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """The board's claims with their evidence counts, ranked the ACH way: by
    how much evidence goes against them, then by support. The portal does
    the full Case layout (``portal/src/lib/brainmap/case.ts``)."""
    meta = graph.get("meta") or {}
    qid = f"subject:{meta['subject_id']}" if meta.get("subject_id") else None
    nodes = {n["id"]: n for n in graph.get("nodes") or []}
    children = {
        e["from"] for e in graph.get("edges") or [] if e["role"] == "parent" and e["to"] == qid
    }
    claims = {
        nid: {
            "id": nid,
            "title": n.get("title") or "",
            "proposed": bool(n.get("proposed")),
            "for": 0,
            "against": 0,
        }
        for nid, n in nodes.items()
        if n["kind"] == "hypothesis"
        and (qid is None or nid in children)
        and n.get("status") not in ("dismissed", "expired")
    }
    for e in graph.get("edges") or []:
        side = EVIDENCE_SIDE.get(e["role"])
        if e["to"] in claims and side in ("for", "against"):
            claims[e["to"]][side] += 1
    return sorted(claims.values(), key=lambda c: (c["against"], -c["for"], c["title"]))


def snapshot(
    cfg: Any,
    name: str,
    selection: Optional[list[str]] = None,
    *,
    limit_chars: int = SNAPSHOT_CHARS,
    include_muted: Optional[bool] = None,
) -> str:
    """The board as compact text: selection first, then the rest by degree."""
    graph = (
        build(cfg, name, include_muted=include_muted)
        if name != "items"
        else bm.build_board(cfg, "items")
    )
    meta = graph.get("meta") or {}
    nodes = {n["id"]: n for n in graph["nodes"]}
    degree: dict[str, int] = {k: 0 for k in nodes}
    for e in graph["edges"]:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]] = degree.get(e["to"], 0) + 1
    selected = [i for i in (selection or []) if i in nodes]
    head = [
        f"Board “{meta.get('title') or name}” (id {name}, kind {meta.get('kind') or 'items'}), "
        f"{len(nodes)} cards, {len(graph['edges'])} strings."
    ]
    if meta.get("kind") == "question" and meta.get("subject_id"):
        q = nodes.get(f"subject:{meta['subject_id']}")
        if q:
            head.append(f"The board's question: “{q['title']}” ({q.get('status')}).")
    if meta.get("state") == "draft":
        head.append("It is a draft: it has no question yet.")
    claims = case_claims(graph)
    if claims:
        head.append("Claims (candidate answers to the question), least contradicted first:")
        head += [
            f"- [{c['id']}] “{c['title'][:140]}”: {c['for']} for, {c['against']} against"
            + (" (proposed)" if c["proposed"] else "")
            for c in claims
        ]
    if meta.get("tray_count"):
        head.append(
            f"{meta['tray_count']} more card(s) wait in the tray, not sorted onto the wall yet."
        )
    out = list(head)
    if selected:
        out.append("\nSELECTED by the user (the question is about these):")
        out += [_card_line(nodes[i]) for i in selected]
        sel = set(selected)
        strings = [e for e in graph["edges"] if e["from"] in sel or e["to"] in sel]
        if strings:
            out.append("Strings touching the selection:")
            out += [f"- {e['from']} --{e['role']}--> {e['to']}" for e in strings[:40]]
    rest = sorted((i for i in nodes if i not in selected), key=lambda i: -degree.get(i, 0))
    out.append("\nCards:")
    used = sum(len(x) + 1 for x in out)
    shown = 0
    for i in rest:
        line = _card_line(nodes[i])
        if used + len(line) > limit_chars * 0.7:
            break
        out.append(line)
        used += len(line) + 1
        shown += 1
    if shown < len(rest):
        out.append(
            f"… {len(rest) - shown} more cards (board_read --board {name} --node ID for one)."
        )
    strings = [
        f"- {e['from']} --{e['role']}--> {e['to']}" + (" (NEW)" if e.get("new") else "")
        for e in graph["edges"]
        if e["from"] not in selected and e["to"] not in selected
    ]
    if strings:
        out.append("\nStrings:")
        for s in strings:
            if used + len(s) > limit_chars * 0.9:
                out.append("… more strings")
                break
            out.append(s)
            used += len(s) + 1
    ghosts = graph.get("suggestions") or []
    if ghosts:
        out.append("\nOpen ghost strings (suggested, not accepted):")
        out += [
            f"- {g['from']} ~~{g['role']}~~> {g['to']}: {g.get('reason') or ''}"[:200]
            for g in ghosts[:15]
        ]
    text = "\n".join(out)
    return text[:limit_chars]


def card_detail(cfg: Any, name: str, node_id: str) -> str:
    """One card in depth: its text, its strings, and a subject's evidence."""
    graph = build(cfg, name) if name != "items" else bm.build_board(cfg, "items")
    nodes = {n["id"]: n for n in graph["nodes"]}
    n = nodes.get(node_id)
    if n is None:
        raise BrainmapError(f"{node_id} is not on board {name}", 404)
    lines = [_card_line(n)]
    if n.get("body") and n.get("quote"):
        lines.append(f"Context: {str(n['body'])[:1200]}")
    strings = [e for e in graph["edges"] if node_id in (e["from"], e["to"])]
    if strings:
        lines.append("Strings:")
        for e in strings:
            other = e["to"] if e["from"] == node_id else e["from"]
            title = (nodes.get(other) or {}).get("title", "")
            lines.append(f"- --{e['role']}--> [{other}] “{title[:100]}”")
    kind, _, ref = node_id.partition(":")
    if kind == "subject":
        obs = subj.subject_observations(cfg.db_dsn, ref, limit=30)
        if obs:
            lines.append("Evidence (oldest first):")
            for o in obs:
                when = _iso(o.get("created_at")) or ""
                lines.append(
                    f"- [obs:{o['id']}] ({o.get('role')}) {o.get('text', '')[:200]}"
                    f" — {o.get('speaker_name') or '?'}, {o.get('source_ref') or ''} {when[:10]}"
                )
    return "\n".join(lines)


def post_board_message(
    dsn: str,
    name: str,
    content: str,
    *,
    context: Optional[dict[str, Any]] = None,
    log_action: Optional[str] = None,
    log_why: Optional[str] = None,
) -> Optional[str]:
    """Append an assistant message from Pawn (night note, shift report) to the board chat."""
    from sqlalchemy import func  # noqa: PLC0415

    m = _models()
    chat = ensure_chat(dsn, name)
    with _session(dsn) as db:
        last = db.scalar(
            select(func.max(m.PortalMessage.seq)).where(m.PortalMessage.chat_id == chat["id"])
        )
        now = _now()
        msg = m.PortalMessage(
            id=uuid.uuid4().hex,
            chat_id=chat["id"],
            seq=(last + 1) if last is not None else 0,
            role="assistant",
            content=content,
            context=dict(context or {}),
            created_at=now,
        )
        db.add(msg)
        if log_action:
            why = log_why or content
            ledger.log(
                dsn,
                name,
                log_action,
                actor="pawn",
                why=why.strip()[:500],
                db=db,
                shift_id=(context or {}).get("shift_id"),
            )
        row = db.get(m.PortalChat, chat["id"])
        if row is not None:
            row.last_message_at = now
            row.updated_at = now
        db.flush()
        return msg.id


def post_night_note(
    dsn: str,
    name: str,
    text: str,
    *,
    observation_ids: Optional[list[str]] = None,
    subject_ids: Optional[list[str]] = None,
) -> Optional[str]:
    """Append the night shift's "While you slept" note to the board chat."""
    return post_board_message(
        dsn,
        name,
        f"**While you slept.** {text.strip()}",
        context={
            "night": True,
            "observation_ids": list(observation_ids or []),
            "subject_ids": list(subject_ids or []),
        },
        log_action="night_note",
        log_why=text,
    )
