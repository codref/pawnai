"""What the user's corrections teach the shifts (docs/plans/BOARDS_V2.md, phase 5).

Every piece of shift work is a ``portal_board_log`` row by ``pawn``. It becomes
an ``em_labels`` row (``target_kind: board_shift``, ``target_id``: the log id,
``surface: board_shift``):

- **reject** when the user undoes it (:func:`on_undo`, from the ledger's undo)
  or overrules it on the desk: discards a card Pawn placed or found, or puts
  back one Pawn discarded (:func:`on_user_move`);
- **accept** when it is still standing ``boards.label_after_days`` later
  (:func:`sweep`, from the boards night job): a quiet yes.

The labels feed back in two ways:

- the **board ranker** (:func:`train` / :func:`score`): logistic regression
  (``emergence.ranker.fit``) over the card's embedding plus the kind of work
  (found / placed / merged / discarded / rated). Once it has
  ``boards.learn_min_labels`` labels of both kinds, the investigate step
  leaves out candidates it scores below ``boards.learn_floor``;
- **few-shot corrections** (:func:`corrections`): the latest rejects go into
  the sort prompt as "you corrected Pawn here before".

Labels never fail the action they come from.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from sqlalchemy import select

from pawn_server.core import board_ledger as ledger

logger = logging.getLogger(__name__)

TARGET = "board_shift"
SURFACE = "board_shift"
# Work the ranker learns from: the card-level decisions.
CARD_ACTIONS = ("find", "place", "merge", "discard", "rate")
# Everything else Pawn does that a user can overrule (kept as labels, not features).
OTHER_ACTIONS = ("claim_add", "claim_retire", "question_set", "split", "sources", "conclude")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _bc(cfg: Any) -> Any:
    from pawn_server.core.board_shift import _bc as bc  # noqa: PLC0415

    return bc(cfg)


def kind_of(entry: dict[str, Any]) -> Optional[str]:
    """The kind of work a log row is (``drop`` by Pawn is a find)."""
    action = entry.get("action")
    if action == "drop":
        return "find" if entry.get("actor") == "pawn" else None
    if action in CARD_ACTIONS or action in OTHER_ACTIONS:
        return str(action)
    return None


def _card_text(dsn: str, board: str, ref: Optional[str], entry: dict[str, Any]) -> str:
    """The card's words (title and quote), or what the log kept."""
    after = entry.get("after") or {}
    text = str(after.get("title") or "")
    if ref and not ref.startswith(("board", "note:")):
        try:
            from pawn_server.core import boards  # noqa: PLC0415

            a = boards._Assembly(_Cfg(dsn), set(), include_muted=True)
            n = boards._resolve_ghost(a, ref, {})
            if n is not None:
                text = " ".join(x for x in (n.get("title"), n.get("quote")) if x)
        except Exception as exc:  # noqa: BLE001 — a gone source keeps the log's words
            logger.debug("card text for %s: %s", ref, exc)
    if not text:
        text = str(entry.get("why") or ref or "")
    return text[:1200]


class _Cfg:
    """Enough of a config for card lookups that only need the DSN."""

    def __init__(self, dsn: str) -> None:
        self.db_dsn = dsn
        self.emergence = None


def _record(dsn: str, board: str, entry: dict[str, Any], verdict: str, how: str) -> bool:
    kind = kind_of(entry)
    if kind is None:
        return False
    from pawn_agent.core.emergence.labels import upsert_label  # noqa: PLC0415

    after = entry.get("after") or {}
    try:
        upsert_label(
            dsn,
            target_kind=TARGET,
            target_id=entry["id"],
            verdict=verdict,
            surface=SURFACE,
            type=kind,
            text=_card_text(dsn, board, entry.get("target_ref"), entry),
            features={
                "board": board,
                "ref": entry.get("target_ref"),
                "ref_kind": str(entry.get("target_ref") or "").partition(":")[0] or None,
                "shift_id": entry.get("shift_id"),
                "why": entry.get("why"),
                "claim_ref": after.get("claim_ref") or after.get("claim_id"),
                "rating": after.get("rating"),
                "state": after.get("state"),
                "url": entry.get("url"),
                "how": how,
            },
            before=entry.get("before"),
            after=after or None,
            embedding=None,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.info("board label not recorded (%s): %s", entry.get("id"), exc)
        return False


def on_undo(cfg: Any, board: str, entry: dict[str, Any]) -> bool:
    """The user undid a piece of Pawn's work: a reject."""
    if not getattr(_bc(cfg), "learn", True):
        return False
    return _record(cfg.db_dsn, board, entry, "reject", "undo")


def on_user_move(dsn: str, board: str, refs: Iterable[str], state: str) -> int:
    """The user moved cards on the desk; overruling Pawn's last call is a reject."""
    m = ledger._models()
    L = m.PortalBoardLog
    n = 0
    for ref in refs:
        with ledger._session(dsn) as db:
            rows = db.scalars(
                select(L)
                .where(
                    L.board == board,
                    L.target_ref == ref,
                    L.undone_at.is_(None),
                    L.action.in_(ledger.ENTRY_ACTIONS),
                )
                .order_by(L.at.desc())
                .limit(3)
            ).all()
            entries = [ledger.log_out(r) for r in rows]
        # The newest row is the user's own move; the one before is what they overrule.
        pawn = next((e for e in entries[1:] if e["actor"] == "pawn"), None)
        if pawn is None or entries[0]["actor"] != "user":
            continue
        was = (pawn.get("after") or {}).get("state")
        overruled = (was in ("placed", "merged", "tray") and state == "discarded") or (
            was == "discarded" and state in ("placed", "tray")
        )
        if overruled and _record(dsn, board, pawn, "reject", "overruled"):
            n += 1
    return n


def sweep(cfg: Any, *, limit: int = 500) -> dict[str, int]:
    """Shift work still standing after ``label_after_days`` becomes an accept;
    labels without an embedding get one."""
    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    bc = _bc(cfg)
    if not getattr(bc, "learn", True):
        return {"accepted": 0, "embedded": 0}
    dsn = cfg.db_dsn
    cutoff = _now() - timedelta(days=int(bc.label_after_days))
    m = ledger._models()
    L = m.PortalBoardLog
    with ledger._session(dsn) as db:
        rows = db.scalars(
            select(L)
            .where(
                L.actor == "pawn",
                L.shift_id.is_not(None),
                L.undone_at.is_(None),
                L.at < cutoff,
                L.action.in_(("drop", *CARD_ACTIONS[1:], *OTHER_ACTIONS)),
            )
            .order_by(L.at.desc())
            .limit(limit * 4)
        ).all()
        entries = [ledger.log_out(r) for r in rows]
    with _get_session(dsn) as db:
        have = set(
            db.scalars(
                select(EmLabel.target_id).where(
                    EmLabel.target_kind == TARGET,
                    EmLabel.target_id.in_([e["id"] for e in entries] or [""]),
                )
            ).all()
        )
    accepted = 0
    for e in entries:
        if accepted >= limit:
            break
        if e["id"] in have:
            continue
        if _record(dsn, e["board"], e, "accept", "stood"):
            accepted += 1
    return {"accepted": accepted, "embedded": embed_missing(cfg, limit=limit)}


def embed_missing(cfg: Any, *, limit: int = 200) -> int:
    from pawn_agent.core.emergence.labels import embed_many  # noqa: PLC0415
    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(EmLabel)
            .where(EmLabel.target_kind == TARGET, EmLabel.embedding.is_(None))
            .limit(limit)
        ).all()
        if not rows:
            return 0
        vectors = embed_many(cfg, [r.text for r in rows])
        n = 0
        for r, v in zip(rows, vectors):
            if v is not None:
                r.embedding = v
                n += 1
        return n


# ── the board ranker ─────────────────────────────────────────────────────────


def _features(embedding: Any, kind: str) -> np.ndarray:
    vec = np.asarray(embedding, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    onehot = np.array([1.0 if kind == k else 0.0 for k in CARD_ACTIONS])
    return np.concatenate([vec, onehot])


def model_path(cfg: Any) -> Path:
    from pawn_agent.core.sallm_factory import resolve_state_dir  # noqa: PLC0415

    return resolve_state_dir(cfg) / "emergence" / "board_ranker.json"


def training_rows(dsn: str) -> list[dict[str, Any]]:
    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    with _get_session(dsn) as db:
        rows = db.scalars(
            select(EmLabel).where(
                EmLabel.target_kind == TARGET,
                EmLabel.type.in_(CARD_ACTIONS),
                EmLabel.verdict.in_(("accept", "reject")),
            )
        ).all()
        return [
            {"verdict": r.verdict, "type": r.type, "embedding": list(r.embedding)}
            for r in rows
            if r.embedding is not None
        ]


def train(cfg: Any, rows: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    from pawn_agent.core.emergence import ranker  # noqa: PLC0415

    rows = training_rows(cfg.db_dsn) if rows is None else rows
    y = np.array([1.0 if r["verdict"] == "accept" else 0.0 for r in rows])
    meta: dict[str, Any] = {
        "labels": len(rows),
        "accept": int(y.sum()),
        "reject": int(len(y) - y.sum()),
        "trained_at": _now().isoformat(),
    }
    need = int(_bc(cfg).learn_min_labels)
    if len(rows) < need or meta["accept"] < 3 or meta["reject"] < 3:
        meta.update(status="too_few_labels", needed=need)
        _save(cfg, meta)
        return meta
    x = np.stack([_features(r["embedding"], r["type"]) for r in rows])
    meta["auc"] = round(ranker.cross_val_auc(x, y), 3)
    w, b = ranker.fit(x, y)
    meta.update(status="trained", w=[round(float(v), 6) for v in w], b=float(b))
    _save(cfg, meta)
    return meta


def _save(cfg: Any, meta: dict[str, Any]) -> None:
    path = model_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta))


def load(cfg: Any) -> Optional[dict[str, Any]]:
    try:
        path = model_path(cfg)
    except Exception:  # noqa: BLE001 — no state dir configured: no model
        return None
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text()))
    except Exception as exc:  # noqa: BLE001
        logger.warning("board ranker unreadable: %s", exc)
        return None


def score(model: Optional[dict[str, Any]], embedding: Any, kind: str) -> Optional[float]:
    """Probability the user keeps this kind of work on this card (None: no model)."""
    if not model or "w" not in model or embedding is None:
        return None
    w = np.asarray(model["w"], dtype=np.float64)
    x = _features(embedding, kind)
    if x.shape != w.shape:
        return None  # the embedder changed: retrain first
    z = float(x @ w + float(model.get("b") or 0.0))
    return float(1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z)))))


def corrections(dsn: str, *, board: Optional[str] = None, limit: int = 8) -> list[dict[str, str]]:
    """The latest rejects, this board's first: what Pawn should not do again."""
    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    with _get_session(dsn) as db:
        rows = db.scalars(
            select(EmLabel)
            .where(
                EmLabel.target_kind == TARGET,
                EmLabel.verdict == "reject",
                EmLabel.type.in_(("find", "place", "merge", "discard")),
            )
            .order_by(EmLabel.updated_at.desc())
            .limit(limit * 3)
        ).all()
        out = [
            {
                "board": str((r.features or {}).get("board") or ""),
                "action": r.type,
                "text": r.text[:200],
                "why": str((r.features or {}).get("why") or "")[:160],
            }
            for r in rows
        ]
    out.sort(key=lambda x: x["board"] != board)
    return out[:limit]


def status(cfg: Any) -> dict[str, Any]:
    """Counts and the ranker's state, for Settings → Diagnostics and the wall."""
    from sqlalchemy import func  # noqa: PLC0415

    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    try:
        with _get_session(cfg.db_dsn) as db:
            counts = dict(
                db.execute(
                    select(EmLabel.verdict, func.count())
                    .where(EmLabel.target_kind == TARGET)
                    .group_by(EmLabel.verdict)
                ).all()
            )
    except Exception as exc:  # noqa: BLE001 — no label table (emergence never migrated)
        logger.debug("board labels unavailable: %s", exc)
        counts = {}
    model = load(cfg) or {}
    return {
        "accept": int(counts.get("accept", 0)),
        "reject": int(counts.get("reject", 0)),
        "ranker": {k: model.get(k) for k in ("status", "labels", "auc", "trained_at", "needed")},
    }
