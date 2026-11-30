"""Importance: which items matter, learned from Keep/Check versus Mute.

The ranker (``ranker.py``) learns "right versus wrong extraction" from
accept/reject labels. This model learns "worth attention versus background"
from ``accept`` versus ``background`` labels (Mute, Keep top, Mute
background). Bulk mutes count here: they are exactly the signal. Same
features and logistic fit as the ranker; saved as ``importance.json`` next to
it. New items get ``payload.importance_score``; the Inbox folds by it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pawn_agent.core.emergence import ranker

logger = logging.getLogger(__name__)

MIN_LABELS = 30
MIN_EACH = 5


def model_path(cfg: Any) -> Path:
    return ranker.model_path(cfg).with_name("importance.json")


def training_rows(dsn: str) -> list[dict[str, Any]]:
    """accept / background labels with an embedding, bulk included."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import EmLabel, _get_session  # noqa: PLC0415

    with _get_session(dsn) as db:
        rows = db.scalars(
            select(EmLabel).where(
                EmLabel.verdict.in_(("accept", "background")), EmLabel.embedding.is_not(None)
            )
        ).all()
        return [
            {
                "type": r.type,
                "verdict": r.verdict,
                "features": r.features or {},
                "embedding": [float(x) for x in r.embedding],
            }
            for r in rows
        ]


def train(cfg: Any, rows: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    if rows is None:
        rows = training_rows(cfg.db_dsn)
    y = np.array([1.0 if r["verdict"] == "accept" else 0.0 for r in rows])
    meta: dict[str, Any] = {
        "labels": len(rows),
        "accept": int(y.sum()),
        "background": int(len(y) - y.sum()),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    if len(rows) < MIN_LABELS or meta["accept"] < MIN_EACH or meta["background"] < MIN_EACH:
        meta.update(status="too_few_labels", needed=MIN_LABELS)
        _save(cfg, meta, None, None)
        return meta
    x = np.stack([ranker.row_features(r) for r in rows])
    meta["auc"] = round(ranker.cross_val_auc(x, y), 3)
    w, b = ranker.fit(x, y)
    meta["status"] = "trained"
    _save(cfg, meta, w, b)
    logger.info("importance model trained: %s", meta)
    return meta


def _save(cfg: Any, meta: dict[str, Any], w: Optional[np.ndarray], b: Optional[float]) -> None:
    path = model_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(meta)
    if w is not None:
        data["w"] = [round(float(v), 6) for v in w]
        data["b"] = float(b or 0.0)
    path.write_text(json.dumps(data))


def load(cfg: Any) -> Optional[dict[str, Any]]:
    path = model_path(cfg)
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text()))
    except Exception as exc:
        logger.warning("importance model unreadable: %s", exc)
        return None


def score(model: Optional[dict[str, Any]], obs: dict[str, Any]) -> Optional[float]:
    """Probability this observation is worth attention (None without a model)."""
    return ranker.score(model, obs)
