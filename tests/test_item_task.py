"""Guided tasks (phase 3), task suggestions, include-muted boards and the
importance model (phase 4)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import actions
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker import mute, task_proposals, tasks
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerSourceMute,
    CoworkerSuppression,
    EmLabel,
    EmLink,
    EmObservation,
    EmSource,
    EmSubject,
    EmSubjectEvent,
    _get_session,
)
from pawn_core.database import Base
from tests.test_source_mute import MemStore, _world

TABLES = [
    t.__table__
    for t in (
        CoworkerItem,
        CoworkerSourceMute,
        CoworkerSuppression,
        EmSource,
        EmObservation,
        EmSubject,
        EmSubjectEvent,
        EmLink,
        EmLabel,
    )
]


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'task.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=TABLES)
    store = MemStore()
    monkeypatch.setattr(actions, "vault_store_from_config", lambda _c: store)
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        coworker=SimpleNamespace(items_dir="Pawn/Items", threads_dir="Pawn/Threads", me=[]),
        store=store,
    )


def _item(cfg: Any, **over: Any) -> dict[str, Any]:
    fields = {
        "source_kind": "session",
        "source_ref": "real",
        "kind": "decision",
        "text": "Freeze the public API on Monday",
        "quote": "We freeze Monday.",
        "thread": "API",
        "fingerprint": f"fp-{over.get('text', 'x')}",
        "note_key": "Pawn/Items/api.md",
        "payload": {"observation_id": "o3", "start_sec": 75.0},
    }
    fields.update(over)
    return itemdb.insert_item(cfg.db_dsn, **fields)


def test_item_snapshot_and_commit_task(cfg: SimpleNamespace) -> None:
    _world(cfg)
    item = _item(cfg)

    snap = tasks.item_snapshot(cfg, item["id"])
    assert "Freeze the public API on Monday" in snap
    assert "Quote: We freeze Monday." in snap
    assert "session_transcript --session-id real" in snap
    assert "“mixed”" in snap  # o3 already feeds the "mixed" thread

    out = tasks.commit_task(
        cfg,
        item["short_id"],
        title="Freeze the public API",
        outcome="No breaking changes after Monday",
        owner="Mira",
        due="2026-12-07",
        done_when="Release notes say frozen",
        milestones=[("2026-12-03", "team B ready?"), ("2026-12-07", "")],
    )

    subject = out["subject"]
    assert subject["kind"] == "decision" and subject["origin"] == "user"
    assert subject["fields"]["owner"] == "Mira"
    with _get_session(cfg.db_dsn) as db:
        links = [
            (lk.observation_id, lk.role, lk.linked_by)
            for lk in db.scalars(sa.select(EmLink).where(EmLink.subject_id == subject["id"])).all()
        ]
        events = db.scalars(
            sa.select(EmSubjectEvent.kind).where(EmSubjectEvent.subject_id == subject["id"])
        ).all()
    assert links == [("o3", "origin", "user")]
    assert set(events) == {"created", "task_agreed"}
    assert [c["text"] for c in out["checks"]] == [
        "Freeze the public API: team B ready?",
        "Freeze the public API",
    ]
    assert all(c["payload"]["subject_id"] == subject["id"] for c in out["checks"])
    assert out["item"]["status"] == "task"
    assert out["item"]["payload"]["subject_id"] == subject["id"]
    assert "Already committed as subject" in tasks.item_snapshot(cfg, item["id"])
    assert "Freeze the public API" in cfg.store.files["Pawn/Threads/api.md"]


def test_task_action_no_longer_spawns_a_job(cfg: SimpleNamespace) -> None:
    item = _item(cfg)
    receipt = asyncio.run(actions.apply_action(cfg, item["id"], "task", registry=object()))
    assert receipt.startswith("Task captured")
    assert itemdb.get_item(cfg.db_dsn, item["id"])["status"] == "task"


def test_task_proposals(cfg: SimpleNamespace) -> None:
    keep = _item(cfg, text="Ship v2", recurrence=2, fingerprint="a")
    _item(cfg, text="Lunch", recurrence=0, fingerprint="b")
    _item(cfg, text="Why?", kind="open_question", recurrence=5, fingerprint="c")

    made = task_proposals.propose_tasks(cfg)
    assert [p["text"] for p in made] == ["Make a task of: Ship v2"]
    assert made[0]["kind"] == "task_proposal" and made[0]["payload"]["item_id"] == keep["id"]
    assert "came up 3 times" in made[0]["reason"]
    assert task_proposals.propose_tasks(cfg) == []  # suggested once

    receipt = asyncio.run(actions.apply_action(cfg, made[0]["id"], "approve"))
    assert keep["short_id"] in receipt
    assert itemdb.get_item(cfg.db_dsn, made[0]["id"])["status"] == "filed"


def test_include_muted_brings_evidence_back(cfg: SimpleNamespace) -> None:
    from pawn_agent.core.emergence import subjects as subj
    from pawn_server.core import boards

    _world(cfg)
    mute.mute_source(cfg, "session", "noise", store=cfg.store)

    assert boards._evidence_obs(cfg.db_dsn, ["mixed"]) == ["o3"]
    assert set(boards._evidence_obs(cfg.db_dsn, ["mixed"], statuses=("live", "muted"))) == {
        "o2",
        "o3",
    }
    with _get_session(cfg.db_dsn) as db:
        db.execute(sa.update(EmObservation).values(created_at=subj.now()))
    live = subj.recent_observations(cfg.db_dsn, with_embedding=False)
    both = subj.recent_observations(cfg.db_dsn, with_embedding=False, statuses=("live", "muted"))
    assert {o["id"] for o in live} == {"o3"}
    assert {o["id"] for o in both} == {"o1", "o2", "o3"}
    assert boards._clean_spec({"include_muted": 1}) == {"include_muted": True}


def test_importance_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.core.emergence import importance

    monkeypatch.setattr(importance, "model_path", lambda _c: tmp_path / "importance.json")
    rng = np.random.default_rng(3)
    good, bad = rng.normal(size=8), rng.normal(size=8)
    rows = [
        {
            "type": "decision",
            "verdict": verdict,
            "features": {"quote_score": 1.0, "has_owner": True},
            "embedding": list(base + rng.normal(scale=0.2, size=8)),
        }
        for verdict, base in [("accept", good)] * 20 + [("background", bad)] * 20
    ]
    cfg = SimpleNamespace()

    assert importance.train(cfg, rows[:10])["status"] == "too_few_labels"
    meta = importance.train(cfg, rows)
    assert meta["status"] == "trained" and meta["auc"] > 0.9
    model = importance.load(cfg)
    hi = importance.score(model, {"type": "decision", "embedding": list(good), "quote_score": 1.0})
    lo = importance.score(model, {"type": "decision", "embedding": list(bad), "quote_score": 1.0})
    assert hi is not None and lo is not None and hi > lo


def test_night_runs_task_proposals(cfg: SimpleNamespace) -> None:
    from pawn_agent.core.emergence import night
    from pawn_agent.core.emergence.llm import Budget

    _item(cfg, text="Ship v2", recurrence=3, fingerprint="a")
    budget = Budget(max_calls=0, max_seconds=60)
    out = asyncio.run(night.run_night(cfg, store=cfg.store, jobs=["task_proposals"], budget=budget))
    assert out["task_proposals"] == 1
