"""Admission lanes: routing, backfill, lane filters/counts, proposal dedupe and
stale proposal cleanup."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import admission
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.db import (
    AgentRun,
    AgentSchedule,
    AgentScheduleProposal,
    CoworkerItem,
    CoworkerItemEffect,
    _get_session,
)
from pawn_core.database import Base

TABLES = [
    t.__table__
    for t in (AgentRun, AgentSchedule, AgentScheduleProposal, CoworkerItem, CoworkerItemEffect)
]


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'lanes.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=TABLES)
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        coworker=SimpleNamespace(
            enabled=True,
            items_dir="Pawn/Items",
            threads_dir="Pawn/Threads",
            me=["Davide"],
            item_notes="all",
        ),
    )


ME = SimpleNamespace(coworker=SimpleNamespace(me=["Davide"]))


@pytest.mark.parametrize(
    "fields, lane",
    [
        ({"kind": "schedule_proposal", "source_kind": "schedule"}, "approvals"),
        ({"kind": "task_proposal"}, "approvals"),
        ({"kind": "people_update"}, "approvals"),
        ({"kind": "pulse_proposal", "source_kind": "pulse"}, "approvals"),
        ({"kind": "pulse", "source_kind": "pulse"}, "feed"),
        ({"kind": "pulse", "source_kind": "pulse", "interrupt": True}, "inbox"),
        ({"kind": "commitment", "source_kind": "manual"}, "inbox"),
        ({"kind": "commitment", "owner": "Davide"}, "inbox"),
        ({"kind": "decision", "owner": "davide rossi"}, "inbox"),
        ({"kind": "commitment", "owner": "Davide and Paul"}, "inbox"),
        ({"kind": "commitment", "owner": ""}, "inbox"),
        ({"kind": "block"}, "inbox"),
        ({"kind": "open_question"}, "ledger"),
        ({"kind": "decision", "text": "Davide picks the vendor"}, "inbox"),
        ({"kind": "commitment", "owner": "SPEAKER_00"}, "ledger"),
        ({"kind": "commitment", "owner": "Paul"}, "ledger"),
        ({"kind": "commitment", "owner": "Paul", "text": "Paul sends Davide the deck"}, "watch"),
        ({"kind": "decision", "owner": "Elena", "thread": "Q1 planning"}, "watch"),
        ({"kind": "decision", "owner": "Davidson"}, "ledger"),  # not a whole-word match
    ],
)
def test_route(fields: dict[str, Any], lane: str) -> None:
    assert admission.route(fields, ME) == lane


def test_without_me_nothing_is_hidden() -> None:
    nobody = SimpleNamespace(coworker=SimpleNamespace(me=[]))
    for owner in ("Paul", "SPEAKER_01", ""):
        assert admission.route({"kind": "decision", "owner": owner}, nobody) == "inbox"
    assert admission.route({"kind": "decision", "owner": "Paul"}) == "inbox"


def _item(cfg: Any, text: str, **extra: Any) -> dict[str, Any]:
    fields = {
        "source_kind": "session",
        "source_ref": "s1",
        "kind": "commitment",
        "text": text,
        "fingerprint": f"fp-{text}",
        "status": "new",
    }
    fields.update(extra)
    return itemdb.insert_item(cfg.db_dsn, **fields)


def test_insert_routes_by_kind_and_keeps_explicit_lane(cfg: Any) -> None:
    assert _item(cfg, "p", kind="task_proposal")["lane"] == "approvals"
    assert _item(cfg, "hn", kind="pulse", source_kind="pulse")["lane"] == "feed"
    assert _item(cfg, "x", lane="ledger")["lane"] == "ledger"
    # Owned items without cfg stay in the inbox until routed with names.
    assert _item(cfg, "y", owner="Paul")["lane"] == "inbox"


def test_reroute_dry_run_then_apply(cfg: Any) -> None:
    mine = _item(cfg, "mine", owner="Davide")
    paul = _item(cfg, "paul", owner="Paul")
    closed = _item(cfg, "closed", owner="Paul", status="filed")

    dry = admission.reroute_open(cfg)
    assert dry["changed"] == 1 and dry["moves"]["inbox→ledger"] == 1
    assert itemdb.get_item(cfg.db_dsn, paul["id"])["lane"] == "inbox"

    done = admission.reroute_open(cfg, apply=True)
    assert done["changed"] == 1
    assert itemdb.get_item(cfg.db_dsn, paul["id"])["lane"] == "ledger"
    assert itemdb.get_item(cfg.db_dsn, mine["id"])["lane"] == "inbox"
    assert itemdb.get_item(cfg.db_dsn, closed["id"])["lane"] == "inbox"  # closed: untouched
    assert itemdb.get_item(cfg.db_dsn, paul["id"])["status"] == "new"  # status never changes


def test_lane_filter_and_counts(cfg: Any) -> None:
    _item(cfg, "a")
    _item(cfg, "b", lane="ledger")
    _item(cfg, "c", lane="ledger")
    _item(cfg, "d", kind="schedule_proposal")
    _item(cfg, "e", lane="ledger", status="dismissed")

    assert itemdb.count_open_by_lane(cfg.db_dsn) == {"inbox": 1, "ledger": 2, "approvals": 1}
    rows = itemdb.list_items(cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), lanes=["ledger"])
    assert sorted(r["text"] for r in rows) == ["b", "c"]

    from pawn_server.core import inbox_api

    out = inbox_api.counts(cfg, vault=False)
    assert out["items"] == 2  # inbox + approvals
    assert out["lanes"]["ledger"] == 2 and out["lanes"]["watch"] == 0


def test_proposal_fingerprint_ignores_time() -> None:
    a = {"name": "Daily recap", "prompt": "Recap", "kind": "once", "run_at": "2026-12-05T15:52"}
    b = {**a, "run_at": "2026-12-05T15:53"}
    c = {**a, "name": "Weekly recap"}
    fp = admission.proposal_fingerprint
    assert fp("create", a, None) == fp("create", b, None)
    assert fp("create", a, None) != fp("create", c, None)
    assert fp("create", a, None) != fp("update", a, "s1")


def _proposal(cfg: Any, pid: str, status: str = "proposed") -> None:
    with _get_session(cfg.db_dsn) as db:
        db.add(
            AgentScheduleProposal(
                id=pid,
                action="create",
                proposed_payload={"name": "Daily recap"},
                status=status,
                created_at=datetime(2026, 12, 5),
            )
        )


def _proposal_item(cfg: Any, pid: str, fp: str = "fp-recap") -> dict[str, Any]:
    return itemdb.insert_item(
        cfg.db_dsn,
        source_kind="schedule",
        source_ref=pid,
        kind="schedule_proposal",
        text="Create “Daily recap”",
        fingerprint=fp,
        status="new",
        payload={"proposal_id": pid},
    )


def test_newer_proposal_supersedes_older(cfg: Any) -> None:
    _proposal(cfg, "old")
    old = _proposal_item(cfg, "old")
    _proposal(cfg, "new")
    new = _proposal_item(cfg, "new")

    assert admission.supersede_proposals(cfg, "fp-recap", keep_proposal_id="new") == 1
    row = itemdb.get_item(cfg.db_dsn, old["id"])
    assert row["status"] == "dismissed" and row["payload"]["superseded_by"] == "new"
    assert itemdb.get_item(cfg.db_dsn, new["id"])["status"] == "new"
    with _get_session(cfg.db_dsn) as db:
        prop = db.get(AgentScheduleProposal, "old")
        assert prop.status == "rejected" and prop.reviewed_by == "superseded"


def test_stale_proposal_items_are_closed(cfg: Any) -> None:
    _proposal(cfg, "live")
    _proposal(cfg, "done", status="approved")
    _proposal(cfg, "no", status="rejected")
    live = _proposal_item(cfg, "live", "f1")
    done = _proposal_item(cfg, "done", "f2")
    no = _proposal_item(cfg, "no", "f3")
    gone = _proposal_item(cfg, "gone", "f4")

    assert admission.close_stale_proposals(cfg) == 3
    status = {
        k: itemdb.get_item(cfg.db_dsn, v["id"])["status"]
        for k, v in {"live": live, "done": done, "no": no, "gone": gone}.items()
    }
    assert status == {"live": "new", "done": "filed", "no": "dismissed", "gone": "dismissed"}
    assert itemdb.get_item(cfg.db_dsn, gone["id"])["payload"]["stale"] == "missing"
    assert admission.close_stale_proposals(cfg) == 0
