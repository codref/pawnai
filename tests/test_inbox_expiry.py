"""Inbox v2 phase 2: expiry, reopen/promote, bankruptcy, resurfacing and the
daily budget."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import actions, admission
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.config import CoworkerInboxConfig
from pawn_agent.utils.db import CoworkerItem, CoworkerItemEffect, CoworkerSuppression, _get_session
from pawn_core.database import Base

TABLES = [t.__table__ for t in (CoworkerItem, CoworkerItemEffect, CoworkerSuppression)]
NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'expiry.db'}"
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
            timezone="UTC",
            inbox=CoworkerInboxConfig(daily_budget=2),
        ),
    )


def _item(cfg: Any, text: str, **extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "source_kind": "session",
        "source_ref": "s1",
        "kind": "commitment",
        "text": text,
        "fingerprint": f"fp-{text}",
        "status": "new",
    }
    fields.update(extra)
    return itemdb.insert_item(cfg.db_dsn, **fields)


def _set(cfg: Any, item_id: str, **fields: Any) -> None:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(CoworkerItem, item_id)
        for k, v in fields.items():
            setattr(row, k, v)


# ── expiry ────────────────────────────────────────────────────────────────────


def test_expiry_for_kinds_due_and_lanes(cfg: Any) -> None:
    def days(fields: dict[str, Any], lane: str = "inbox") -> Any:
        when = admission.expiry_for(cfg, fields, lane, start=NOW)
        return None if when is None else (when - NOW).days

    assert days({"kind": "open_question"}) == 3
    assert days({"kind": "decision"}) == 2
    assert days({"kind": "block"}) == 5
    assert days({"kind": "contradiction"}) == 7  # default
    assert days({"kind": "commitment", "due": "2026-12-20"}) == 13  # due + 1 day
    assert days({"kind": "commitment", "due": "next week"}) == 7
    assert days({"kind": "commitment"}, "approvals") is None
    assert days({"kind": "commitment"}, "ledger") is None
    assert days({"kind": "commitment", "source_kind": "manual"}) is None


def test_insert_sets_expiry_by_lane(cfg: Any) -> None:
    assert _item(cfg, "mine")["expires_at"] is not None
    assert _item(cfg, "prop", kind="task_proposal")["expires_at"] is None
    assert _item(cfg, "rec", lane="ledger")["expires_at"] is None


def test_expire_due_reopen_and_snoozed_kept(cfg: Any) -> None:
    old = _item(cfg, "old")
    snoozed = _item(cfg, "snoozed", status="snoozed")
    fresh = _item(cfg, "fresh")
    past = datetime(2026, 1, 1)
    _set(cfg, old["id"], expires_at=past)
    _set(cfg, snoozed["id"], expires_at=past)

    assert admission.expire_due(cfg) == 1
    row = itemdb.get_item(cfg.db_dsn, old["id"])
    assert row["status"] == "expired" and "expired_at" in row["payload"]
    assert itemdb.get_item(cfg.db_dsn, snoozed["id"])["status"] == "snoozed"
    assert itemdb.get_item(cfg.db_dsn, fresh["id"])["status"] == "new"
    assert admission.expired_since(cfg, datetime.now(timezone.utc) - timedelta(hours=1)) == 1

    receipt = asyncio.run(actions.apply_action(cfg, old["id"], "reopen"))
    assert receipt.startswith("Reopened")
    row = itemdb.get_item(cfg.db_dsn, old["id"])
    assert row["status"] == "new" and "expired_at" not in row["payload"]
    assert row["expires_at"] > "2026-12"  # a fresh date
    assert asyncio.run(actions.apply_action(cfg, fresh["id"], "reopen")).endswith("not expired.")


def test_backfill_expiry(cfg: Any) -> None:
    a = _item(cfg, "a", expires_at=None)
    _set(cfg, a["id"], created_at=datetime(2026, 1, 1))
    _item(cfg, "b", expires_at=None)
    _item(cfg, "c", kind="task_proposal")

    dry = admission.backfill_expiry(cfg)
    assert dry == {"set": 2, "already_due": 1, "due_by_lane": {"inbox": 1}, "applied": False}
    assert itemdb.get_item(cfg.db_dsn, a["id"])["expires_at"] is None
    admission.backfill_expiry(cfg, apply=True)
    assert itemdb.get_item(cfg.db_dsn, a["id"])["expires_at"] is not None
    assert admission.expire_due(cfg) == 1


def test_bankruptcy_and_bulk_reopen(cfg: Any) -> None:
    a = _item(cfg, "a")
    b = _item(cfg, "b")
    prop = _item(cfg, "p", kind="task_proposal")
    _set(cfg, a["id"], created_at=datetime(2026, 11, 1))
    _set(cfg, prop["id"], created_at=datetime(2026, 11, 1))

    ids = admission.expire_before(cfg, datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert ids == [a["id"]]  # approvals never expire
    assert itemdb.get_item(cfg.db_dsn, b["id"])["status"] == "new"

    res = asyncio.run(actions.apply_bulk(cfg, ids, "reopen"))
    assert res["count"] == 1
    assert itemdb.get_item(cfg.db_dsn, a["id"])["status"] == "new"


def test_promote_moves_to_inbox(cfg: Any) -> None:
    folded = _item(cfg, "f", lane="fold", payload={"over_budget": True})
    receipt = asyncio.run(actions.apply_action(cfg, folded["id"], "promote"))
    row = itemdb.get_item(cfg.db_dsn, folded["id"])
    assert receipt.startswith("Moved") and row["lane"] == "inbox"
    assert row["payload"] == {"promoted_from": "fold"}
    # Rerouting respects the user's choice.
    admission.reroute_open(cfg, apply=True)
    assert itemdb.get_item(cfg.db_dsn, folded["id"])["lane"] == "inbox"


# ── budget ───────────────────────────────────────────────────────────────────


def _fields(kind: str = "open_question", **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": kind, "source_kind": "session", "payload": {}}
    out.update(extra)
    return out


def test_budget_folds_weaker_and_displaces_weakest(cfg: Any) -> None:
    weak = _item(cfg, "weak", kind="open_question", payload={"importance_score": 0.1})
    _item(cfg, "strong", kind="block", payload={"importance_score": 0.9})

    # Budget (2) used: a weaker item goes below the fold.
    lane, moved = admission.admit(cfg, _fields(payload={"importance_score": 0.05}), "inbox")
    assert (lane, moved) == ("fold", None)

    # A stronger one takes the weakest slot, which moves below the fold.
    lane, moved = admission.admit(cfg, _fields(payload={"importance_score": 0.8}), "inbox")
    assert (lane, moved) == ("inbox", weak["id"])
    row = itemdb.get_item(cfg.db_dsn, weak["id"])
    assert row["lane"] == "fold" and row["payload"]["over_budget"] is True


def test_budget_exemptions(cfg: Any) -> None:
    _item(cfg, "a")
    _item(cfg, "b")
    assert admission.admit(cfg, _fields(interrupt=True), "inbox") == ("inbox", None)
    assert admission.admit(cfg, _fields(payload={"mentions": 3}), "inbox") == ("inbox", None)
    assert admission.admit(cfg, _fields(), "ledger") == ("ledger", None)
    assert admission.admit(cfg, _fields(source_kind="manual"), "inbox") == ("inbox", None)
    cfg.coworker.inbox.daily_budget = 0
    assert admission.admit(cfg, _fields(), "inbox") == ("inbox", None)


def test_budget_counts_only_today(cfg: Any) -> None:
    a = _item(cfg, "a")
    b = _item(cfg, "b")
    for it in (a, b):
        _set(cfg, it["id"], created_at=datetime(2026, 1, 1))
    assert admission.admit(cfg, _fields(), "inbox") == ("inbox", None)


def test_priority_order() -> None:
    p = admission.priority
    assert p({"kind": "block"}) > p({"kind": "open_question"})
    assert p({"kind": "open_question", "interrupt": True}) > p({"kind": "block"})
    assert p({"kind": "decision", "payload": {"mentions": 3}}) > p({"kind": "decision"})
    assert p({"kind": "decision", "payload": {"importance_score": 0.9}}) > p({"kind": "block"})


# ── resurfacing ──────────────────────────────────────────────────────────────


def test_resurface_by_fingerprint_and_note_hit(cfg: Any) -> None:
    gone = _item(cfg, "Ship v2", status="expired", payload={"mentions": 2})
    muted = _item(cfg, "Hire", status="muted", note_key="Pawn/Items/hire.md")
    _item(cfg, "Open one", note_key="Pawn/Items/open.md")

    hit = admission.find_resurfaced(cfg, "fp-Ship v2")
    assert hit is not None and hit["id"] == gone["id"]
    assert admission.mentions(hit) + 1 == 3

    hits = [
        {"source_kind": "item", "source_ref": "Pawn/Items/open.md", "distance": 0.1},
        {"source_kind": "item", "source_ref": "Pawn/Items/hire.md", "distance": 0.2},
    ]
    assert admission.find_resurfaced(cfg, "fp-other", hits)["id"] == muted["id"]
    far = [{"source_kind": "item", "source_ref": "Pawn/Items/hire.md", "distance": 0.5}]
    assert admission.find_resurfaced(cfg, "fp-other", far) is None

    admission.mark_resurfaced(cfg, muted["id"], "new-id")
    assert itemdb.get_item(cfg.db_dsn, muted["id"])["payload"]["resurfaced_as"] == "new-id"
