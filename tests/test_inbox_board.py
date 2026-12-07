"""Inbox v2 phases 3-4: the board endpoint (columns, session cards, watch by
person), the impact actions (remind / track / not_mine), learned watch
routing, and the weekly review / People "Commitments to you" sections."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import actions, admission, checks
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker import impact
from pawn_agent.core.people.notes import parse_person_note, render_person_note
from pawn_agent.utils.config import CoworkerInboxConfig
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerItemEffect,
    CoworkerSuppression,
    EmLabel,
    EmLink,
    EmSubject,
    EmSubjectEvent,
    _get_session,
)
from pawn_core.database import Base
from pawn_core.vault import VaultNotFound
from pawn_server.core import inbox_board

TABLES = [
    t.__table__
    for t in (
        CoworkerItem,
        CoworkerItemEffect,
        CoworkerSuppression,
        EmSubject,
        EmSubjectEvent,
        EmLink,
        EmLabel,
    )
]


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'board.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=TABLES)
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        coworker=SimpleNamespace(
            enabled=True,
            items_dir="Pawn/Items",
            threads_dir="Pawn/Threads",
            people_dir="People",
            me=["Davide"],
            item_notes="none",
            timezone="UTC",
            inbox=CoworkerInboxConfig(daily_budget=0),
        ),
    )


def _item(cfg: Any, text: str, **extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "source_kind": "session",
        "source_ref": "weekly",
        "kind": "commitment",
        "text": text,
        "fingerprint": f"fp-{text}",
        "status": "new",
    }
    fields.update(extra)
    return itemdb.insert_item(cfg.db_dsn, **fields)


def _today(cfg: Any) -> str:
    return checks.today_local(cfg)


def _plus(cfg: Any, days: int) -> str:
    return (date.fromisoformat(_today(cfg)) + timedelta(days=days)).isoformat()


# ── board ────────────────────────────────────────────────────────────────────


def test_board_columns(cfg: Any) -> None:
    a = _item(cfg, "Send Davide the plan", owner="Davide")
    _item(cfg, "Book the room", owner="Davide")
    _item(cfg, "Paul's thing", owner="Paul", lane="ledger")
    _item(cfg, "Who said it", owner="SPEAKER_01", lane="ledger")
    _item(cfg, "Paul sends Davide the deck", owner="Paul", lane="watch")
    _item(cfg, "Elena ships Q1", owner="Elena", lane="watch", thread="Q1 planning")
    manual = _item(cfg, "Call the bank", source_kind="manual", source_ref="planner")
    _item(cfg, "Approve recap", kind="task_proposal")
    _item(cfg, "Today check", status="planned", payload={"check_day": _today(cfg)})
    _item(cfg, "Old check", status="planned", payload={"check_day": "2026-01-01"})
    _item(cfg, "Next check", status="planned", payload={"check_day": _plus(cfg, 2)})
    _item(cfg, "Far check", status="planned", payload={"check_day": _plus(cfg, 30)})
    _item(cfg, "Snoozed", status="snoozed")
    _item(cfg, "Done now", status="done")

    b = inbox_board.build_board(cfg)
    assert [i["text"] for i in b["approvals"]] == ["Approve recap"]
    sessions = [c for c in b["incoming"] if "items" in c]
    assert len(sessions) == 1
    card = sessions[0]
    assert card["source_ref"] == "weekly"
    assert sorted(i["text"] for i in card["items"]) == ["Book the room", "Send Davide the plan"]
    assert card["counts"] == {
        "for_you": 2,
        "ledger": 2,
        "impacts": 2,
        "fold": 0,
        "unknown_speakers": 1,
    }
    lone = [c for c in b["incoming"] if "item" in c]
    assert [c["item"]["id"] for c in lone] == [manual["id"]]
    assert [(i["text"], i["carried"]) for i in b["today_items"]] == [
        ("Old check", True),
        ("Today check", False),
    ]
    week = {w["day"]: [i["text"] for i in w["items"]] for w in b["week"]}
    assert len(week) == 7 and week[_plus(cfg, 2)] == ["Next check"]
    assert [g["person"] for g in b["watch"]] == ["Elena", "Paul"]
    reasons = {g["person"]: g["items"][0]["reason"] for g in b["watch"]}
    assert reasons == {"Elena": "on your thread “Q1 planning”", "Paul": "it names you"}
    assert b["watch"][0]["threads"] == ["Q1 planning"]
    assert [i["text"] for i in b["snoozed"]] == ["Snoozed"]
    assert [i["text"] for i in b["done"]] == ["Done now"]
    assert b["limits"] == {"today": 5} and b["watch_days"] == 7
    assert a["id"] in {i["id"] for i in card["items"]}


def test_board_drops_use_existing_actions(cfg: Any) -> None:
    a = _item(cfg, "a", owner="Davide")
    b = _item(cfg, "b", owner="Davide")
    res = asyncio.run(actions.apply_bulk(cfg, [a["id"], b["id"]], "check", _today(cfg)))
    assert res["count"] == 2
    board = inbox_board.build_board(cfg)
    assert sorted(i["text"] for i in board["today_items"]) == ["a", "b"]
    assert board["incoming"] == []
    asyncio.run(actions.apply_bulk(cfg, [a["id"]], "later", _plus(cfg, 7)))
    assert [i["id"] for i in inbox_board.build_board(cfg)["snoozed"]] == [a["id"]]


# ── impact actions ───────────────────────────────────────────────────────────


def test_remind_checks_on_due_date(cfg: Any) -> None:
    due = _plus(cfg, 3)
    it = _item(cfg, "Paul sends the deck", owner="Paul", lane="watch", due=due)
    receipt = asyncio.run(actions.apply_action(cfg, it["id"], "remind"))
    row = itemdb.get_item(cfg.db_dsn, it["id"])
    assert receipt.endswith(f"on {due}.")
    assert row["status"] == "planned" and row["payload"]["check_day"] == due
    assert row["payload"]["reminded"] is True and row["expires_at"] is None
    # No date (or one in the past): the next working day.
    old = _item(cfg, "Overdue", owner="Paul", lane="watch", due="2026-01-02")
    asyncio.run(actions.apply_action(cfg, old["id"], "remind"))
    assert itemdb.get_item(cfg.db_dsn, old["id"])["payload"][
        "check_day"
    ] == checks.next_working_day(cfg)


def test_not_mine_moves_to_ledger_and_learns(cfg: Any) -> None:
    one = _item(cfg, "Paul one", owner="Paul", lane="watch", thread="Ops")
    two = _item(cfg, "Paul two", owner="Paul", lane="watch", thread="Ops")
    asyncio.run(actions.apply_bulk(cfg, [one["id"]], "not_mine"))
    row = itemdb.get_item(cfg.db_dsn, one["id"])
    assert row["lane"] == "ledger" and row["status"] == "new" and row["payload"]["not_mine"]
    fields = {"owner": "paul", "text": "Paul fixes ops"}
    assert admission.learned_lane(cfg, fields, "watch") == "watch"  # once is not a rule
    asyncio.run(actions.apply_action(cfg, two["id"], "not_mine"))
    assert admission.not_mine_owners(cfg) == {"paul": 2}
    assert admission.learned_lane(cfg, fields, "watch") == "ledger"
    # Naming the user always keeps it on Watch; other lanes are untouched.
    assert (
        admission.learned_lane(cfg, {"owner": "Paul", "text": "Paul asks Davide"}, "watch")
        == "watch"
    )
    assert admission.learned_lane(cfg, fields, "inbox") == "inbox"
    # A later keep (remind) resets the count.
    kept = _item(cfg, "Paul three", owner="Paul", lane="watch")
    asyncio.run(actions.apply_action(cfg, kept["id"], "remind"))
    with _get_session(cfg.db_dsn) as db:
        db.get(CoworkerItem, kept["id"]).updated_at = datetime.utcnow() + timedelta(minutes=5)
    assert admission.learned_lane(cfg, fields, "watch") == "watch"


def test_track_creates_or_reuses_subject(cfg: Any) -> None:
    it = _item(cfg, "Elena ships Q1", owner="Elena", lane="watch", due="2026-12-20")
    receipt = asyncio.run(actions.apply_action(cfg, it["id"], "track"))
    row = itemdb.get_item(cfg.db_dsn, it["id"])
    sid = row["payload"]["tracked_subject"]
    assert receipt.startswith("Tracking commitment") and row["status"] == "filed"
    with _get_session(cfg.db_dsn) as db:
        subject = db.get(EmSubject, sid)
        assert subject.origin == "user" and subject.status == "open"
        assert subject.fields["owner"] == "Elena" and subject.fields["affects_me"] is True
    # Linking to a given subject.
    other = _item(cfg, "Elena again", owner="Elena", lane="watch")
    receipt = asyncio.run(actions.apply_action(cfg, other["id"], "track", sid))
    assert receipt.startswith("Linked to")
    assert itemdb.get_item(cfg.db_dsn, other["id"])["payload"]["tracked_subject"] == sid
    bad = _item(cfg, "x", owner="Elena", lane="watch")
    with pytest.raises(ValueError):
        asyncio.run(actions.apply_action(cfg, bad["id"], "track", "nope"))


# ── review + people ──────────────────────────────────────────────────────────


def _review_items(cfg: Any) -> list[dict[str, Any]]:
    _item(cfg, "Paul sends the deck", owner="Paul", lane="watch", due="2026-12-01")
    _item(cfg, "Paul books travel", owner="Paul", lane="watch", due="2027-01-10")
    _item(cfg, "Ledger only", owner="Paul", lane="ledger")
    _item(cfg, "Mine", owner="Davide", lane="watch")
    _item(cfg, "Not mine", owner="Elena", lane="ledger", payload={"not_mine": True})
    _item(
        cfg,
        "Elena tracked",
        owner="Elena",
        lane="watch",
        status="filed",
        payload={"tracked_subject": "s1"},
    )
    return itemdb.list_items(cfg.db_dsn, limit=100)


def test_review_sections(cfg: Any) -> None:
    lines = impact.review_sections(cfg, _review_items(cfg), today="2026-12-07")
    text = "\n".join(lines)
    affecting = text.split("## Overdue")[0]
    assert "Paul: Paul sends the deck (due 2026-12-01)" in affecting
    assert "Paul books travel" in affecting and "Elena tracked" in affecting
    assert "Ledger only" not in text and "Mine" not in text and "Not mine" not in text
    overdue = text.split("## Overdue commitments from others")[1]
    assert "sends the deck" in overdue and "books travel" not in overdue


class NoteStore:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def list(self, prefix: str = "", *, suffix: str = ".md") -> list[str]:
        return sorted(k for k in self.files if k.startswith(prefix) and k.endswith(suffix))

    def read(self, key: str) -> str:
        if key not in self.files:
            raise VaultNotFound(key)
        return self.files[key]

    def write(self, key: str, text: str, **_: Any) -> None:
        self.files[key] = text


def test_people_commitments_to_you(cfg: Any) -> None:
    items = _review_items(cfg)
    store = NoteStore()
    store.files["People/paul.md"] = render_person_note(
        speaker_id="paul", display_name="Paul Smith", aliases=["Paul"], notes="mine"
    )
    store.files["People/me.md"] = render_person_note(
        speaker_id="me", display_name="Davide", me=True
    )
    store.files["People/zed.md"] = render_person_note(speaker_id="zed", display_name="Zed")

    assert impact.sync_people_commitments(cfg, items, store=store, today="2026-12-07") == 1
    note = parse_person_note(store.files["People/paul.md"])
    assert len(note.commitments_to_you) == 2 and note.notes == "mine"
    assert note.commitments_to_you[0].startswith("Paul sends the deck (due 2026-12-01)")
    assert "## Commitments to you" not in store.files["People/zed.md"]
    # Unchanged: nothing written; resolved: the section goes away.
    assert impact.sync_people_commitments(cfg, items, store=store, today="2026-12-07") == 0
    assert impact.sync_people_commitments(cfg, [], store=store) == 1
    assert "## Commitments to you" not in store.files["People/paul.md"]
