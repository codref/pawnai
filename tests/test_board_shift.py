"""Boards v2 phase 3: shifts (docs/plans/BOARDS_V2.md).

The model is a fake keyed on the prompt; subjects live in the ``world``
fixture of ``test_brainmap`` plus the claims a shift creates.
"""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils.config import BoardsConfig
from pawn_server.core import api_server
from pawn_server.core import board_ledger as ledger
from pawn_server.core import board_shift, boards
from tests.test_boards import cfg  # noqa: F401  (fixture)
from tests.test_brainmap import world  # noqa: F401  (fixture)
from tests.test_portal_api import AUTH, env  # noqa: F401  (fixture)


def _numbered(prompt: str, after: str) -> dict[int, str]:
    """``N. text`` lines of *prompt* after the line containing *after*."""
    tail = prompt.split(after, 1)[1]
    return {int(n): t for n, t in re.findall(r"^(\d+)\. (.*)$", tail, flags=re.M)}


class FakeModel:
    """Answers the sort, score, verdict and draft prompts."""

    def __init__(self) -> None:
        self.discard = {"Item 3"}
        self.verdict: dict[str, Any] = {
            "leading": "C1",
            "confidence": "high",
            "summary": "Rob blocks it.",
            "changed": "Rob refused twice.",
            "gaps": ["Did Rob agree to the Q1 path?"],
            "retire": [],
            "new_claims": [],
        }
        self.draft: dict[str, Any] = {}
        self.reshape: dict[str, Any] = {"action": "none"}
        # Cards rated against C1 (the leading claim) instead of for it.
        self.against_lead: set[str] = set()
        self.calls: list[str] = []

    async def __call__(self, c: Any, prompt: str, **kw: Any) -> Any:
        kw["budget"].spend()
        if "Cards waiting in the tray" in prompt:
            self.calls.append("sort")
            cards = _numbered(prompt, "Cards waiting in the tray")
            return {
                "cards": [
                    {
                        "n": n,
                        "action": "discard" if any(d in t for d in self.discard) else "place",
                        "why": "noise" if any(d in t for d in self.discard) else "bears on it",
                    }
                    for n, t in cards.items()
                ]
            }
        if "say how it bears on each claim" in prompt:
            self.calls.append("score")
            facts = _numbered(prompt, "Evidence:")
            return {
                "ratings": [
                    r
                    for n, t in facts.items()
                    for r in (
                        {
                            "f": n,
                            "claim": "C1",
                            "rating": (
                                "against" if any(a in t for a in self.against_lead) else "for"
                            ),
                            "why": "fits",
                        },
                        {"f": n, "claim": "C2", "rating": "against", "why": "does not"},
                    )
                ]
            }
        if "Give the current verdict" in prompt:
            self.calls.append("verdict")
            return dict(self.verdict)
        if "has no question yet" in prompt:
            self.calls.append("draft")
            return dict(self.draft)
        if "has not moved for" in prompt:
            self.calls.append("reshape")
            return dict(self.reshape)
        raise AssertionError(prompt[:200])


@pytest.fixture
def shiftworld(
    cfg: SimpleNamespace, world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> SimpleNamespace:
    """A question board on q1 with two claims, two items on the wall."""
    cfg.boards = BoardsConfig()
    subjects = world.subjects

    def create_subject(dsn: str, **f: Any) -> dict:
        sid = f"S{len(subjects) + 1}"
        subjects[sid] = {
            "id": sid,
            "slug": sid,
            "momentum": 0,
            "source_ref": None,
            "note_key": None,
            "parent_id": None,
            **f,
            "fields": dict(f.get("fields") or {}),
        }
        return subjects[sid]

    def update_subject(dsn: str, sid: str, **f: Any) -> dict:
        subjects[sid].update(f)
        return subjects[sid]

    def set_status(dsn: str, sid: str, status: str, **kw: Any) -> dict:
        subjects[sid]["status"] = status
        return subjects[sid]

    monkeypatch.setattr(boards.subj, "create_subject", create_subject)
    monkeypatch.setattr(boards.subj, "update_subject", update_subject)
    monkeypatch.setattr(boards.subj, "set_status", set_status)
    monkeypatch.setattr(boards.labels, "embed_many", lambda c, texts: [[0.0, 1.0]] * len(texts))
    monkeypatch.setattr(boards, "_evidence_obs", lambda *a, **k: [])
    world.observations["o9"] = {
        "id": "o9",
        "type": "claim",
        "text": "Rob refused the Q1 escalation path",
        "status": "live",
        "embedding": [0.0, 1.0],
        "source_ref": "weekly",
    }
    pool = [
        {**world.observations["o9"], "speaker_name": "Rob", "created_at": None},
        {"id": "far", "text": "Lunch menu", "embedding": [1.0, 0.0], "status": "live"},
    ]
    monkeypatch.setattr(boards.subj, "recent_observations", lambda dsn, **kw: list(pool))
    model = FakeModel()
    monkeypatch.setattr(board_shift, "ask_json", model)
    b = boards.create_board(
        cfg, title="Rob", kind="question", subject_id="q1", nodes=["item:it1", "item:it2"]
    )
    a = boards.add_claim(cfg, b["name"], "Rob blocks the escalation")["claim"]["id"]
    c = boards.add_claim(cfg, b["name"], "The vendor is the problem")["claim"]["id"]
    return SimpleNamespace(cfg=cfg, name=b["name"], model=model, claims=[a, c], subjects=subjects)


def _run(c: Any, name: str, trigger: str = "manual") -> dict[str, Any]:
    return asyncio.run(board_shift.run_shift(c, name, trigger=trigger))


def test_a_shift_finds_sorts_rates_and_judges(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    boards.add_to_tray(w.cfg.db_dsn, w.name, ["item:it3"])
    shift = _run(w.cfg, w.name)
    assert shift["status"] == "done", shift
    board = boards.get_board(w.cfg.db_dsn, w.name)
    # Found o9 near the question, sorted it onto the wall; it3 was noise.
    assert board["tray"] == [] and "obs:o9" in board["pins"]
    assert "item:it3" in board["hidden"]
    assert shift["stats"]["found"] == 1 and shift["stats"]["discarded"] == 1
    cells = {(r["ref"], r["claim_ref"]): r["rating"] for r in ledger.ratings(w.cfg.db_dsn, w.name)}
    assert cells[("obs:o9", w.claims[0])] == "for" and cells[("obs:o9", w.claims[1])] == "against"
    # The ratings are strings on the board, so the Case view sorts by them.
    g = boards.build(w.cfg, w.name)
    roles = {(e["from"], e["to"]): e["role"] for e in g["edges"]}
    assert roles[("obs:o9", w.claims[1])] == "evidence_against"
    v = board["verdict"]
    assert v["claim_id"] == w.claims[0].removeprefix("subject:") and v["confidence"] == "high"
    assert v["gaps"] == ["Did Rob agree to the Q1 path?"] and v["quiet"] == 0
    assert "Leaning: **Rob blocks the escalation**" in shift["report_md"]
    log = ledger.list_log(w.cfg.db_dsn, w.name, shift_id=shift["id"])
    assert {"drop", "place", "discard", "rate", "verdict", "shift_report"} <= {
        e["action"] for e in log
    }
    assert w.model.calls == ["sort", "score", "verdict"]


def test_undo_shift_puts_the_board_back(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    shift = _run(w.cfg, w.name)
    out = board_shift.undo_shift(w.cfg, w.name, shift["id"])
    assert out["undone"] > 0 and out["kept"] == []
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert "obs:o9" not in board["pins"] + board["tray"]
    assert ledger.ratings(w.cfg.db_dsn, w.name) == []
    assert board["verdict"] is None and out["shift"]["status"] == "undone"
    with pytest.raises(boards.BrainmapError):
        board_shift.undo_shift(w.cfg, w.name, shift["id"])


def test_quiet_confident_shifts_conclude_and_a_drop_against_reopens(
    shiftworld: SimpleNamespace,
) -> None:
    w = shiftworld
    _run(w.cfg, w.name)  # rates o9 + the wall: diagnostic
    _run(w.cfg, w.name)  # nothing new: quiet 1
    assert boards.get_board(w.cfg.db_dsn, w.name)["state"] == "open"
    third = _run(w.cfg, w.name)  # quiet 2 = settle_shifts
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert board["state"] == "concluded", third["report_md"]
    assert "concluded" in third["report_md"]
    q = w.subjects["q1"]
    assert q["fields"]["verdict"]["answer"] == "Rob blocks the escalation"
    assert "## Verdict" in q["state_md"]
    # Night shifts leave a concluded board alone.
    assert asyncio.run(board_shift.night(w.cfg)) == {}
    # A dropped card that goes against the answer reopens it.
    boards.add_to_tray(w.cfg.db_dsn, w.name, ["item:it3"])
    w.model.discard = set()
    w.model.against_lead = {"Item 3"}
    _run(w.cfg, w.name, "drop")
    assert boards.get_board(w.cfg.db_dsn, w.name)["state"] == "open"


def test_a_board_with_no_movement_stalls_and_asks(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    w.cfg.boards = BoardsConfig(stall_shifts=2)
    w.model.verdict["confidence"] = "low"
    _run(w.cfg, w.name)
    _run(w.cfg, w.name)
    last = _run(w.cfg, w.name)
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert board["state"] == "stalled"
    assert board["verdict"]["ask"] == "Did Rob agree to the Q1 path?"
    assert "Can you help with this?" in last["report_md"]
    # Undo the stall from the log, like any action.
    stall = next(e for e in ledger.list_log(w.cfg.db_dsn, w.name) if e["action"] == "stall")
    ledger.undo(w.cfg, w.name, stall["id"])
    assert boards.get_board(w.cfg.db_dsn, w.name)["state"] == "open"


def test_verdict_retires_and_adds_claims_within_the_cap(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    w.cfg.boards = BoardsConfig(max_open_claims=3)
    w.model.verdict.update(
        retire=[{"claim": "C2", "why": "ruled out"}],
        new_claims=[{"text": "Budget freeze", "why": "two notes"}, {"text": "Too many"}],
    )
    shift = _run(w.cfg, w.name)
    assert w.subjects[w.claims[1].removeprefix("subject:")]["status"] == "dismissed"
    added = [s for s in w.subjects.values() if s.get("title") == "Budget freeze"]
    assert len(added) == 1 and added[0]["parent_id"] == "q1"
    assert not [s for s in w.subjects.values() if s.get("title") == "Too many"]
    assert shift["stats"]["claims_retired"] == ["The vendor is the problem"]
    retire = next(e for e in ledger.list_log(w.cfg.db_dsn, w.name) if e["action"] == "claim_retire")
    ledger.undo(w.cfg, w.name, retire["id"])
    assert w.subjects[w.claims[1].removeprefix("subject:")]["status"] == "active"


def test_a_draft_finds_its_question(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    name = boards.create_board(
        w.cfg, title="Notes", nodes=["item:it1", "item:it2", "item:it3", "obs:o9"]
    )["name"]
    w.model.draft = {
        "themes": [{"name": "Rob", "cards": [1, 2]}],
        "questions": [{"question": "Must we fix things with Rob first?", "cards": [1, 2, 3]}],
    }
    shift = _run(w.cfg, name)
    board = boards.get_board(w.cfg.db_dsn, name)
    assert board["kind"] == "question" and board["state"] == "open"
    assert w.subjects[board["subject_id"]]["title"] == "Must we fix things with Rob first?"
    assert "set the board's question" in shift["report_md"]
    board_shift.undo_shift(w.cfg, name, shift["id"])
    board = boards.get_board(w.cfg.db_dsn, name)
    assert board["kind"] == "manual" and board["state"] == "draft" and not board["subject_id"]
    # Below the coverage bar it only keeps the candidates.
    w.model.draft["questions"][0]["cards"] = [1]
    _run(w.cfg, name)
    board = boards.get_board(w.cfg.db_dsn, name)
    assert board["kind"] == "manual"
    assert board["verdict"]["candidates"][0]["coverage"] == 0.25


def test_autonomy_off_skips_and_propose_leaves_ghosts(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    boards.patch_board(w.cfg.db_dsn, w.name, autonomy="off")
    assert _run(w.cfg, w.name)["status"] == "skipped"
    boards.patch_board(w.cfg.db_dsn, w.name, autonomy="propose")
    _run(w.cfg, w.name)
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert "obs:o9" in board["tray"]  # found, but only proposed for the wall
    props = boards.list_proposals(w.cfg.db_dsn, w.name)
    assert [p["payload"]["node"] for p in props] == ["obs:o9"]
    assert ledger.ratings(w.cfg.db_dsn, w.name) == []
    boards.patch_board(w.cfg.db_dsn, w.name, autonomy="")
    assert boards.get_board(w.cfg.db_dsn, w.name)["autonomy"] is None


def test_a_spent_budget_stops_cleanly(shiftworld: SimpleNamespace) -> None:
    w = shiftworld
    w.cfg.boards = BoardsConfig(shift={"max_llm_calls": 3})
    boards.add_to_tray(w.cfg.db_dsn, w.name, ["item:it3"])
    shift = _run(w.cfg, w.name, "drop")  # a quarter, but at least 3 calls
    assert shift["status"] in ("done", "stopped")
    w.cfg.boards = BoardsConfig(shift={"max_llm_calls": 0})
    shift = _run(w.cfg, w.name)
    assert shift["status"] == "stopped" and "budget" in shift["report_md"]


def test_drops_are_debounced_into_one_intake_shift(
    shiftworld: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = shiftworld
    w.cfg.boards = BoardsConfig(shift={"drop_debounce_s": 0.05})
    started: list[str] = []
    monkeypatch.setattr(
        board_shift, "start", lambda c, name, trigger, store=None: started.append(trigger)
    )

    async def main() -> None:
        assert board_shift.on_drop(w.cfg, w.name)
        assert board_shift.on_drop(w.cfg, w.name)
        await asyncio.sleep(0.15)

    asyncio.run(main())
    assert started == ["drop"]
    boards.patch_board(w.cfg.db_dsn, w.name, autonomy="off")
    assert board_shift.on_drop(w.cfg, w.name) is False


def test_api_shift_routes(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    async def fake_run(
        c: Any, name: str, *, trigger: str, store: Any = None, shift_id: str = "", **kw: Any
    ) -> dict:
        board_shift._update(c.db_dsn, shift_id, status="done", report_md="ok")
        return board_shift.get_shift(c.db_dsn, name, shift_id)

    monkeypatch.setattr(board_shift, "run_shift", fake_run)
    with TestClient(api_server.create_app(env.cfg)) as client:
        name = client.post("/v1/portal/boards", headers=AUTH, json={"title": "Vendor"}).json()[
            "name"
        ]
        base = f"/v1/portal/boards/{name}"
        started = client.post(f"{base}/shifts", headers=AUTH)
        assert started.status_code == 200, started.text
        sid = started.json()["id"]
        listed = client.get(f"{base}/shifts", headers=AUTH).json()["shifts"]
        assert listed[0]["id"] == sid
        assert client.get(f"{base}/shifts/{sid}", headers=AUTH).json()["board"] == name
        assert client.post(f"{base}/shifts/stop", headers=AUTH).status_code in (200, 409)
        assert (
            client.patch(base, headers=AUTH, json={"autonomy": "off"}).json()["autonomy"] == "off"
        )
        assert client.post(f"{base}/shifts", headers=AUTH).status_code == 409
        assert client.patch(base, headers=AUTH, json={"autonomy": "maybe"}).status_code == 400
        assert client.post(f"{base}/reopen", headers=AUTH).json()["state"] == "draft"
