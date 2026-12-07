"""Boards v2 phases 4-5: shifts on the web, Library evidence, Sources, reshaping
a stuck question, learning from undos, and the case wall (docs/plans/BOARDS_V2.md).

The research turn and the browser's page log are fakes; the model is the
``FakeModel`` of ``test_board_shift``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import BoardsConfig
from pawn_agent.utils.db import EmLabel, LibraryItem, _get_session
from pawn_core.vault import VaultNotFound
from pawn_server.core import api_server
from pawn_server.core import board_learn, board_shift, board_sources, board_web, boards
from pawn_server.core import board_ledger as ledger
from tests.test_board_shift import shiftworld  # noqa: F401  (fixture)
from tests.test_boards import cfg  # noqa: F401  (fixture)
from tests.test_brainmap import world  # noqa: F401  (fixture)
from tests.test_portal_api import AUTH, env  # noqa: F401  (fixture)

GOOD = "https://news.example.com/rob-q1"
OTHER = "https://docs.example.org/escalation"
BAD = "https://spam.bad.net/rob"


class FakeStore:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def read(self, key: str) -> str:
        if key not in self.files:
            raise VaultNotFound(key)
        return self.files[key]

    def write(self, key: str, text: str) -> None:
        self.files[key] = text


def _web(
    monkeypatch: pytest.MonkeyPatch, w: SimpleNamespace, findings: list[dict], opened: list[str]
) -> list[str]:
    prompts: list[str] = []
    w.cfg.vault = SimpleNamespace(agent_root="Pawn")
    w.cfg.browse = SimpleNamespace(server=SimpleNamespace(enabled=True), research_model=None)

    async def turn(c: Any, prompt: str, session_id: str, model: Any) -> str:
        prompts.append(prompt)
        import json

        return (
            "## Summary\nRob said no.\n\n```json\n" + json.dumps({"findings": findings}) + "\n```"
        )

    monkeypatch.setattr(board_web, "run_turn", turn)
    monkeypatch.setattr(board_web, "pages_opened", lambda dsn, a, b: list(opened))
    return prompts


def _run(w: SimpleNamespace, name: str = "", trigger: str = "manual", store: Any = None) -> dict:
    return asyncio.run(board_shift.run_shift(w.cfg, name or w.name, trigger=trigger, store=store))


# ── Sources ──────────────────────────────────────────────────────────────────


def test_sources_rules() -> None:
    assert board_sources.host_of("https://WWW.Example.com/x?y") == "example.com"
    assert board_sources.clean({"mode": "x", "allow": ["https://a.com/p", "a.com", "nope"]}) == {
        "mode": "open",
        "allow": ["a.com"],
        "deny": [],
    }
    open_ = {"mode": "open", "allow": [], "deny": ["bad.net"]}
    assert board_sources.allowed(open_, GOOD)
    assert not board_sources.allowed(open_, BAD)  # subdomain of a denied host
    assert not board_sources.allowed(open_, "ftp://x.com/a")
    only = {"mode": "allow_only", "allow": ["example.com"], "deny": []}
    assert board_sources.allowed(only, GOOD) and not board_sources.allowed(only, OTHER)
    c = SimpleNamespace(boards=BoardsConfig(shift={"domains": {"deny": ["bad.net"]}}))
    rules = board_sources.effective(c, {"sources": {"mode": "allow_only", "allow": ["x.org"]}})
    assert rules == {"mode": "allow_only", "allow": ["x.org"], "deny": ["bad.net"]}
    assert "Never read these sites: bad.net" in board_sources.describe(rules)


# ── the web ──────────────────────────────────────────────────────────────────


def test_a_shift_reads_the_web_on_the_top_gap(
    shiftworld: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    w = shiftworld
    board_sources.deny_host(w.cfg.db_dsn, w.name, "bad.net")
    w.subjects["q1"]["title"] = "Must we fix things with Rob first?"
    prompts = _web(
        monkeypatch,
        w,
        findings=[
            {"url": GOOD + "/", "title": "Rob on Q1", "quote": "We will not", "claim": "C1"},
            {"url": BAD, "title": "Spam", "quote": "x"},  # refused by Sources
            {"url": "https://never.opened/x", "title": "Made up"},  # not opened: dropped
        ],
        opened=[GOOD, OTHER, BAD],
    )
    store = FakeStore()
    shift = _run(w, store=store)
    assert shift["status"] == "done", shift
    st = shift["stats"]
    assert (st["pages"], st["web_found"], st["refused"]) == (3, 1, 1)
    assert "Never read these sites: bad.net" in prompts[0]
    assert "Read 3 web page(s); 1 became evidence. 1 not used (Sources)." in shift["report_md"]
    reads = board_web.list_reads(w.cfg.db_dsn, w.name)
    assert sorted(r["status"] for r in reads) == ["cited", "read", "refused"]
    cited = next(r for r in reads if r["status"] == "cited")
    assert cited["host"] == "news.example.com" and cited["quote"] == "We will not"
    # The cited page went through the tray onto the wall, as a web card.
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert f"read:{cited['id']}" in board["pins"]
    node = next(n for n in boards.build(w.cfg, w.name)["nodes"] if n["id"] == f"read:{cited['id']}")
    assert node["kind"] == "web" and node["meta"]["url"] == GOOD
    # The brief went under Reads/, and every page is in the log with its URL.
    assert cited["note_key"] in store.files and "## Pages opened" in store.files[cited["note_key"]]
    log = ledger.list_log(w.cfg.db_dsn, w.name, shift_id=shift["id"])
    assert {e["url"] for e in log if e["action"] in ("page_read", "page_refused")} == {
        GOOD,
        OTHER,
        BAD,
    }
    # An intake shift never reads the web; a per-board budget of 0 pages turns it off.
    boards.patch_board(w.cfg.db_dsn, w.name, budget={"max_pages": 0})
    assert boards.get_board(w.cfg.db_dsn, w.name)["budget"] == {"max_pages": 0.0}
    _run(w)
    assert len(prompts) == 1


def test_one_click_source_rules_and_undo(
    shiftworld: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    w = shiftworld
    _web(monkeypatch, w, findings=[{"url": GOOD, "title": "Rob"}], opened=[GOOD])
    _run(w)
    with pytest.raises(boards.BrainmapError):
        board_sources.deny_host(w.cfg.db_dsn, w.name, "not a site")
    out = board_sources.allow_only_from_reads(w.cfg.db_dsn, w.name)
    assert out["sources"] == {"mode": "allow_only", "allow": ["news.example.com"], "deny": []}
    out = board_sources.deny_host(w.cfg.db_dsn, w.name, OTHER)
    assert out["sources"]["deny"] == ["docs.example.org"]
    last = next(e for e in ledger.list_log(w.cfg.db_dsn, w.name) if e["action"] == "sources")
    ledger.undo(w.cfg, w.name, last["id"])
    assert boards.get_board(w.cfg.db_dsn, w.name)["sources"]["deny"] == []


# ── the Library ──────────────────────────────────────────────────────────────


def test_saved_articles_come_in_as_evidence(shiftworld: SimpleNamespace) -> None:  # noqa: F811
    w = shiftworld
    LibraryItem.__table__.create(sa.create_engine(w.cfg.db_dsn), checkfirst=True)
    w.subjects["q1"]["title"] = "Will the vendor escalation slip past March?"
    now = datetime.utcnow()
    with _get_session(w.cfg.db_dsn) as db:
        db.add(
            LibraryItem(
                id="L1",
                url="https://blog.example.com/rob",
                note_path="Library/rob.md",
                title="How Rob runs escalations",
                summary="He says no first.",
                origin={"subjects": [{"subject_id": "q1", "relation": "supports", "title": "Q"}]},
                saved_at=now,
            )
        )
        db.add(
            LibraryItem(
                id="L2",
                url="https://x.example.com/v",
                note_path="Library/v.md",
                title="Vendor escalation playbooks",
                summary="Escalation slips when the vendor stalls in March.",
                saved_at=now - timedelta(days=1),
            )
        )
        db.add(
            LibraryItem(
                id="L3",
                url="https://x.example.com/cake",
                note_path="Library/cake.md",
                title="Cake recipes",
                saved_at=now,
            )
        )
    shift = _run(w)
    assert shift["stats"]["library_found"] == 2
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert {"lib:L1", "lib:L2"} <= set(board["pins"]) and "lib:L3" not in board["pins"]
    node = next(n for n in boards.build(w.cfg, w.name)["nodes"] if n["id"] == "lib:L1")
    assert node["kind"] == "article" and node["meta"]["source_kind"] == "library"
    assert "saved article" in shift["report_md"]


# ── a stuck board reshapes before it stalls ─────────────────────────────────


def test_a_stuck_board_narrows_then_stalls(shiftworld: SimpleNamespace) -> None:  # noqa: F811
    w = shiftworld
    w.cfg.boards = BoardsConfig(stall_shifts=2)
    w.model.verdict["confidence"] = "low"
    w.model.reshape = {"action": "narrow", "question": "Did Rob agree in March?", "why": "tighter"}
    _run(w)
    _run(w)
    shift = _run(w)
    board = boards.get_board(w.cfg.db_dsn, w.name)
    assert board["state"] == "open"
    assert w.subjects[board["subject_id"]]["title"] == "Did Rob agree in March?"
    assert "narrowed the question" in shift["report_md"]
    # Still nothing: now it stalls and asks.
    _run(w)
    _run(w)
    assert boards.get_board(w.cfg.db_dsn, w.name)["state"] == "stalled"


def test_a_stuck_board_splits_and_undo_archives(shiftworld: SimpleNamespace) -> None:  # noqa: F811
    w = shiftworld
    w.cfg.boards = BoardsConfig(stall_shifts=1)
    w.model.verdict["confidence"] = "low"
    w.model.reshape = {
        "action": "split",
        "parts": [
            {"question": "Is Rob blocking?", "cards": [1]},
            {"question": "Is the vendor late?", "cards": [2]},
        ],
    }
    _run(w)
    shift = _run(w)
    assert "split the question" in shift["report_md"], shift["report_md"]
    titles = {b["title"]: b for b in boards.list_boards(w.cfg.db_dsn)}
    assert {"Is Rob blocking?", "Is the vendor late?"} <= set(titles)
    assert titles["Is Rob blocking?"]["pins"]
    split = next(e for e in ledger.list_log(w.cfg.db_dsn, w.name) if e["action"] == "split")
    ledger.undo(w.cfg, w.name, split["id"])
    live = {b["title"] for b in boards.list_boards(w.cfg.db_dsn)}
    assert "Is Rob blocking?" not in live


# ── learning ─────────────────────────────────────────────────────────────────


def _labels(dsn: str) -> list[EmLabel]:
    with _get_session(dsn) as db:
        rows = db.query(EmLabel).filter(EmLabel.target_kind == "board_shift").all()
        db.expunge_all()
        return rows


def test_undos_and_overrules_teach_and_standing_work_is_kept(
    shiftworld: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Any  # noqa: F811
) -> None:
    w = shiftworld
    EmLabel.__table__.create(sa.create_engine(w.cfg.db_dsn), checkfirst=True)
    boards.add_to_tray(w.cfg.db_dsn, w.name, ["item:it3"])
    w.model.discard = set()
    shift = _run(w)
    log = ledger.list_log(w.cfg.db_dsn, w.name, shift_id=shift["id"])
    place = next(e for e in log if e["action"] == "place" and e["target_ref"] == "obs:o9")
    ledger.undo(w.cfg, w.name, place["id"])
    # The user throws out a card Pawn placed: overruled.
    boards.sort_tray(w.cfg.db_dsn, w.name, ["item:it3"], "discard", why="noise")
    got = {(r.type, r.verdict, (r.features or {}).get("how")) for r in _labels(w.cfg.db_dsn)}
    assert ("place", "reject", "undo") in got and ("place", "reject", "overruled") in got
    text = next(r.text for r in _labels(w.cfg.db_dsn) if r.target_id == place["id"])
    assert "Rob refused" in text
    # The next sort prompt carries the correction.
    prompts: list[str] = []
    real = w.model.__call__

    async def spy(c: Any, prompt: str, **kw: Any) -> Any:
        prompts.append(prompt)
        return await real(c, prompt, **kw)

    monkeypatch.setattr(board_shift, "ask_json", spy)
    boards.add_to_tray(w.cfg.db_dsn, w.name, ["item:it1"])
    _run(w, trigger="drop")
    sort = next(p for p in prompts if "Cards waiting in the tray" in p)
    assert "The user undid these calls before" in sort and "Rob refused" in sort
    # A week later, what stood becomes a quiet accept (with an embedding).
    w.cfg.boards = BoardsConfig(label_after_days=0)
    monkeypatch.setattr(board_learn, "_now", lambda: datetime.utcnow() + timedelta(days=1))
    monkeypatch.setattr(
        "pawn_agent.core.emergence.labels.embed_many",
        lambda c, texts: [[0.1] * 1024 for _ in texts],
    )
    out = board_learn.sweep(w.cfg)
    assert out["accepted"] > 0 and out["embedded"] > 0
    assert {r.verdict for r in _labels(w.cfg.db_dsn)} == {"accept", "reject"}


def test_the_board_ranker_learns_and_filters(tmp_path: Any) -> None:
    c = SimpleNamespace(
        boards=BoardsConfig(learn_min_labels=8),
        sallm=SimpleNamespace(state_dir=str(tmp_path)),
        agent=SimpleNamespace(sallm=SimpleNamespace(state_dir=str(tmp_path))),
    )
    keep, drop = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    rows = [{"verdict": "accept", "type": "find", "embedding": keep}] * 6 + [
        {"verdict": "reject", "type": "find", "embedding": drop}
    ] * 6
    monkey = board_learn.model_path
    try:
        board_learn.model_path = lambda _c: tmp_path / "board_ranker.json"  # type: ignore
        meta = board_learn.train(c, rows)
        assert meta["status"] == "trained" and meta["accept"] == 6
        model = board_learn.load(c)
        assert board_learn.score(model, keep, "find") > 0.5 > board_learn.score(model, drop, "find")
        assert board_learn.score(model, [1.0, 0.0], "find") is None  # another embedder
        assert board_learn.train(c, rows[:4])["status"] == "too_few_labels"
    finally:
        board_learn.model_path = monkey  # type: ignore


# ── the case wall ────────────────────────────────────────────────────────────


def test_the_wall_shows_boards_and_what_they_share(
    shiftworld: SimpleNamespace,  # noqa: F811
) -> None:
    w = shiftworld
    _run(w)
    other = boards.create_board(w.cfg, title="Vendor", nodes=["obs:o9", "item:it3"])["name"]
    wall = boards.wall(w.cfg)
    tiles = {t["name"]: t for t in wall["boards"]}
    assert tiles[w.name]["leading"] == "Rob blocks the escalation"
    assert tiles[w.name]["last_shift"]["status"] == "done"
    assert tiles[other]["state"] == "draft"
    link = next(x for x in wall["links"] if {x["a"], x["b"]} == {w.name, other})
    assert "obs:o9" in link["refs"]
    # The shared card says where else it is.
    node = next(n for n in boards.build(w.cfg, w.name)["nodes"] if n["id"] == "obs:o9")
    assert node["meta"]["also_on"] == [{"name": other, "title": "Vendor"}]


def test_api_sources_reads_and_wall(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        name = client.post("/v1/portal/boards", headers=AUTH, json={"title": "Vendor"}).json()[
            "name"
        ]
        base = f"/v1/portal/boards/{name}"
        wall = client.get("/v1/portal/boards/wall", headers=AUTH)
        assert wall.status_code == 200, wall.text
        assert name in {t["name"] for t in wall.json()["boards"]}
        put = client.put(
            f"{base}/sources", headers=AUTH, json={"mode": "allow_only", "allow": ["a.com"]}
        )
        assert put.json()["sources"]["mode"] == "allow_only"
        deny = client.post(f"{base}/sources/deny", headers=AUTH, json={"site": "https://b.com/x"})
        assert deny.json()["sources"]["deny"] == ["b.com"]
        assert client.post(f"{base}/sources/allow-only", headers=AUTH).status_code == 409
        assert client.get(f"{base}/reads", headers=AUTH).json() == {"reads": [], "hosts": []}
        patched = client.patch(base, headers=AUTH, json={"budget": {"max_pages": 5, "x": 1}})
        assert patched.json()["budget"] == {"max_pages": 5.0}
