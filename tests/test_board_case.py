"""Boards v2 phase 2: what the Case and Matrix views need from the server
(docs/plans/BOARDS_V2.md): the remembered view, a question for a draft,
claims, the "since you last looked" summary and the claims in the snapshot."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_server.core import api_server
from pawn_server.core import board_ledger as ledger
from pawn_server.core import boards
from pawn_server.core import brainmap as bm
from tests.test_boards import cfg  # noqa: F401  (fixture)
from tests.test_portal_api import AUTH, env  # noqa: F401  (fixture)


@pytest.fixture
def subjects(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """An in-memory em_subjects for set_question / add_claim."""
    store: dict[str, dict[str, Any]] = {}

    def create_subject(dsn: str, **f: Any) -> dict:
        sid = f"S{len(store) + 1}"
        store[sid] = {"id": sid, **f, "fields": dict(f.get("fields") or {})}
        return store[sid]

    def update_subject(dsn: str, sid: str, **f: Any) -> dict:
        store[sid].update(f)
        return store[sid]

    monkeypatch.setattr(boards.labels, "embed_many", lambda c, texts: [[0.0, 1.0]] * len(texts))
    monkeypatch.setattr(boards.subj, "create_subject", create_subject)
    monkeypatch.setattr(boards.subj, "update_subject", update_subject)
    monkeypatch.setattr(boards.subj, "get_subject", lambda dsn, sid: store.get(sid))
    return store


def test_the_view_is_remembered(cfg: SimpleNamespace) -> None:  # noqa: F811
    name = boards.create_board(cfg, title="Acme")["name"]
    assert boards.get_board(cfg.db_dsn, name)["view"] is None
    assert boards.patch_board(cfg.db_dsn, name, view="matrix")["view"] == "matrix"
    with pytest.raises(bm.BrainmapError):
        boards.patch_board(cfg.db_dsn, name, view="sideways")


def test_a_draft_gets_its_question_and_claims(
    cfg: SimpleNamespace, subjects: dict[str, dict[str, Any]]  # noqa: F811
) -> None:
    name = boards.create_board(cfg, title="Vendor notes")["name"]
    with pytest.raises(bm.BrainmapError, match="question first"):
        boards.add_claim(cfg, name, "Rob is overloaded")
    b = boards.set_question(cfg, name, "  Must we   fix things with Rob first? ")
    assert b["kind"] == "question" and b["state"] == "open"
    sid = b["subject_id"]
    assert subjects[sid]["title"] == "Must we fix things with Rob first?"
    assert subjects[sid]["fields"]["board"] == name
    # Typing it again rephrases the same question.
    boards.set_question(cfg, name, "Must we fix Rob first?")
    assert boards.get_board(cfg.db_dsn, name)["subject_id"] == sid
    assert subjects[sid]["title"] == "Must we fix Rob first?"

    out = boards.add_claim(cfg, name, "Rob is overloaded")
    claim = subjects[out["claim"]["meta"]["subject_id"]]
    assert claim["kind"] == "hypothesis" and claim["parent_id"] == sid
    assert claim["status"] == "active" and claim["origin"] == "user"
    assert [e["action"] for e in ledger.list_log(cfg.db_dsn, name)][:3] == [
        "claim_add",
        "question_edit",
        "question_set",
    ]
    with pytest.raises(bm.BrainmapError):
        boards.set_question(cfg, name, "   ")
    lens = boards.create_board(cfg, title="L", kind="lens", spec={"q": "x"})
    with pytest.raises(bm.BrainmapError, match="lens"):
        boards.set_question(cfg, lens["name"], "Why?")


def test_since_counts_what_others_did_after_the_last_look(
    cfg: SimpleNamespace,  # noqa: F811
) -> None:
    name = boards.create_board(cfg, title="Acme")["name"]
    seen = boards.get_board(cfg.db_dsn, name)["seen_at"]
    ledger.log(cfg.db_dsn, name, "link", actor="pawn", target_ref="obs:o1")
    ledger.log(cfg.db_dsn, name, "link", actor="pawn", target_ref="obs:o2")
    ledger.log(cfg.db_dsn, name, "drop", actor="lens", target_ref="obs:o3")
    ledger.log(cfg.db_dsn, name, "place", target_ref="obs:o3")  # the user's own: left out
    undone = ledger.log(cfg.db_dsn, name, "hunch", actor="pawn", target_ref="subject:h")
    with ledger._session(cfg.db_dsn) as db:
        db.get(ledger._models().PortalBoardLog, undone["id"]).undone_at = ledger._now()
    assert ledger.since(cfg.db_dsn, name, seen) == {"link": 2, "drop": 1}
    later = (ledger._now() + timedelta(minutes=1)).isoformat()
    assert ledger.since(cfg.db_dsn, name, later) == {}
    assert ledger.since(cfg.db_dsn, name, None) == {}


def test_claims_rank_by_what_goes_against_them() -> None:
    def node(nid: str, kind: str, **kw: Any) -> dict[str, Any]:
        return {"id": nid, "kind": kind, "title": nid, "status": "active", **kw}

    graph = {
        "meta": {"subject_id": "q"},
        "nodes": [
            node("subject:q", "question"),
            node("subject:a", "hypothesis"),
            node("subject:b", "hypothesis", proposed=True, status="proposed"),
            node("subject:gone", "hypothesis", status="dismissed"),
            node("subject:stray", "hypothesis"),
            node("obs:1", "scrap"),
            node("obs:2", "scrap"),
        ],
        "edges": [
            {"from": f"subject:{c}", "to": "subject:q", "role": "parent"}
            for c in ("a", "b", "gone")
        ]
        + [
            {"from": "obs:1", "to": "subject:a", "role": "evidence_for"},
            {"from": "obs:2", "to": "subject:a", "role": "contradicts"},
            {"from": "obs:1", "to": "subject:b", "role": "evidence_for"},
        ],
    }
    claims = boards.case_claims(graph)
    assert [(c["id"], c["for"], c["against"]) for c in claims] == [
        ("subject:b", 1, 0),
        ("subject:a", 1, 1),
    ]
    assert claims[0]["proposed"] is True


def test_api_question_claim_and_view(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        boards,
        "set_question",
        lambda c, board, q, store=None: calls.append(("q", board, q)) or {"name": board},
    )
    monkeypatch.setattr(
        boards,
        "add_claim",
        lambda c, board, t: calls.append(("c", board, t)) or {"claim": {"id": "subject:h"}},
    )
    with TestClient(api_server.create_app(env.cfg)) as client:
        name = client.post("/v1/portal/boards", headers=AUTH, json={"title": "Vendor"}).json()[
            "name"
        ]
        base = f"/v1/portal/boards/{name}"
        assert client.patch(base, headers=AUTH, json={"view": "case"}).json()["view"] == "case"
        assert client.patch(base, headers=AUTH, json={"view": "nope"}).status_code == 400
        assert client.post(f"{base}/question", headers=AUTH, json={"question": "Why?"}).is_success
        made = client.post(f"{base}/claims", headers=AUTH, json={"title": "Rob"})
        assert made.status_code == 201
        assert calls == [("q", name, "Why?"), ("c", name, "Rob")]
