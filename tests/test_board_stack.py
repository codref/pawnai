"""Boards v2 phase 0: restated evidence stacks, the web around one card, and
the reason a card is on the board (docs/plans/BOARDS_V2.md)."""

from __future__ import annotations

from typing import Any

from pawn_server.core import board_stack
from pawn_server.core import brainmap as bm


def _scrap(nid: str, speaker: str = "", **meta: Any) -> dict[str, Any]:
    return {
        "id": nid,
        "kind": "scrap",
        "title": f"text {nid}",
        "proposed": False,
        "meta": {"speaker": speaker or None, "source_ref": f"s-{nid}", **meta},
    }


def _edge(frm: str, to: str, role: str = "evidence_for", why: str = "") -> dict[str, Any]:
    return bm._edge(f"link:{frm}:{to}", frm, to, role, "pawn", cuttable=True, why=why or None)


def _world() -> tuple[dict, dict, dict]:
    nodes = {
        "obs:a": _scrap("obs:a", "Mira"),
        "obs:b": _scrap("obs:b", "Mira"),  # a restatement of a, same speaker
        "obs:c": _scrap("obs:c", "Tom"),  # restates a, different speaker, shares the question
        "obs:d": _scrap("obs:d", "Tom"),  # says the same, but nothing in common with a
        "obs:e": _scrap("obs:e", "Mira"),  # same speaker, different point
        "subject:q": {"id": "subject:q", "kind": "question", "title": "Q", "meta": {}},
    }
    edges = {
        e["id"]: e
        for e in (
            _edge("obs:a", "subject:q"),
            _edge("obs:b", "subject:q"),
            _edge("obs:c", "subject:q"),
            _edge("obs:e", "subject:q"),
        )
    }
    same = [1.0, 0.0, 0.0]
    vectors = {
        "obs:a": same,
        "obs:b": [0.95, 0.31, 0.0],
        "obs:c": [0.9, 0.0, 0.43],
        "obs:d": same,
        "obs:e": [0.0, 1.0, 0.0],
    }
    return nodes, edges, vectors


def test_restatements_fold_into_one_stack() -> None:
    nodes, edges, vectors = _world()
    aliases = board_stack.stack_scraps(nodes, edges, vectors)
    assert aliases == {"obs:b": "obs:a", "obs:c": "obs:a"}
    assert "obs:b" not in nodes and "obs:c" not in nodes
    head = nodes["obs:a"]["meta"]
    assert [s["id"] for s in head["stack"]] == ["obs:b", "obs:c"]
    assert head["stack_sources"] == 3 and head["stack_speakers"] == 2
    # d says the same thing but shares no speaker or string with a; e is another point.
    assert {"obs:d", "obs:e"} <= set(nodes)
    # Strings of folded cards move to the head, without duplicates.
    to_q = [e for e in edges.values() if e["to"] == "subject:q"]
    assert sorted(e["from"] for e in to_q) == ["obs:a", "obs:e"]


def test_kept_cards_are_never_folded_and_ghosts_follow_the_head() -> None:
    nodes, edges, vectors = _world()
    aliases = board_stack.stack_scraps(nodes, edges, vectors, keep=["obs:b"])
    # b is pinned: it heads the stack instead of folding under a.
    assert "obs:b" in nodes and aliases.get("obs:a") == "obs:b"
    ghosts = [
        {"id": "g1", "from": "obs:a", "to": "subject:t", "role": "mentions"},
        {"id": "g2", "from": "obs:b", "to": "subject:t", "role": "mentions"},
        {"id": "g3", "from": "obs:a", "to": "obs:b", "role": "mentions"},
    ]
    assert board_stack.remap(ghosts, aliases) == [{**ghosts[0], "from": "obs:b"}]


def test_proposed_cards_and_cards_without_vectors_stay_apart() -> None:
    nodes, edges, vectors = _world()
    nodes["obs:b"]["proposed"] = True
    del vectors["obs:c"]
    assert board_stack.stack_scraps(nodes, edges, vectors) == {}


def test_annotate_why_prefers_a_real_role_over_a_mention() -> None:
    nodes = {
        "obs:a": _scrap("obs:a"),
        "subject:q": {"id": "subject:q", "kind": "question", "meta": {}},
    }
    edges = [
        _edge("obs:a", "subject:t", "mentions", "loosely about the launch"),
        _edge("obs:a", "subject:q", "evidence_against", "Rob says the opposite"),
        _edge("subject:q", "subject:t", "parent", "ignored: a question is not evidence"),
    ]
    bm.annotate_why(nodes, edges)
    assert nodes["obs:a"]["meta"]["why"] == "Rob says the opposite"
    assert nodes["obs:a"]["meta"]["why_role"] == "evidence_against"
    assert "why" not in nodes["subject:q"]["meta"]


def test_edges_carry_why_only_when_there_is_one() -> None:
    assert "why" not in bm._edge("e", "a", "b", "mentions", "pawn", cuttable=True)
    assert bm._edge("e", "a", "b", "mentions", "pawn", cuttable=True, why="w")["why"] == "w"


def _chain(n: int) -> dict[str, Any]:
    """item:0 — s1 — s2 — … plus a fan of 30 people around item:0."""
    nodes = [{"id": "item:0", "kind": "item"}]
    edges = []
    for i in range(1, n + 1):
        nodes.append({"id": f"s{i}", "kind": "thread"})
        edges.append({"id": f"e{i}", "from": f"s{i - 1}" if i > 1 else "item:0", "to": f"s{i}"})
    for i in range(30):
        nodes.append({"id": f"p{i}", "kind": "person"})
        edges.append({"id": f"f{i}", "from": "item:0", "to": f"p{i}"})
    return {"board": "items", "nodes": nodes, "edges": edges, "suggestions": [], "truncated": True}


def test_ego_keeps_two_hops_and_caps_the_cards() -> None:
    g = bm.ego(_chain(4), "item:0", hops=2, cap=100)
    ids = {n["id"] for n in g["nodes"]}
    assert {"item:0", "s1", "s2"} <= ids and "s3" not in ids
    assert g["meta"]["web"] == "item:0" and g["truncated"] is False
    assert all(e["from"] in ids and e["to"] in ids for e in g["edges"])
    capped = bm.ego(_chain(4), "item:0", cap=25)
    assert len(capped["nodes"]) == 25 and capped["nodes"][0]["id"] == "item:0"


def test_ego_leaves_the_graph_alone_when_the_center_is_missing() -> None:
    g = _chain(2)
    assert bm.ego(g, "item:nope") is g
