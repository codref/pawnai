"""Boards v2 phase 1: the ledger (tray / placed / discarded), the activity log
and undo (docs/plans/BOARDS_V2.md)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from pawn_server.core import api_server
from pawn_server.core import board_ledger as ledger
from pawn_server.core import boards
from pawn_server.core import brainmap as bm
from tests.test_boards import _ids, cfg  # noqa: F401  (fixture)
from tests.test_brainmap import world  # noqa: F401  (fixture)
from tests.test_portal_api import AUTH, env  # noqa: F401  (fixture)


def _actions(cfg: SimpleNamespace, name: str) -> list[tuple[str, str, str]]:  # noqa: F811
    return [
        (e["action"], e["actor"], e["target_ref"] or "") for e in ledger.list_log(cfg.db_dsn, name)
    ]


def test_drops_wait_in_the_tray_and_sorting_puts_them_on_the_wall(
    cfg: SimpleNamespace, world: SimpleNamespace  # noqa: F811
) -> None:
    b = boards.create_board(cfg, title="Acme", nodes=["item:it2"])
    name = b["name"]
    assert b["state"] == "draft" and b["pins"] == ["item:it2"]  # chosen at creation: placed
    out = boards.add_to_tray(cfg.db_dsn, name, ["item:it1", "item:it2"])
    assert out["changed"] == ["item:it1"]  # a placed card stays on the wall
    assert out["tray"] == ["item:it1"] and out["tray_count"] == 1
    g = boards.build(cfg, name)
    assert "item:it1" not in _ids(g) and "item:it2" in _ids(g)
    assert g["meta"]["tray_count"] == 1
    # Sent to a board counts as filed, tray or wall.
    assert set(boards.filed_item_ids(cfg.db_dsn)) == {"it1", "it2"}

    boards.sort_tray(cfg.db_dsn, name, ["item:it1"], "place")
    assert "item:it1" in _ids(boards.build(cfg, name))
    boards.sort_tray(cfg.db_dsn, name, ["item:it1"], "discard", why="duplicate")
    board = boards.get_board(cfg.db_dsn, name)
    assert board["hidden"] == ["item:it1"] and "it1" not in boards.filed_item_ids(cfg.db_dsn)
    # Pawn does not bring back what the user threw away; the user can.
    boards.add_to_tray(cfg.db_dsn, name, ["item:it1"], actor="pawn", added_by="lens")
    assert boards.get_board(cfg.db_dsn, name)["hidden"] == ["item:it1"]
    boards.add_to_tray(cfg.db_dsn, name, ["item:it1"])
    assert boards.get_board(cfg.db_dsn, name)["tray"] == ["item:it1"]

    assert _actions(cfg, name) == [
        ("drop", "user", "item:it1"),
        ("discard", "user", "item:it1"),
        ("place", "user", "item:it1"),
        ("drop", "user", "item:it1"),
        ("place", "user", "item:it2"),
        ("create", "user", ""),
    ]
    with pytest.raises(bm.BrainmapError):
        boards.sort_tray(cfg.db_dsn, name, ["item:it1"], "sideways")


def test_tray_cards_resolve_and_discards_keep_their_reason(
    cfg: SimpleNamespace, world: SimpleNamespace  # noqa: F811
) -> None:
    name = boards.create_board(cfg, title="Acme")["name"]
    boards.add_to_tray(cfg.db_dsn, name, ["item:it1", "item:gone", "subject:t1"])
    boards.sort_tray(cfg.db_dsn, name, ["subject:t1"], "discard", why="too broad")
    tray = {c["ref"]: c for c in boards.tray_cards(cfg, name)}
    assert set(tray) == {"item:it1", "item:gone"}
    assert tray["item:it1"]["node"]["title"] == "Item 1"
    assert tray["item:gone"]["node"] is None
    [thrown] = boards.tray_cards(cfg, name, state="discarded")
    assert thrown["ref"] == "subject:t1" and thrown["why"] == "too broad"


def test_undo_reverses_moves_and_notes_but_not_past_a_later_change(
    cfg: SimpleNamespace, world: SimpleNamespace  # noqa: F811
) -> None:
    name = boards.create_board(cfg, title="Acme")["name"]
    [drop] = ledger.set_state(cfg.db_dsn, name, ["item:it1"], "tray")
    [place] = ledger.set_state(cfg.db_dsn, name, ["item:it1"], "placed")
    with pytest.raises(bm.BrainmapError) as refused:
        ledger.undo(cfg, name, drop["id"])
    assert refused.value.status == 409 and "undo that first" in str(refused.value)
    res = ledger.undo(cfg, name, place["id"])
    assert "tray" in res["receipt"] and res["entry"]["undoable"] is False
    assert boards.get_board(cfg.db_dsn, name)["tray"] == ["item:it1"]
    with pytest.raises(bm.BrainmapError):
        ledger.undo(cfg, name, place["id"])  # already undone
    ledger.undo(cfg, name, drop["id"])  # now the drop can go too
    assert ledger.entries(cfg.db_dsn, name) == []

    note = boards.add_note(cfg.db_dsn, name, title="Mira is overloaded")
    add_row = ledger.list_log(cfg.db_dsn, name, limit=1)[0]
    assert add_row["action"] == "note_add" and add_row["undoable"]
    boards.remove_nodes(cfg.db_dsn, name, [f"note:{note['id']}", "item:it2"])
    log = {e["action"]: e for e in ledger.list_log(cfg.db_dsn, name)}
    assert (
        log["remove"]["after"]["state"] == "discarded"
        and log["remove"]["why"] == "taken off by you"
    )
    with pytest.raises(bm.BrainmapError):
        ledger.undo(cfg, name, add_row["id"])  # the removal stands: undo that first
    ledger.undo(cfg, name, log["note_remove"]["id"])
    assert [n["id"] for n in boards.get_board(cfg.db_dsn, name)["notes"]] == [note["id"]]
    ledger.undo(cfg, name, add_row["id"])
    assert boards.get_board(cfg.db_dsn, name)["notes"] == []
    ledger.undo(cfg, name, log["remove"]["id"])
    assert "item:it2" not in boards.get_board(cfg.db_dsn, name)["hidden"]

    record = ledger.log(cfg.db_dsn, name, "tie", target_ref="item:it1")
    assert record["undoable"] is False
    with pytest.raises(bm.BrainmapError):
        ledger.undo(cfg, name, record["id"])
    with pytest.raises(bm.BrainmapError) as missing:
        ledger.undo(cfg, "other", record["id"])
    assert missing.value.status == 404


def test_undo_of_a_pawn_link_cuts_it(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    name = boards.create_board(cfg, title="Acme")["name"]
    cut: list[str] = []
    monkeypatch.setattr(bm, "cut", lambda c, edge_id: cut.append(edge_id) or {"receipt": "Cut."})
    row = ledger.log(
        cfg.db_dsn, name, "link", actor="pawn", target_ref="obs:o1", after={"link_id": "L9"}
    )
    assert "Pawn will not tie" in ledger.undo(cfg, name, row["id"])["receipt"]
    assert cut == ["link:L9"]


def test_deleting_a_board_drops_its_ledger(cfg: SimpleNamespace) -> None:  # noqa: F811
    name = boards.create_board(cfg, title="Acme", nodes=["item:it1"])["name"]
    boards.delete_board(cfg.db_dsn, name)
    assert ledger.entries(cfg.db_dsn, name) == [] and ledger.list_log(cfg.db_dsn, name) == []


def test_api_drops_sorts_logs_and_undoes(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        name = client.post("/v1/portal/boards", headers=AUTH, json={"title": "Vendor"}).json()[
            "name"
        ]
        base = f"/v1/portal/boards/{name}"
        dropped = client.post(f"{base}/pins", headers=AUTH, json={"node_ids": ["note:x", "obs:o1"]})
        assert dropped.status_code == 200, dropped.text
        assert dropped.json()["tray"] == ["obs:o1"]  # notes are not dropped
        placed = client.post(
            f"{base}/pins", headers=AUTH, json={"node_ids": ["obs:o2"], "place": True}
        ).json()
        assert placed["pins"] == ["obs:o2"]
        sorted_ = client.post(
            f"{base}/tray",
            headers=AUTH,
            json={"node_ids": ["obs:o1"], "to": "discard", "why": "noise"},
        ).json()
        assert sorted_["hidden"] == ["obs:o1"]
        assert (
            client.post(
                f"{base}/tray", headers=AUTH, json={"node_ids": ["obs:o1"], "to": "nope"}
            ).status_code
            == 400
        )
        tray = client.get(f"{base}/tray?state=discarded", headers=AUTH).json()["cards"]
        assert [c["ref"] for c in tray] == ["obs:o1"] and tray[0]["why"] == "noise"
        log = client.get(f"{base}/log", headers=AUTH).json()["entries"]
        assert [e["action"] for e in log[:3]] == ["discard", "place", "drop"]
        undone = client.post(f"{base}/log/{log[0]['id']}/undo", headers=AUTH)
        assert undone.status_code == 200, undone.text
        assert client.get(base, headers=AUTH).json()["tray"] == ["obs:o1"]
        assert client.post(f"{base}/log/{log[0]['id']}/undo", headers=AUTH).status_code == 409
        assert client.get("/v1/portal/boards/nope/log", headers=AUTH).status_code == 404


def test_the_night_logs_its_links_and_hunches_on_the_board(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from pawn_agent.core.emergence import board_night

    name = boards.create_board(cfg, title="Why does B slip?")["name"]
    monkeypatch.setattr(board_night.subj, "link_id", lambda dsn, oid, sid: f"L-{oid}")
    linked = [{"id": "o1", "role": "evidence_against", "why": "Rob denied it", "text": "No delay"}]
    hunches = [{"id": "H1", "title": "B is understaffed", "fields": {"critic": "plausible"}}]
    board_night._log_night(cfg, name, {"id": "Q1"}, linked, hunches)
    rows = {e["action"]: e for e in ledger.list_log(cfg.db_dsn, name)}
    link = rows["link"]
    assert link["actor"] == "pawn" and link["why"] == "Rob denied it" and link["undoable"]
    assert link["after"]["link_id"] == "L-o1" and link["target_ref"] == "obs:o1"
    assert rows["hunch"]["target_ref"] == "subject:H1" and not rows["hunch"]["undoable"]
