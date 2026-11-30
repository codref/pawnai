"""Item mute and source mute: items, observations, subjects, re-extraction."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import actions
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker import mute, pipeline
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerSourceMute,
    CoworkerSuppression,
    EmLabel,
    EmLink,
    EmObservation,
    EmSource,
    EmSubject,
    _get_session,
)
from pawn_core.database import Base

TABLES = [
    t.__table__
    for t in (
        CoworkerItem,
        CoworkerSourceMute,
        CoworkerSuppression,
        EmSource,
        EmObservation,
        EmSubject,
        EmLink,
        EmLabel,
    )
]


class MemStore:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def read(self, key: str) -> str:
        if key not in self.files:
            raise KeyError(key)
        return self.files[key]

    def write(self, key: str, text: str) -> None:
        self.files[key] = text

    def delete(self, key: str) -> None:
        self.files.pop(key, None)


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'mute.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=TABLES)
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        coworker=SimpleNamespace(items_dir="Pawn/Items", threads_dir="Pawn/Threads", me=[]),
    )


def _item(cfg: Any, ref: str, status: str = "new", text: str = "x") -> dict[str, Any]:
    return itemdb.insert_item(
        cfg.db_dsn,
        source_kind="session",
        source_ref=ref,
        kind="decision",
        text=text,
        fingerprint=f"fp-{ref}-{text}",
        status=status,
        note_key=f"Pawn/Items/{ref}-{text}.md",
    )


def _world(cfg: Any) -> None:
    """Two sources; subjects with only-muted, mixed and goal evidence."""
    now = datetime(2026, 11, 30)
    with _get_session(cfg.db_dsn) as db:
        db.add(EmSource(id="s1", kind="session", ref="noise", status="done"))
        db.add(EmSource(id="s2", kind="session", ref="real", status="done"))
        for oid, src in (("o1", "s1"), ("o2", "s1"), ("o3", "s2")):
            db.add(
                EmObservation(
                    id=oid, source_id=src, run_id="r", type="decision", text=oid, status="live"
                )
            )
        db.add(
            EmObservation(
                id="o4",
                source_id="s1",
                run_id="r0",
                type="decision",
                text="old",
                status="superseded",
            )
        )
        for sid, origin in (("only", "extracted"), ("mixed", "emergent"), ("goal", "goal")):
            db.add(
                EmSubject(
                    id=sid,
                    kind="thread",
                    title=sid,
                    slug=sid,
                    origin=origin,
                    status="active",
                    created_at=now,
                    updated_at=now,
                )
            )
        db.add(
            EmSubject(
                id="ledger",
                kind="decision",
                title="l",
                slug="l",
                origin="extracted",
                status="open",
                source_ref="noise",
            )
        )
        db.add(
            EmSubject(
                id="done", kind="thread", title="d", slug="d", origin="extracted", status="done"
            )
        )
        links = [("o1", "only"), ("o2", "mixed"), ("o3", "mixed"), ("o1", "goal"), ("o2", "done")]
        for n, (oid, sid) in enumerate(links):
            db.add(
                EmLink(
                    id=f"l{n}",
                    observation_id=oid,
                    subject_id=sid,
                    role="mentions",
                    linked_by="model",
                )
            )


def _status(cfg: Any, model: Any, key: str) -> str:
    with _get_session(cfg.db_dsn) as db:
        return db.get(model, key).status


def test_mute_and_unmute_source(cfg: SimpleNamespace) -> None:
    _world(cfg)
    store = MemStore()
    a = _item(cfg, "noise", "new", "a")
    b = _item(cfg, "noise", "snoozed", "b")
    filed = _item(cfg, "noise", "filed", "c")
    other = _item(cfg, "real", "new", "d")

    out = mute.mute_source(cfg, "session", "noise", reason="small talk", store=store)

    assert out["items"] == 2 and out["observations"] == 2 and out["subjects"] == 2
    assert mute.is_muted(cfg.db_dsn, "session", "noise")
    assert _status(cfg, CoworkerItem, a["id"]) == "muted"
    assert _status(cfg, CoworkerItem, b["id"]) == "muted"
    assert _status(cfg, CoworkerItem, filed["id"]) == "filed"
    assert _status(cfg, CoworkerItem, other["id"]) == "new"
    assert _status(cfg, EmObservation, "o1") == "muted"
    assert _status(cfg, EmObservation, "o3") == "live"
    assert _status(cfg, EmObservation, "o4") == "superseded"
    assert _status(cfg, EmSubject, "only") == "muted"
    assert _status(cfg, EmSubject, "ledger") == "muted"
    assert _status(cfg, EmSubject, "mixed") == "active"  # other live evidence
    assert _status(cfg, EmSubject, "goal") == "active"  # never muted by a source
    assert _status(cfg, EmSubject, "done") == "done"
    assert "status: muted" in store.files[a["note_key"]]
    assert [m["source_ref"] for m in mute.list_muted(cfg.db_dsn)] == ["noise"]

    restored = mute.unmute_source(cfg, "session", "noise", store=store)

    assert restored is not None
    assert not mute.is_muted(cfg.db_dsn, "session", "noise")
    assert _status(cfg, CoworkerItem, a["id"]) == "new"
    assert _status(cfg, CoworkerItem, b["id"]) == "new"
    assert _status(cfg, EmObservation, "o1") == "live"
    assert _status(cfg, EmSubject, "only") == "active"
    assert _status(cfg, EmSubject, "ledger") == "open"
    assert "status: new" in store.files[a["note_key"]]
    assert mute.unmute_source(cfg, "session", "noise") is None


def test_item_mute_unmute_and_bulk(cfg: SimpleNamespace) -> None:
    store = MemStore()
    a = _item(cfg, "s", "new", "a")
    b = _item(cfg, "s", "notified", "b")

    receipt = asyncio.run(actions.apply_action(cfg, a["id"], "mute", store=store))
    assert receipt.startswith("Muted")
    assert _status(cfg, CoworkerItem, a["id"]) == "muted"
    # Mute is not a reject: the fingerprint stays unsuppressed.
    assert itemdb.suppressed_fingerprints(cfg.db_dsn) == set()

    asyncio.run(actions.apply_action(cfg, a["id"], "unmute", store=store))
    assert _status(cfg, CoworkerItem, a["id"]) == "new"

    res = asyncio.run(actions.apply_bulk(cfg, [a["id"], b["id"]], "mute", store=store))
    assert res["count"] == 2
    assert {_status(cfg, CoworkerItem, i) for i in (a["id"], b["id"])} == {"muted"}
    with pytest.raises(ValueError):
        asyncio.run(actions.apply_bulk(cfg, [a["id"]], "delete", store=store))


def test_muted_source_skips_extraction(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    mute.mute_source(cfg, "session", "noise", store=MemStore())

    async def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("extraction must not run for a muted source")

    monkeypatch.setattr(pipeline, "_extract", _boom)
    out = asyncio.run(
        pipeline.process_source(
            cfg, source_kind="session", source_ref="noise", source_text="hi", store=MemStore()
        )
    )
    assert out == {"source_ref": "noise", "items": 0, "interrupts": 0, "muted": True}


def test_mute_label_is_background_and_not_trained() -> None:
    from pawn_agent.core.emergence.labels import ACTION_VERDICTS, TRAINING_VERDICTS

    assert ACTION_VERDICTS["mute"] == "background"
    assert "background" not in TRAINING_VERDICTS


def test_mute_endpoints(cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from pawn_server.core import api_server
    from pawn_agent.utils.config import ApiSection

    store = MemStore()
    monkeypatch.setattr(actions, "vault_store_from_config", lambda _c: store)
    cfg.api = ApiSection(token="tok")
    cfg.api_token = "tok"
    a = _item(cfg, "noise", "new", "a")
    b = _item(cfg, "noise", "new", "b")
    auth = {"Authorization": "Bearer tok"}

    with TestClient(api_server.create_app(cfg)) as client:
        r = client.post("/v1/items/bulk", json={"ids": [a["id"]], "action": "mute"}, headers=auth)
        assert r.status_code == 200 and r.json()["count"] == 1
        assert (
            client.post(
                "/v1/items/bulk", json={"ids": [a["id"]], "action": "delete"}, headers=auth
            ).status_code
            == 400
        )

        r = client.post("/v1/sources/mute", json={"source_ref": "noise"}, headers=auth)
        assert r.status_code == 200 and r.json()["source"]["items"] == 1
        listed = client.get("/v1/sources/muted", headers=auth).json()["sources"]
        assert [s["source_ref"] for s in listed] == ["noise"]
        muted = client.get("/v1/items?statuses=muted", headers=auth).json()
        assert {i["id"] for i in muted["items"]} == {a["id"], b["id"]}

        assert (
            client.post(
                "/v1/sources/unmute", json={"source_ref": "noise"}, headers=auth
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/sources/unmute", json={"source_ref": "noise"}, headers=auth
            ).status_code
            == 404
        )
    # The item muted on its own stays muted; the one the source muted comes back.
    assert _status(cfg, CoworkerItem, a["id"]) == "muted"
    assert _status(cfg, CoworkerItem, b["id"]) == "new"


# ── checks (phase 2) ──────────────────────────────────────────────────────


def test_checklist_for_a_day(cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.core.coworker import checks

    store = MemStore()
    old = _item(cfg, "s", "new", "old")
    mine = _item(cfg, "s", "new", "mine")
    later = _item(cfg, "s", "new", "later")
    finished = _item(cfg, "s", "new", "finished")
    for it, day in (
        (old, "2026-11-27"),
        (mine, "2026-11-30"),
        (later, "2026-12-02"),
        (finished, "2026-11-30"),
    ):
        asyncio.run(actions.apply_action(cfg, it["id"], "check", day, store=store))
    asyncio.run(actions.apply_action(cfg, finished["id"], "done", store=store))
    manual = checks.create_check(cfg, "  Invoice   sent? ", "2026-11-30")

    today = checks.checks_for_day(cfg.db_dsn, "2026-11-30", today="2026-11-30")
    assert [(c["text"], c["carried"], c["status"]) for c in today] == [
        ("old", True, "planned"),
        ("mine", False, "planned"),
        ("Invoice sent?", False, "planned"),
        ("finished", False, "done"),
    ]
    assert manual["source_kind"] == "manual" and manual["kind"] == "check"
    # A past day does not pull in carried checks; a future day shows its own.
    assert [
        c["text"] for c in checks.checks_for_day(cfg.db_dsn, "2026-11-27", today="2026-11-30")
    ] == ["old"]
    assert [
        c["text"] for c in checks.checks_for_day(cfg.db_dsn, "2026-12-02", today="2026-11-30")
    ] == ["later"]
    # Checks stay out of the inbox but stay active for boards.
    assert itemdb.count_items(cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES)) == 0
    assert itemdb.count_items(cfg.db_dsn, statuses=list(itemdb.ACTIVE_STATUSES)) == 4
    # A source mute leaves decided checks alone.
    mute.mute_source(cfg, "session", "s", store=store)
    assert _status(cfg, CoworkerItem, mine["id"]) == "planned"


def test_check_update_tool(cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.core.coworker import checks
    from pawn_agent.tools.day_plan_impl import check_update_impl, format_planner_day

    monkeypatch.setattr(actions, "vault_store_from_config", lambda _c: MemStore())
    out = check_update_impl(cfg, add="Ask Ada about the budget", date="2026-11-30")
    sid = out.split()[1]
    assert out == f"Check {sid} added on 2026-11-30."
    assert check_update_impl(cfg, item_id=sid, action="move", date="2026-12-01").startswith("Check")
    assert check_update_impl(cfg, item_id=sid, action="done") == f"Done {sid}."
    assert check_update_impl(cfg, item_id=sid, action="nope").startswith("Error")

    text = format_planner_day(
        {
            "date": "2026-12-01",
            "checks": checks.checks_for_day(cfg.db_dsn, "2026-12-01", today="2026-12-01"),
        }
    )
    assert f"- [x] Ask Ada about the budget ({sid})" in text
