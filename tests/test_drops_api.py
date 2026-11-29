"""Drops routes (/v1/portal/drops/*): create, timeline, nesting, proposals."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import ApiSection, CaptureConfig, CoworkerConfig, PortalConfig
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultNotFound, VaultStore, parse_frontmatter
from pawn_server.core import api_server, drops
from pawn_server.core.portal_models import PORTAL_TABLES
from tests.test_vault_store import FakeS3Client

AUTH = {"Authorization": "Bearer tok"}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'drops.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg = SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=0.05, portal_dir=""),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        portal=PortalConfig(),
        coworker=CoworkerConfig(),
        capture=CaptureConfig(),
        vault_watcher=SimpleNamespace(matrix_target="matrix"),
    )
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    return SimpleNamespace(cfg=cfg, store=store)


def _create(client: TestClient, text: str, **extra: Any) -> dict[str, Any]:
    res = client.post("/v1/portal/drops", json={"text": text, **extra}, headers=AUTH)
    assert res.status_code == 201, res.text
    return res.json()["receipt"]


def test_auth_required(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert client.get("/v1/portal/drops").status_code == 401
        assert client.post("/v1/portal/drops", json={"text": "x"}).status_code == 401


def test_create_and_list_today(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        receipt = _create(client, "Remember to renew the domain")
        assert receipt["note_key"].startswith("Pawn/Drops/")
        got = client.get("/v1/portal/drops", headers=AUTH).json()
        (drop,) = got["drops"]
        assert drop["id"] == receipt["id"]
        assert drop["text"] == "Remember to renew the domain"
        assert drop["status"] == "raw"
        assert client.post("/v1/portal/drops", json={"text": "  "}, headers=AUTH).status_code == 422
        assert client.get("/v1/portal/drops?date=nope", headers=AUTH).status_code == 400


def test_nest_into_new_thread_and_delete(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        a = _create(client, "Kitchen: pick tiles")
        b = _create(client, "Kitchen: ask for 3 quotes")
        moved = client.patch(
            f"/v1/portal/drops/{a['id']}",
            json={"thread_id": "new", "title": "Kitchen"},
            headers=AUTH,
        ).json()
        assert moved["status"] == "nested" and moved["thread_id"]
        thread = moved["thread_id"]
        client.patch(
            f"/v1/portal/drops/{b['id']}",
            json={"thread_id": thread, "parent_id": a["id"]},
            headers=AUTH,
        )
        meta, _ = parse_frontmatter(env.store.read(a["note_key"]))
        assert meta["thread"] == thread and meta["title"] == "Kitchen"
        got = client.get("/v1/portal/drops", headers=AUTH).json()
        assert [t["id"] for t in got["threads"]] == [thread]
        assert {d["id"]: d["parent_id"] for d in got["drops"]}[b["id"]] == a["id"]

        # Deleting the parent re-parents the child; the note is removed.
        assert client.delete(f"/v1/portal/drops/{a['id']}", headers=AUTH).status_code == 200
        with pytest.raises(VaultNotFound):
            env.store.read(a["note_key"])
        left = client.get("/v1/portal/drops", headers=AUTH).json()["drops"]
        assert [d["parent_id"] for d in left] == [None]
        bad = client.patch(f"/v1/portal/drops/{b['id']}", json={"parent_id": b["id"]}, headers=AUTH)
        assert bad.status_code == 400
        assert (
            client.patch("/v1/portal/drops/nope", json={"pinned": True}, headers=AUTH).status_code
            == 404
        )


def test_accept_and_reject_proposal(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        a = _create(client, "Call plumber")
        b = _create(client, "Call electrician")
        assert client.post(f"/v1/portal/drops/{a['id']}/accept", headers=AUTH).status_code == 409
        drops.set_proposal(env.cfg, a["id"], {"action": "new_thread", "title": "Contractors"})
        drops.set_proposal(env.cfg, b["id"], {"action": "new_thread", "title": "Nope"})
        out = client.post(f"/v1/portal/drops/{a['id']}/accept", headers=AUTH).json()
        assert out["status"] == "nested" and out["title"] == "Contractors" and out["thread_id"]
        rej = client.post(f"/v1/portal/drops/{b['id']}/reject", headers=AUTH).json()
        assert rej["status"] == "raw" and rej["proposal"] == {"action": "rejected"}


def test_promote_runs_coworker_note(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_process_note(cfg: Any, key: str, **_kw: Any) -> dict:
        seen.append(key)
        return {"items": 0}

    monkeypatch.setattr("pawn_agent.core.coworker.pipeline.process_note", fake_process_note)
    with TestClient(api_server.create_app(env.cfg)) as client:
        a = _create(client, "Send the invoice")
        res = client.post(f"/v1/portal/drops/{a['id']}/promote", headers=AUTH)
        assert res.status_code == 200 and seen == [a["note_key"]]
        listed = client.get("/v1/portal/drops", headers=AUTH).json()["drops"]
        assert listed[0]["extract"] is True


# ── background nesting ──────────────────────────────────────────────────────


def _fake(answers: list[str]) -> Any:
    calls: list[str] = []

    def complete(_cfg: Any, messages: list[dict], **_kw: Any) -> str:
        calls.append(messages[0]["content"])
        return answers.pop(0) if answers else ""

    complete.calls = calls  # type: ignore[attr-defined]
    return complete


def test_nest_pass_proposes_new_thread_then_attach(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        a = _create(client, "Kitchen: pick tiles")
        fake = _fake(['{"action":"new_thread","title":"Kitchen","confidence":0.9}'])
        stats = drops.nest_pass(env.cfg, env.store, fake)
        assert stats["proposed"] == 1
        got = client.get("/v1/portal/drops", headers=AUTH).json()["drops"][0]
        assert got["status"] == "proposed" and got["proposal"]["action"] == "new_thread"
        accepted = client.post(f"/v1/portal/drops/{a['id']}/accept", headers=AUTH).json()
        thread = accepted["thread_id"]
        assert thread and accepted["status"] == "nested"

        b = _create(client, "Kitchen: three quotes")
        answer = (
            '{"action":"attach","thread_id":"%s","parent_id":"%s","title":"Quotes","confidence":0.8}'
            % (thread, a["id"])
        )
        assert drops.nest_pass(env.cfg, env.store, _fake([answer]))["proposed"] == 1
        prop = next(
            d
            for d in client.get("/v1/portal/drops", headers=AUTH).json()["drops"]
            if d["id"] == b["id"]
        )
        assert prop["proposal"]["thread_id"] == thread and prop["proposal"]["parent_id"] == a["id"]
        out = client.post(f"/v1/portal/drops/{b['id']}/accept", headers=AUTH).json()
        assert out["thread_id"] == thread and out["parent_id"] == a["id"]
        assert out["title"] == "Quotes"


def test_nest_pass_ignores_unknown_ids_and_low_confidence(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        _create(client, "random thought")
        bad = '{"action":"attach","thread_id":"nope","parent_id":"nope","confidence":0.95}'
        stats = drops.nest_pass(env.cfg, env.store, _fake([bad]))
        assert stats["standalone"] == 1
        d = client.get("/v1/portal/drops", headers=AUTH).json()["drops"][0]
        assert d["status"] == "raw" and d["proposal"]["action"] == "standalone"
        # Already answered: not asked again.
        again = _fake(["{}"])
        assert drops.nest_pass(env.cfg, env.store, again)["seen"] == 0 and not again.calls

        _create(client, "other thought")
        low = '{"action":"new_thread","title":"Maybe","confidence":0.1}'
        assert drops.nest_pass(env.cfg, env.store, _fake([low]))["standalone"] == 1


def test_nest_pass_retries_bad_output_a_few_times_and_skips_rejected(env: SimpleNamespace) -> None:
    drops._tries.clear()
    with TestClient(api_server.create_app(env.cfg)) as client:
        a = _create(client, "unparseable one")
        for _ in range(5):
            drops.nest_pass(env.cfg, env.store, _fake(["not json"]))
        assert drops._tries[a["id"]] == drops.NEST_MAX_TRIES

        b = _create(client, "will be rejected")
        drops.nest_pass(
            env.cfg, env.store, _fake(['{"action":"new_thread","title":"T","confidence":0.9}'])
        )
        client.post(f"/v1/portal/drops/{b['id']}/reject", headers=AUTH)
        probe = _fake(['{"action":"new_thread","title":"T","confidence":0.9}'])
        drops.nest_pass(env.cfg, env.store, probe)
        assert not any("will be rejected" in c.split("NEW DROP:")[1] for c in probe.calls)


# ── voice / assistant entry points ──────────────────────────────────────────


def test_parse_voice_drop_and_ack() -> None:
    from pawn_agent.tools.drops_impl import drop_ack, parse_voice_drop

    assert parse_voice_drop("nota: chiama Anna") == "chiama Anna"
    assert parse_voice_drop("Note, buy milk\nand eggs") == "buy milk\nand eggs"
    assert parse_voice_drop("note che cosa hai detto") is None
    assert parse_voice_drop("nota:   ") is None
    assert parse_voice_drop("che ore sono") is None
    assert drop_ack("en") == "Noted." and drop_ack("it", True) == "Già annotato."
    assert drop_ack("de") == "Annotato."


def test_assistant_drops_endpoint(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert client.post("/v1/assistants/drops", json={"text": "x"}).status_code == 401
        res = client.post(
            "/v1/assistants/drops",
            json={"text": "!task call Anna", "device_id": "phone-1", "lang": "en"},
            headers=AUTH,
        )
        assert res.status_code == 201
        body = res.json()
        assert body["speak"] == "Noted." and body["receipt"]["duplicate"] is False
        meta, text = parse_frontmatter(env.store.read(body["receipt"]["note_key"]))
        assert meta["source"] == "voice" and meta["device"] == "phone-1"
        assert text.strip() == "call Anna"
        again = client.post(
            "/v1/assistants/drops", json={"text": "call Anna", "device_id": "phone-1", "lang": "en"}, headers=AUTH
        ).json()
        assert again["speak"] == "Already noted."
        assert client.post("/v1/assistants/drops", json={"text": " "}, headers=AUTH).status_code == 422
        listed = client.get("/v1/portal/drops", headers=AUTH).json()["drops"]
        assert [d["source"] for d in listed] == ["voice"] and listed[0]["extract"] is True
