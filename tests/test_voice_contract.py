"""The voice endpoint still produces the golden transcripts in contracts/voice/.

Both assistant clients replay those files in their own tests, so a change here
that breaks this test breaks the clients too: update contracts/, run
scripts/sync-contracts.sh, and fix the clients in the same change.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_agent.core.agent_runner import AgentRunResult
from pawn_agent.utils.config import ApiSection, DevicesConfig
from pawn_server.core import api_server

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
AUTH = {"Authorization": "Bearer tok"}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """Events in order; comments (keep-alives) dropped."""
    out: list[tuple[str, dict]] = []
    for block in text.split("\n\n"):
        event, data = "message", []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
        if data:
            out.append((event, json.loads("\n".join(data))))
    return out


def golden(name: str) -> list[tuple[str, dict]]:
    return parse_sse((CONTRACTS / "voice" / name).read_text(encoding="utf-8"))


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=30),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=f"sqlite:///{tmp_path / 'contract.db'}",
        devices=DevicesConfig(mirror_voice_to_portal=False),
    )


def _post(cfg: Any, message: str) -> list[tuple[str, dict]]:
    with TestClient(api_server.create_app(cfg)) as client:
        res = client.post(
            "/v1/pawn/voice",
            headers=AUTH,
            json={"conversation": "voice:contract", "message": message, "access": "chat", "lang": "it"},
        )
    assert res.status_code == 200
    return parse_sse(res.text)


def test_turn_matches_golden(cfg: SimpleNamespace, monkeypatch: Any) -> None:
    async def fake_turn(**kwargs: Any) -> AgentRunResult:
        kwargs["on_progress"]("tool", {"gen_ai.tool.name": "planner_day"})
        return AgentRunResult(
            run_id="run-1",
            response=(
                "Domani alle nove hai la riunione con Sean. [[SCREEN]]\n"
                "- 09:00 Sean\n- 14:00 Dentista [[END]]"
            ),
        )

    monkeypatch.setattr(api_server, "run_agent_turn", fake_turn)
    assert _post(cfg, "cosa ho domani?") == golden("turn.sse")


def test_reset_matches_golden(cfg: SimpleNamespace) -> None:
    assert _post(cfg, "/reset") == golden("reset.sse")


def test_drop_matches_golden(cfg: SimpleNamespace, monkeypatch: Any, tmp_path: Path) -> None:
    import sqlalchemy as sa

    from pawn_core.config import VaultConfig
    from pawn_core.database import Base
    from pawn_core.vault import VaultStore
    from pawn_agent.utils.config import CoworkerConfig
    from pawn_server.core.portal_models import PORTAL_TABLES
    from tests.test_vault_store import FakeS3Client

    engine = sa.create_engine(cfg.db_dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg.vault = VaultConfig(agent_root="Pawn")
    cfg.coworker = CoworkerConfig()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)

    async def no_turn(**_kwargs: Any) -> AgentRunResult:
        raise AssertionError("a drop must not start a model turn")

    monkeypatch.setattr(api_server, "run_agent_turn", no_turn)
    case = next(
        c for c in json.loads((CONTRACTS / "voice" / "cases.json").read_text())["cases"]
        if c["file"] == "drop.sse"
    )
    assert _post(cfg, case["message"]) == golden("drop.sse")
    (key,) = store.list("Pawn/Drops/")
    assert "chiama Anna per il preventivo" in store.read(key)


def test_remind_matches_golden(cfg: SimpleNamespace, monkeypatch: Any, tmp_path: Path) -> None:
    import sqlalchemy as sa

    from pawn_core.config import VaultConfig
    from pawn_core.database import Base, _get_session
    from pawn_core.vault import VaultStore
    from pawn_agent.utils.config import CoworkerConfig
    from pawn_server.core.portal_models import PORTAL_TABLES, PortalDrop
    from tests.test_vault_store import FakeS3Client

    engine = sa.create_engine(cfg.db_dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg.vault = VaultConfig(agent_root="Pawn")
    cfg.coworker = CoworkerConfig()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)

    async def no_turn(**_kwargs: Any) -> AgentRunResult:
        raise AssertionError("a reminder must not start a model turn")

    monkeypatch.setattr(api_server, "run_agent_turn", no_turn)
    case = next(
        c for c in json.loads((CONTRACTS / "voice" / "cases.json").read_text())["cases"]
        if c["file"] == "remind.sse"
    )
    assert _post(cfg, case["message"]) == golden("remind.sse")
    (key,) = store.list("Pawn/Drops/")
    assert "chiamare Anna" in store.read(key)
    with _get_session(cfg.db_dsn) as db:
        (row,) = db.query(PortalDrop).all()
        assert row.remind_state == "pending" and row.remind_at is not None


def test_error_matches_golden(cfg: SimpleNamespace, monkeypatch: Any) -> None:
    async def bad_turn(**_kwargs: Any) -> AgentRunResult:
        raise RuntimeError("model down")

    monkeypatch.setattr(api_server, "run_agent_turn", bad_turn)
    assert _post(cfg, "ciao") == golden("error.sse")


def test_cases_file_names_every_golden() -> None:
    cases = json.loads((CONTRACTS / "voice" / "cases.json").read_text(encoding="utf-8"))
    named = (
        {c["file"] for c in cases["cases"]}
        | {cases["device_stream"]["file"]}
        | {cases["media_stream"]["file"]}
    )
    on_disk = {p.name for p in (CONTRACTS / "voice").glob("*.sse")}
    assert named == on_disk


def test_media_stream_golden_validates() -> None:
    from pawn_server.core.device_commands import validate_args

    cases = json.loads((CONTRACTS / "voice" / "cases.json").read_text(encoding="utf-8"))
    events = golden(cases["media_stream"]["file"])
    assert events[0][0] == "ready"
    cmds = [c for ev, data in events if ev == "cmd" for c in data["commands"]]
    assert [{k: c[k] for k in ("id", "tool", "args")} for c in cmds] == cases["media_stream"]["commands"]
    for cmd in cmds:
        assert validate_args(cmd["tool"], cmd["args"]) == cmd["args"]


def test_media_resolve_golden_matches_resolver_shape(tmp_path: Path) -> None:
    from pawn_server.core import device_commands

    body = json.loads((CONTRACTS / "voice" / "media_resolve.json").read_text(encoding="utf-8"))
    assert {"say", "queue", "pending", "items", "what"} == set(body)
    device_commands.validate_args("media_play", {"queue": body["queue"]})
    for item in body["items"]:
        assert {"id", "title", "kind", "collection", "seconds", "audio"} == set(item)


def test_media_library_golden_matches_browse_shape() -> None:
    from pawn_server.core import device_commands, media

    body = json.loads((CONTRACTS / "voice" / "media_library.json").read_text(encoding="utf-8"))
    root, page = body["library"], body["items"]
    assert {"playlists", "collections", "shelves", "resume"} == set(root)
    for p in root["playlists"]:
        assert {"id", "name", "color", "count", "seconds"} == set(p) - {"cover_url"}
    assert set(root["shelves"]) == set(media.BROWSE_SHELVES)
    for c in root["collections"]:
        assert {"name", "color", "count", "seconds"} == set(c) - {"cover_url"}
    assert {"items", "total"} == set(page)
    for g in body["groups"]["groups"]:
        assert {"id", "name", "sub", "count", "seconds"} == set(g) - {"cover_url"}
    assert {"playlist_id", "item_ids"} == set(body["liked"])
    assert [e["item_id"] for e in body["playlist"]["entries"]] == body["playlist"]["item_ids"]
    entries = root["resume"] + page["items"] + body["episodes"]["items"]
    base = {"item_id", "title", "kind", "ready", "position_s", "played_at", "saved_at"}
    for e in entries:
        assert base <= set(e)
        assert ("url" in e) == e["ready"]
    ready = [e for e in entries if e["ready"]]
    device_commands.validate_args("media_play", {"queue": ready})


def test_player_state_golden_matches_the_payload(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from types import SimpleNamespace as NS

    from pawn_core.database import Base
    from pawn_server.core import device_player_api, library, player
    from pawn_agent.utils.db import LibraryItem, PlayerQueue

    import sqlalchemy as sa

    body = json.loads((CONTRACTS / "voice" / "player_state.json").read_text(encoding="utf-8"))
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'p.db'}")
    Base.metadata.create_all(engine, tables=[LibraryItem.__table__, PlayerQueue.__table__])
    engine.dispose()
    cfg = NS(db_dsn=f"sqlite:///{tmp_path / 'p.db'}", api_token="t", library=NS())
    with library._get_session(cfg.db_dsn) as db:
        db.add(LibraryItem(id="a1", url="x:1", title="t", note_path="n.md", kind="audio"))
    empty = player.state(cfg)
    full = player.edit(cfg, "replace", item_ids=["a1"], take=("device:d", "Phone"))
    for golden_state, made in ((body["empty"], empty), (body["playing"], full)):
        assert set(golden_state) == set(made)
    assert all(set(e) == set(full["entries"][0]) for e in body["playing"]["entries"])
    assert set(body["playing"]["holder"]) == set(full["holder"])
    device_player_api.DeviceQueueEdit.model_validate(body["edit"], strict=True)
    device_player_api.DeviceReport.model_validate(body["report"], strict=True)


def test_alerts_golden_briefs_are_valid_commands() -> None:
    from pawn_server.core import device_commands

    body = json.loads((CONTRACTS / "voice" / "alerts.json").read_text(encoding="utf-8"))
    assert {"now", "reminders", "calls", "errors"} == set(body)
    for r in body["reminders"]:
        assert {"id", "text", "at", "state", "guess"} == set(r)
    for c in body["calls"]:
        assert {"id", "start_key", "at", "brief"} == set(c)
        assert device_commands.validate_args("call_brief", c["brief"]) == c["brief"]


def test_device_stream_golden_uses_known_tools() -> None:
    from pawn_server.core.device_commands import TOOLS

    events = golden("device_stream.sse")
    assert events[0][0] == "ready"
    for cmd in events[1][1]["commands"]:
        assert cmd["tool"] in TOOLS


def test_fallback_matches_golden(cfg: SimpleNamespace, monkeypatch: Any) -> None:
    from pawn_agent.utils import model_catalog

    ids = {"fast@big", "fallback@small"}
    monkeypatch.setattr(
        model_catalog,
        "catalog_model_or_none",
        lambda _cfg, raw: (raw or "").strip() if (raw or "").strip() in ids else None,
    )
    cfg.devices.voice_model = "fast@big"
    cfg.devices.voice_fallback_models = ["fallback@small"]

    async def flaky(**kwargs: Any) -> AgentRunResult:
        if kwargs["model"] == "fast@big":
            raise RuntimeError("provider down")
        return AgentRunResult(run_id="run-2", response="Eccomi, ora ti sento.")

    monkeypatch.setattr(api_server, "run_agent_turn", flaky)
    assert _post(cfg, "mi senti?") == golden("fallback.sse")


def test_session_golden_matches_endpoint_shape(cfg: SimpleNamespace) -> None:
    import sqlalchemy as sa

    from pawn_agent.utils.db import Device, VoiceThread
    from pawn_core.database import Base

    engine = sa.create_engine(cfg.db_dsn)
    Base.metadata.create_all(engine, tables=[Device.__table__, VoiceThread.__table__])
    with engine.begin() as conn:
        conn.execute(sa.insert(Device.__table__).values(id="3f2a9c1e", name="pixel", token_hash="x"))
    engine.dispose()
    want = json.loads((CONTRACTS / "voice" / "session.json").read_text(encoding="utf-8"))
    with TestClient(api_server.create_app(cfg)) as client:
        res = client.post("/v1/pawn/voice/session", headers=AUTH, json={"device_id": "3f2a9c1e"})
    assert res.status_code == 200, res.text
    got = res.json()
    assert set(got) == set(want)
    assert got["conversation"].startswith("voice:3f2a9c1e:") and got["resumed"] is False
