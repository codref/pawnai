"""contracts/browse stays true to the server; my-browser routing; recipe endpoint."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import ApiSection, BrowseConfig, DevicesConfig
from pawn_agent.utils.db import Device, DeviceCommand, PhoneEvent, _get_session
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore
from pawn_server.core import api_server, devices
from pawn_server.core.browser import recipes
from pawn_server.core.browser.routing import resolve_browser
from pawn_server.core.device_commands import CommandError, validate_args
from tests.test_vault_store import FakeS3Client

CONTRACT = Path(__file__).resolve().parent.parent / "contracts" / "browse"


def test_contract_args_are_what_the_server_sends() -> None:
    cases = json.loads((CONTRACT / "cases.json").read_text())
    tools = {c["tool"] for c in cases["commands"]}
    assert tools == {"browse_read", "browse_act", "browse_run"}
    for case in cases["commands"]:
        assert validate_args(case["tool"], case["args"]) == case["args"], case


def test_contract_hash_vector() -> None:
    data = json.loads((CONTRACT / "hash.json").read_text())
    vec = data["vector"]
    recipe = recipes.Recipe(
        slug="x", name="x", start_url=vec["start_url"], script=vec["script"],
        origins=vec["origins"], read_only=vec["read_only"],
    )  # fmt: skip
    assert recipe.sha256 == vec["sha256"]
    assert data["forbidden_in_script"] == list(recipes.FORBIDDEN)


def test_contract_workflow_hash_vector() -> None:
    vec = json.loads((CONTRACT / "hash.json").read_text())["workflow_vector"]
    recipe = recipes.Recipe(
        slug="x", name="x", start_url=vec["start_url"], script=vec["script"],
        origins=vec["origins"], read_only=vec["read_only"], kind=vec["kind"],
        params=vec["params"], slots=vec["slots"], run=vec["run"],
    )  # fmt: skip
    assert recipe.is_workflow and recipe.sha256 == vec["sha256"]


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'r.db'}"
    engine = sa.create_engine(dsn)
    with engine.begin() as conn:
        conn.execute(
            sa.text("CREATE TABLE knowledge_chunks (id TEXT PRIMARY KEY, source_ref TEXT)")
        )
    Base.metadata.create_all(
        engine, tables=[Device.__table__, DeviceCommand.__table__, PhoneEvent.__table__]
    )
    engine.dispose()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    cfg = SimpleNamespace(
        api=ApiSection(token="tok"),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        browse=BrowseConfig(),
        devices=DevicesConfig(presence_fresh_s=600),
        coworker=SimpleNamespace(timezone="UTC"),
    )
    return SimpleNamespace(cfg=cfg, dsn=dsn, store=store)


def _desktop(
    dsn: str,
    name: str,
    *,
    platform: str = "linux",
    age_s: float = 10,
    state: str = "active",
    caps: tuple = ("browse_read", "browse_run"),
) -> str:
    reg = devices.register_device(dsn, name, kind="desktop", platform=platform)
    devices.update_device(dsn, reg["device_id"], capabilities=list(caps))
    with _get_session(dsn) as db:
        row = db.get(Device, reg["device_id"])
        row.presence = {"state": state}
        row.presence_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=age_s)
    return reg["device_id"]


def test_my_browser_and_any(env: SimpleNamespace) -> None:
    cfg = env.cfg
    with pytest.raises(CommandError, match="desktop browser is not connected"):
        resolve_browser(cfg, "my-browser", "browse_read")
    server = _desktop(env.dsn, "server", platform="pawn-server")
    with pytest.raises(CommandError, match="desktop browser is not connected"):
        resolve_browser(cfg, "my-browser", "browse_read")
    assert resolve_browser(cfg, "any", "browse_read") == server
    stale = _desktop(env.dsn, "old-laptop", age_s=4000)
    idle = _desktop(env.dsn, "laptop", state="idle")
    assert resolve_browser(cfg, "my-browser", "browse_read") == idle  # stale one skipped
    active = _desktop(env.dsn, "workstation")
    assert resolve_browser(cfg, "my-browser", "browse_read") == active  # active beats idle
    with pytest.raises(CommandError):  # nobody here offers browse_act
        resolve_browser(cfg, "my-browser", "browse_act")
    assert stale not in (idle, active)
    assert resolve_browser(cfg, "server", "browse_read") == "server"
    assert resolve_browser(cfg, "laptop", "browse_read") == "laptop"  # names pass through
    assert resolve_browser(cfg, "", "browse_read") == "server"  # browse.default_device


def test_any_falls_back_to_the_desktop(env: SimpleNamespace) -> None:
    _desktop(env.dsn, "server", platform="pawn-server", state="away")
    laptop = _desktop(env.dsn, "laptop")
    assert resolve_browser(env.cfg, "any", "browse_read") == laptop


def test_recipe_endpoint_needs_the_device_token(env: SimpleNamespace) -> None:
    recipe = recipes.Recipe(
        slug="tv", name="TV", start_url="https://shop.example/", origins=["shop.example"],
        script="return [{id: 1}];", steps="read TVs",
    )  # fmt: skip
    recipes.save_recipe(env.cfg, env.store, recipe)
    reg = devices.register_device(env.dsn, "laptop", kind="desktop")
    with TestClient(api_server.create_app(env.cfg)) as client:
        base = f"/v1/devices/{reg['device_id']}/recipes"
        assert client.get(f"{base}/tv").status_code == 401
        ok = client.get(f"{base}/tv", headers={"Authorization": f"Bearer {reg['device_token']}"})
        assert ok.status_code == 200
        body = ok.json()
        assert body["sha256"] == recipe.sha256 and body["script"] == "return [{id: 1}];"
        assert body["origins"] == ["shop.example"] and body["read_only"] is True
        missing = client.get(
            f"{base}/nope", headers={"Authorization": f"Bearer {reg['device_token']}"}
        )
        assert missing.status_code == 404


def test_tab_commands_follow_the_browser_that_opened_the_tab(env: SimpleNamespace) -> None:
    from pawn_server.core.browser.routing import browser_line, device_for_tab, pick_browser

    cfg = env.cfg
    server = _desktop(env.dsn, "server", platform="pawn-server", caps=("browse_read",))
    laptop = _desktop(env.dsn, "ada", caps=("browse_read", "browse_act"))
    with _get_session(env.dsn) as db:
        for dev, tab, status in ((laptop, "9001", "ok"), (server, "77", "ok"), (laptop, "5", "error")):
            db.add(
                DeviceCommand(
                    id=f"c{tab}", device_id=dev, tool="browse_read", status=status, args={},
                    result={"op": "open", "tab": tab},
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                )
            )  # fmt: skip
    assert device_for_tab(cfg, "9001") == laptop
    assert device_for_tab(cfg, "77") == server
    assert device_for_tab(cfg, "5") is None  # failed opens own nothing
    assert pick_browser(cfg, "", "browse_read", "9001") == laptop
    assert pick_browser(cfg, "server", "browse_read", "9001") == "server"  # explicit wins
    assert pick_browser(cfg, "", "browse_read", "unknown") == "server"
    on_server = browser_line(cfg, {"device": "server"}, "browse_read")
    assert "server browser" in on_server and "Also online: ada" in on_server
    assert "--device ada" in on_server
    assert browser_line(cfg, {"device": "ada"}, "browse_read").startswith("Browser: ada (the user's")


def test_tab_shorthand_means_the_tabs_this_turn_opened(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_server.core.browser.routing import remember_open, resolve_tab

    cfg = env.cfg
    server = _desktop(env.dsn, "server", platform="pawn-server", caps=("browse_read",))
    clock = [datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=5)]

    def command(op: str, tab: str, chat: str = "chat:a") -> None:
        clock[0] += timedelta(seconds=1)
        cid = f"{op}{tab}"
        with _get_session(env.dsn) as db:
            db.add(
                DeviceCommand(
                    id=cid, device_id=server, tool="browse_read", status="ok", args={},
                    result={"op": op, "tab": tab}, created_at=clock[0],
                )
            )  # fmt: skip
        if op == "open":
            remember_open(cfg, {"id": cid, "status": "ok"}, chat)

    monkeypatch.delenv("PAWN_PARENT_RUN_ID", raising=False)
    command("open", "700")  # outside a turn: belongs to nobody
    assert resolve_tab(cfg, "1", "chat:a") == "1"
    assert resolve_tab(cfg, None, "chat:a") == ""

    monkeypatch.setenv("PAWN_PARENT_RUN_ID", "run1")
    command("open", "900", "chat:b")  # another chat, same process-wide run id
    assert resolve_tab(cfg, "1", "chat:a") == "1"
    command("open", "901")
    assert resolve_tab(cfg, "1", "chat:a") == "901"
    assert resolve_tab(cfg, "0", "chat:a") == "901"
    assert resolve_tab(cfg, "", "chat:a") == resolve_tab(cfg, "last", "chat:a") == "901"
    assert resolve_tab(cfg, "474403431", "chat:a") == "474403431"  # real ids pass through
    command("close", "901")
    assert resolve_tab(cfg, "last", "chat:a") == ""  # nothing left open
    command("open", "902")
    assert resolve_tab(cfg, "2", "chat:a") == "902"
    assert resolve_tab(cfg, "1", "chat:a") == "902"  # tab 1 is closed; one tab is left
    command("open", "903")
    assert resolve_tab(cfg, "1", "chat:a") == "1"  # two are open: do not guess
    assert resolve_tab(cfg, None, "chat:a") == "903"
    monkeypatch.setenv("PAWN_PARENT_RUN_ID", "run2")
    assert resolve_tab(cfg, "1", "chat:a") == "1"  # a new turn starts over
