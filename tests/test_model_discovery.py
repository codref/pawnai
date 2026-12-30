"""``fetch_models``: the catalog follows what the local model server has installed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from pawn_agent.core import usage
from pawn_agent.utils import model_discovery
from pawn_agent.utils.config import AgentConfig
from pawn_agent.utils.model_catalog import (
    apply_model_selection,
    catalog_entries,
    default_selection,
    public_catalog,
    set_background_model,
    turn_model,
)
from pawn_server.core import background_llm, settings_api

ROOT = "http://localhost:11434"

CHAT = ["completion", "tools", "thinking", "vision"]


class FakeServer:
    """Sallama's ``/``, ``/api/tags`` and ``/api/show`` behind a mock transport."""

    def __init__(self) -> None:
        self.banner = "sallama is running"
        self.up = True
        self.tags = True
        self.shows = 0
        self.models: dict[str, tuple[str, list[str]]] = {
            "gemma4:26b": ("gemma4", CHAT),
            "bonsai-2:9b": ("qwen35", CHAT),
            "neutrino-2:latest": ("neutrino", ["completion", "tools"]),
            "qwen3-embedding:0.6b": ("qwen3", ["embedding"]),
            "stt/whisper:latest": ("stt", ["stt"]),
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.up:
            raise httpx.ConnectError("refused", request=request)
        path = request.url.path
        if path == "/":
            return httpx.Response(200, text=self.banner)
        if path == "/api/tags" and self.tags:
            rows = [{"name": n, "digest": f"d-{n}", "size": 10} for n in self.models]
            return httpx.Response(200, json={"models": rows})
        if path == "/api/show":
            self.shows += 1
            family, caps = self.models[json.loads(request.content)["model"]]
            return httpx.Response(
                200,
                json={
                    "details": {"family": family, "parameter_size": "9.0B"},
                    "capabilities": caps,
                    "context_window": 32768,
                },
            )
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": n} for n in self.models]})
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def _no_local_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's pawnai.yaml in the checkout must not merge into these configs."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer()
    real = httpx.Client
    monkeypatch.delenv("PAWN_MODEL_DISCOVERY_DISABLED", raising=False)
    monkeypatch.setattr(model_discovery, "_memory", {})
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(fake), **kw)
    )
    return fake


def _cfg(tmp_path: Path, provider: dict[str, Any] | None = None, **agent: Any) -> AgentConfig:
    local = {"base_url": f"{ROOT}/v1", "fetch_models": True, **(provider or {})}
    return AgentConfig(
        agent={
            "default": "ollama@gemma4:26b",
            "sallm": {"state_dir": str(tmp_path / "state")},
            "providers": {"ollama": local},
            **agent,
        }
    )


def _ids(cfg: AgentConfig) -> set[str]:
    return {e.id for e in catalog_entries(cfg)}


def test_fetches_chat_models_with_their_capabilities(tmp_path: Path, server: FakeServer) -> None:
    cfg = _cfg(tmp_path)
    model_discovery.refresh(cfg)
    entries = {e.model: e for e in catalog_entries(cfg)}
    assert set(entries) == {"gemma4:26b", "bonsai-2:9b", "neutrino-2:latest"}
    assert entries["gemma4:26b"].vision and not entries["neutrino-2:latest"].vision
    assert entries["bonsai-2:9b"].native_tools is True
    assert entries["gemma4:26b"].native_tools is None
    assert entries["gemma4:26b"].profile.endswith("large.yaml")
    assert apply_model_selection(cfg, "ollama@bonsai-2:9b").api_base == f"{ROOT}/v1"


def test_config_entries_override_and_missing_is_flagged(tmp_path: Path, server: FakeServer) -> None:
    models = [
        {"model": "gemma4:26b", "vision": False},
        {"model": "neutrino-2", "price_input": 1.0},
        {"model": "gone:1b"},
    ]
    cfg = _cfg(tmp_path, {"models": models})
    model_discovery.refresh(cfg)
    entries = {e.model: e for e in catalog_entries(cfg)}
    assert set(entries) == {"gemma4:26b", "neutrino-2", "gone:1b", "bonsai-2:9b"}
    assert entries["gemma4:26b"].vision is False
    assert entries["neutrino-2"].price_input == 1.0 and not entries["neutrino-2"].missing
    assert entries["gone:1b"].missing
    assert "ollama@gone:1b" not in {m["id"] for m in public_catalog(cfg)["models"]}


def test_new_model_appears_and_only_it_is_described(tmp_path: Path, server: FakeServer) -> None:
    cfg = _cfg(tmp_path)
    model_discovery.refresh(cfg)
    assert "ollama@new:1b" not in _ids(cfg)
    described = server.shows
    server.models["new:1b"] = ("llama", ["completion"])
    model_discovery.refresh(cfg)
    assert "ollama@new:1b" not in _ids(cfg)  # the answer is still fresh
    model_discovery.refresh(cfg, max_age=0)
    assert "ollama@new:1b" in _ids(cfg)
    assert server.shows == described + 1


def test_server_down_keeps_the_last_list_across_restarts(
    tmp_path: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_discovery.refresh(_cfg(tmp_path))
    server.up = False
    monkeypatch.setattr(model_discovery, "_memory", {})
    cfg = _cfg(tmp_path)
    model_discovery.refresh(cfg, max_age=0)
    assert "ollama@bonsai-2:9b" in _ids(cfg)
    provider = public_catalog(cfg)["providers"][0]
    assert provider["online"] is False and provider["backend"] == "sallama"


def test_default_works_before_the_server_ever_answered(tmp_path: Path, server: FakeServer) -> None:
    server.up = False
    cfg = _cfg(tmp_path)
    model_discovery.refresh(cfg)
    assert default_selection(cfg).litellm_model == "openai/gemma4:26b"
    assert _ids(cfg) == {"ollama@gemma4:26b"}


def test_untagged_default_matches_latest(tmp_path: Path, server: FakeServer) -> None:
    cfg = _cfg(tmp_path, default="ollama@neutrino-2")
    model_discovery.refresh(cfg)
    assert "ollama@neutrino-2" in _ids(cfg) and "ollama@neutrino-2:latest" not in _ids(cfg)
    assert not next(e for e in catalog_entries(cfg) if e.model == "neutrino-2").missing


def test_plain_openai_server_lists_ids(tmp_path: Path, server: FakeServer) -> None:
    server.tags, server.banner = False, "hello"
    cfg = _cfg(tmp_path)
    model_discovery.refresh(cfg)
    assert "ollama@neutrino-2:latest" in _ids(cfg)
    assert public_catalog(cfg)["providers"][0]["backend"] is None


def test_remote_providers_are_never_asked(tmp_path: Path, server: FakeServer) -> None:
    remote = {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [{"profile": "large.yaml", "model": "x/y"}],
    }
    cfg = _cfg(tmp_path)
    cfg.agent.providers = AgentConfig(agent={"providers": {"openrouter": remote}}).agent.providers
    cfg.agent.default = "openrouter@x/y"
    model_discovery.refresh(cfg, max_age=0)
    assert model_discovery.record(cfg, remote["base_url"]) == {}
    assert _ids(cfg) == {"openrouter@x/y"}


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:11434/v1", True),
        ("http://192.168.1.9:11434/v1", True),
        ("http://[::1]:11434/v1", True),
        ("http://sallama:11434/v1", True),
        ("https://openrouter.ai/api/v1", False),
        ("", False),
        (None, False),
    ],
)
def test_is_local(url: str | None, local: bool) -> None:
    assert model_discovery.is_local(url) is local


def test_usage_knows_a_model_fetched_later(
    tmp_path: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(usage, "_state", usage._State())
    cfg = _cfg(tmp_path)
    usage._load_catalog(cfg)
    assert usage.resolve_model("openai/bonsai-2:9b", f"{ROOT}/v1")[1] is None
    model_discovery.refresh(cfg)
    assert usage.resolve_model("openai/bonsai-2:9b", f"{ROOT}/v1") == (
        "ollama@bonsai-2:9b",
        "ollama",
    )


# ── settings ─────────────────────────────────────────────────────────────────


@pytest.fixture
def live(tmp_path: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> AgentConfig:
    """A running config backed by a yaml file, as in ``pawn-server serve``."""
    from pawn_agent.utils import config

    path = tmp_path / "pawnai.yaml"
    path.write_text(
        f"""
agent:
  default: ollama@gemma4:26b
  sallm: {{state_dir: {tmp_path / 'state'}}}
  providers:
    ollama:
      base_url: {ROOT}/v1
      models: [{{model: "gemma4:26b", profile: large.yaml}}]
    later:
      base_url: http://localhost:9999/v1
      models: [{{model: a, profile: large.yaml}}]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_loaded_config_file", None)
    monkeypatch.setattr(config, "_loaded_explicit", False)
    return config.load_config(str(path))


def test_portal_turns_fetching_on_and_hides(live: AgentConfig, tmp_path: Path) -> None:
    from pawn_agent.utils.config import load_config

    assert _ids(live) == {"ollama@gemma4:26b", "later@a"}
    settings_api.patch_catalog(live, fetch={"ollama": True})
    assert "ollama@bonsai-2:9b" in _ids(live)

    payload = settings_api.patch_catalog(live, hidden={"ollama@bonsai-2:9b": True})
    row = next(m for m in payload["catalog"]["models"] if m["id"] == "ollama@bonsai-2:9b")
    assert row["hidden"] is True
    assert "ollama@bonsai-2:9b" not in {m["id"] for m in public_catalog(live)["models"]}
    assert apply_model_selection(live, "ollama@bonsai-2:9b").provider == "ollama"

    again = load_config(str(tmp_path / "pawnai.yaml"))  # both survive a restart
    assert again.agent.providers["ollama"].fetch_models is True
    assert again.agent.providers["ollama"].base_url == f"{ROOT}/v1"
    assert again.agent.hidden_models == ["ollama@bonsai-2:9b"]

    settings_api.patch_catalog(live, hidden={"ollama@bonsai-2:9b": False})
    assert live.agent.hidden_models == []


def test_portal_refuses_a_broken_catalog(live: AgentConfig) -> None:
    with pytest.raises(settings_api.SettingsError):
        settings_api.patch_catalog(live, fetch={"nope": True})
    with pytest.raises(settings_api.SettingsError):
        settings_api.patch_catalog(live, hidden={"ollama@gemma4:26b": True})
    assert live.agent.hidden_models == []


def test_hidden_default_stays_in_the_picker(live: AgentConfig) -> None:
    settings_api.patch_catalog(live, hidden={"later@a": True})
    set_background_model(live, "later@a")
    assert "later@a" in {m["id"] for m in public_catalog(live)["models"]}


def test_override_of_a_removed_provider_is_ignored(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    leftover = AgentConfig(agent={"providers": {"old": {"fetch_models": False}}}).agent.providers
    cfg.agent.providers = {**cfg.agent.providers, **leftover}
    assert _ids(cfg) == {"ollama@gemma4:26b"}


@pytest.mark.parametrize(
    ("family", "capabilities", "expected"),
    [
        ("qwen35", ["completion", "tools"], True),
        ("neutrino", ["completion", "tools", "thinking"], True),
        ("neutrino", ["completion"], None),
        ("gemma4", ["completion", "tools"], None),
        ("", ["completion", "tools"], None),
    ],
)
def test_native_tools_by_family(family, capabilities, expected):
    model = {"family": family, "capabilities": capabilities}
    assert model_discovery.native_tools(model) is expected


def test_side_tasks_follow_the_chat_model_when_asked(tmp_path: Path, server: FakeServer) -> None:
    chat, background = "ollama@neutrino-2:latest", "ollama@gemma4:26b"

    def picked(cfg: AgentConfig, **kw: Any) -> str:
        return background_llm.background_selection(cfg, **kw).catalog_id

    off = _cfg(tmp_path)
    model_discovery.refresh(off)
    with turn_model(chat):
        assert picked(off) == background

    on = _cfg(tmp_path, side_tasks_use_chat_model=True)
    assert picked(on) == background  # no turn started it
    with turn_model(chat):
        assert picked(on) == chat
        assert picked(on, vision=True) == background  # the chat's model cannot see images
    with turn_model("ollama@gone"):
        assert picked(on) == background
    assert picked(on) == background


def test_tools_inherit_the_turn_model(
    tmp_path: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_agent.tools.cli import _boot

    cfg = _cfg(tmp_path, side_tasks_use_chat_model=True)
    model_discovery.refresh(cfg)
    monkeypatch.setenv("PAWN_PARENT_MODEL", "ollama@neutrino-2:latest")
    with turn_model(None):
        _boot._apply_parent_model(cfg)
        assert background_llm.background_selection(cfg).catalog_id == "ollama@neutrino-2:latest"
