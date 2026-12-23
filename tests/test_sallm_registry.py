"""Tests for the sallm session registry façade."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

from pawn_agent.core.sallm_registry import SallmSessionRegistry
from pawn_agent.utils.config import AgentConfig, SallmSection


def _cfg(tmp_path) -> AgentConfig:
    return AgentConfig(
        agent={
            "openai": {"model": "gpt-4o", "api_key": "test", "base_url": "http://x"},
            "sallm": {"state_dir": str(tmp_path / ".sallm"), "max_steps": 4},
        }
    )


def test_litellm_model_mapping(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.litellm_model == "openai/gpt-4o"
    assert isinstance(cfg.sallm, SallmSection)
    assert cfg.sallm.max_steps == 4


def test_registry_handle_turn_offloads_ask(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    registry = SallmSessionRegistry()
    fake_session = MagicMock()

    async def fake_handle(text: str, *, on_progress=None, images=None, force_caption=False) -> str:
        del on_progress, images, force_caption
        return f"echo:{text}"

    fake_session.handle_user_input = fake_handle
    fake_session.apply_config = MagicMock()

    async def fake_build(session_id, cfg_arg):
        return fake_session

    with patch.object(registry, "_build_session", side_effect=fake_build):
        reply = asyncio.run(registry.handle_turn("conv-1", "hello", cfg))

    assert reply == "echo:hello"


def test_registry_reset_clears_session(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    registry = SallmSessionRegistry()
    fake_session = MagicMock()
    fake_session.cleared = False

    async def fake_reset() -> None:
        fake_session.cleared = True

    fake_session.reset = fake_reset
    fake_session.apply_config = MagicMock()

    async def fake_build(session_id, cfg_arg):
        return fake_session

    with patch.object(registry, "_build_session", side_effect=fake_build):
        asyncio.run(registry.get_or_create("conv-1", cfg))
        assert "conv-1" in registry._sessions
        asyncio.run(registry.reset("conv-1"))
        assert "conv-1" not in registry._sessions
        assert fake_session.cleared is True


def test_registry_evict_all() -> None:
    registry = SallmSessionRegistry()
    registry._sessions["a"] = MagicMock()
    registry._locks["a"] = asyncio.Lock()
    assert registry.evict_all() == 1
    assert registry._sessions == {}


def _messages(cfg, session_id: str) -> list[tuple[str, str]]:
    from sallm.state.repository import SessionRepository

    from pawn_agent.core.sallm_factory import resolve_state_dir

    repo = SessionRepository(resolve_state_dir(cfg) / "state.db")
    try:
        return [(m.role, m.content) for m in repo.list_messages(session_id)]
    finally:
        repo.close()


def test_note_exchange_is_stored_without_a_live_session(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    registry = SallmSessionRegistry()

    async def _go() -> None:
        registry.note_exchange("chat:1", "check abcd1234", "No item abcd1234.", cfg)
        await asyncio.gather(*registry._notes)

    asyncio.run(_go())
    assert registry._sessions == {}
    assert _messages(cfg, "chat:1") == [
        ("user", "check abcd1234"),
        ("assistant", "No item abcd1234."),
    ]


def test_note_exchange_reaches_a_live_agent_after_its_turn(tmp_path) -> None:
    from sallm.state.repository import SessionRepository

    from pawn_agent.core.sallm_session import SallmChatSession

    cfg = _cfg(tmp_path)
    registry = SallmSessionRegistry()
    repo = SessionRepository(tmp_path / ".sallm" / "state.db")
    agent = MagicMock(session_id="chat:1", repo=repo, messages=[])
    registry._sessions["chat:1"] = SallmChatSession(agent, cfg)

    async def _go() -> None:
        async with registry._session_lock("chat:1"):  # a turn is running
            registry.note_exchange("chat:1", "/inbox", "x" * 9000, cfg)
            await asyncio.sleep(0.05)
            assert agent.messages == []
        await asyncio.gather(*registry._notes)

    asyncio.run(_go())
    assert [m["role"] for m in agent.messages] == ["user", "assistant"]
    reply = agent.messages[1]["content"]
    assert len(reply) < 4100 and reply.endswith("(shortened)")
    assert _messages(cfg, "chat:1") == [("user", "/inbox"), ("assistant", reply)]
