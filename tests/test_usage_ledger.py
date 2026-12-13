"""Usage ledger (pawn_agent/core/usage.py): hook, scopes, buffer, flush, prune."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core import usage
from pawn_agent.utils.config import AgentConfig
from pawn_agent.utils.db import UsageLlmCall, UsageToolCall
from pawn_core.database import Base, get_engine


def _cfg(tmp_path: Path, **extra: Any) -> AgentConfig:
    return AgentConfig(
        db_dsn=f"sqlite:///{tmp_path / 'db.sqlite'}",
        agent={
            "sallm": {"state_dir": str(tmp_path / "state")},
        },
        **extra,
    )


def _create(cfg: AgentConfig) -> None:
    tables = [UsageLlmCall.__table__, UsageToolCall.__table__]
    Base.metadata.create_all(get_engine(cfg.db_dsn), tables=tables)


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("PAWN_USAGE_DISABLED", raising=False)
    monkeypatch.delenv("PAWN_PARENT_RUN_ID", raising=False)
    monkeypatch.setattr(usage, "_flusher", lambda: None)  # flush by hand
    cfg = _cfg(tmp_path)
    _create(cfg)
    assert usage.install(cfg)
    yield cfg
    usage.uninstall()
    usage._state.env_fallback = False
    usage._state.default_source = "other"
    usage._state.default_purpose = None


def _rows(cfg: AgentConfig, table: Any) -> list[Any]:
    with get_engine(cfg.db_dsn).connect() as conn:
        return list(conn.execute(sa.select(table)).mappings())


def _event(**kw: Any) -> dict[str, Any]:
    base = {
        "model": "openai/m1",
        "api_base": "http://h/v1",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5},
        "elapsed_ms": 42.0,
        "finish_reason": "stop",
        "ok": True,
        "error": None,
    }
    base.update(kw)
    return base


def test_disabled_by_env_or_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert usage.install(_cfg(tmp_path)) is False  # conftest sets PAWN_USAGE_DISABLED
    monkeypatch.delenv("PAWN_USAGE_DISABLED")
    assert usage.install(_cfg(tmp_path, analytics={"enabled": False})) is False
    usage.record_llm(model="x")
    assert list(usage.iter_buffer()) == []
    usage.uninstall()


def test_scope_tags_calls_and_flushes(ledger: AgentConfig) -> None:
    with usage.usage_scope(source="chat", purpose="agent_turn", run_id="r1", conversation="chat:1"):
        usage._on_llm(_event())
        with usage.usage_scope(purpose="caption"):
            usage._on_llm(_event(ok=False, error="Timeout", usage={}))
    assert usage.flush() == 2
    rows = sorted(_rows(ledger, UsageLlmCall), key=lambda r: r["purpose"])
    assert [r["purpose"] for r in rows] == ["agent_turn", "caption"]
    assert all(r["source"] == "chat" and r["run_id"] == "r1" for r in rows)
    first = rows[0]
    assert first["prompt_tokens"] == 100 and first["completion_tokens"] == 20
    assert first["reasoning_tokens"] == 5 and first["model"] == "m1"
    assert rows[1]["ok"] is False and rows[1]["error_kind"] == "Timeout"


def test_scope_crosses_to_thread(ledger: AgentConfig) -> None:
    async def turn() -> None:
        with usage.usage_scope(source="api", run_id="r2"):
            await asyncio.to_thread(usage._on_llm, _event())

    asyncio.run(turn())
    usage.flush()
    (row,) = _rows(ledger, UsageLlmCall)
    assert row["source"] == "api" and row["run_id"] == "r2"


def test_scope_model_names_uncatalogued_calls(ledger: AgentConfig) -> None:
    with usage.usage_scope(model="local@m1"):
        usage._on_llm(_event())
    usage.flush()
    (row,) = _rows(ledger, UsageLlmCall)
    assert row["model"] == "local@m1" and row["provider"] == "local"


def test_env_fallback_for_cli_tools(ledger: AgentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    usage.install(ledger, source="tool", purpose="session_analyze", env_fallback=True)
    monkeypatch.setenv("PAWN_PARENT_RUN_ID", "parent-1")
    usage._on_llm(_event())
    usage.flush()
    (row,) = _rows(ledger, UsageLlmCall)
    assert row["run_id"] == "parent-1" and row["source"] == "tool"
    assert row["purpose"] == "session_analyze"


def test_caller_purpose_names_the_module(ledger: AgentConfig) -> None:
    usage._on_llm(_event())
    usage.flush()
    (row,) = _rows(ledger, UsageLlmCall)
    # Called from this test module: not a pawn module, so no purpose.
    assert row["purpose"] is None
    assert usage.module_purpose("pawn_agent.core.coworker.extract") == "coworker.extract"
    assert usage.module_purpose("pawn_server.core.library") == "library"


def test_record_tool_calls(ledger: AgentConfig) -> None:
    result = {
        "steps": [
            {"kind": "thought"},
            {
                "kind": "action",
                "tool_calls": [
                    {
                        "action": "sessions_list",
                        "returncode": 0,
                        "observation": "abc",
                        "elapsed_ms": 12.5,
                    },
                    {"action": "note_read", "returncode": 2, "observation": "Error: nope"},
                ],
            },
        ],
        "stack": [{"skill": "notes"}],
    }
    with usage.usage_scope(source="chat", run_id="r3", conversation="chat:9"):
        assert usage.record_tool_calls(result) == 2
    usage.flush()
    rows = {r["tool"]: r for r in _rows(ledger, UsageToolCall)}
    assert rows["sessions_list"]["ok"] is True and rows["sessions_list"]["elapsed_ms"] == 12.5
    assert rows["sessions_list"]["output_chars"] == 3 and rows["sessions_list"]["skill"] == "notes"
    assert rows["note_read"]["ok"] is False and rows["note_read"]["returncode"] == 2
    assert rows["note_read"]["elapsed_ms"] is None
    assert all(r["run_id"] == "r3" and r["conversation"] == "chat:9" for r in rows.values())


def test_store_conversation_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAWN_USAGE_DISABLED", raising=False)
    monkeypatch.setattr(usage, "_flusher", lambda: None)
    cfg = _cfg(tmp_path, analytics={"store_conversation": False})
    _create(cfg)
    usage.install(cfg)
    try:
        with usage.usage_scope(conversation="chat:secret", run_id="r"):
            usage._on_llm(_event())
        usage.flush()
        (row,) = _rows(cfg, UsageLlmCall)
        assert row["conversation"] is None and row["run_id"] == "r"
    finally:
        usage.uninstall()


def test_flush_failure_never_raises(ledger: AgentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    usage._on_llm(_event())
    monkeypatch.setattr(usage._state, "dsn", "postgresql://nobody@127.0.0.1:1/none")
    assert usage.flush() == 0  # logged and dropped
    assert list(usage.iter_buffer()) == []


def test_buffer_is_capped(ledger: AgentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(usage, "MAX_BUFFER", 3)
    for _ in range(5):
        usage._on_llm(_event())
    assert len(list(usage.iter_buffer())) == 3


def test_prune(ledger: AgentConfig) -> None:
    old = usage._now() - timedelta(days=400)
    with get_engine(ledger.db_dsn).begin() as conn:
        conn.execute(
            sa.insert(UsageLlmCall),
            [
                {"id": "old", "ts": old, "model": "m", "source": "x"},
                {"id": "new", "ts": usage._now(), "model": "m", "source": "x"},
            ],
        )
        conn.execute(
            sa.insert(UsageToolCall), [{"id": "t-old", "ts": old, "tool": "t", "source": "x"}]
        )
    assert usage.prune(ledger.db_dsn, 365) == 2
    assert [r["id"] for r in _rows(ledger, UsageLlmCall)] == ["new"]
    assert usage.prune(ledger.db_dsn, 0) == 0


def test_sallm_hook_end_to_end(ledger: AgentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from sallm import llm

    usage_obj = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
    msg = SimpleNamespace(content="ok", tool_calls=None)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage_obj
    )
    monkeypatch.setattr(llm, "completion", lambda **_kw: response)
    with usage.usage_scope(source="chat", run_id="r9"):
        llm.complete(model="openai/m1", messages=[], api_base="http://h/v1")
    usage.flush()
    (row,) = _rows(ledger, UsageLlmCall)
    assert row["prompt_tokens"] == 7 and row["completion_tokens"] == 3 and row["run_id"] == "r9"
