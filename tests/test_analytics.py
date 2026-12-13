"""Settings → Usage & analytics (pawn_server/core/analytics.py + routes)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
import yaml
from fastapi.testclient import TestClient

from pawn_agent.utils.config import load_config
from pawn_agent.utils.db import (
    AgentRun,
    BrowsePulse,
    BrowsePulseRun,
    BrowseWorkflowRun,
    Device,
    DeviceCommand,
    UsageLlmCall,
    UsageToolCall,
    VaultTask,
)
from pawn_core.database import Base, get_engine
from pawn_server.core import analytics, api_server
from pawn_server.core.portal_models import PortalChat, PortalMessage, WebPage, WebVisit

AUTH = {"Authorization": "Bearer tok"}
NOW = datetime(2026, 12, 13, 12, 0, 0)


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    for key in list(os.environ):
        if key.startswith("PAWN_") and key != "PAWN_USAGE_DISABLED":
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    data = {
        "db_dsn": f"sqlite:///{tmp_path / 'db.sqlite'}",
        "api": {"token": "tok", "portal_dir": ""},
        "agent": {"sallm": {"state_dir": str(tmp_path / "state")}},
    }
    (tmp_path / "pawnai.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    conf = load_config()
    tables = [
        t.__table__
        for t in (
            UsageLlmCall,
            UsageToolCall,
            AgentRun,
            VaultTask,
            Device,
            DeviceCommand,
            BrowsePulse,
            BrowsePulseRun,
            BrowseWorkflowRun,
            PortalChat,
            PortalMessage,
            WebPage,
            WebVisit,
        )
    ]
    Base.metadata.create_all(get_engine(conf.db_dsn), tables=tables)
    analytics.clear_cache()
    return conf


def _llm(i: int, ts: datetime, model: str, tin: int, tout: int, **kw: Any) -> dict[str, Any]:
    row = {
        "id": f"l{i}",
        "ts": ts,
        "model": model,
        "source": "chat",
        "purpose": "agent_turn",
        "conversation": "chat:a",
        "run_id": "run-1",
        "prompt_tokens": tin,
        "completion_tokens": tout,
        "reasoning_tokens": 0,
        "elapsed_ms": 100.0,
        "ok": True,
    }
    row.update(kw)
    return row


def _seed(cfg: Any) -> None:
    h = timedelta(hours=1)
    with get_engine(cfg.db_dsn).begin() as conn:

        def ins(table: Any, rows: list[dict[str, Any]]) -> None:
            for row in rows:
                conn.execute(sa.insert(table), [row])

        ins(
            UsageLlmCall,
            [
                _llm(1, NOW - 2 * h, "p@big", 1000, 200, elapsed_ms=300.0),
                _llm(2, NOW - 2 * h, "p@big", 500, 100, elapsed_ms=100.0),
                _llm(
                    3,
                    NOW - 30 * h,
                    "p@small",
                    50,
                    10,
                    source="coworker",
                    purpose="coworker.extract",
                    conversation=None,
                    run_id=None,
                ),
                _llm(4, NOW - 3 * h, "p@small", 0, 0, ok=False, error_kind="Timeout"),
                # previous 7d window
                _llm(5, NOW - timedelta(days=8), "p@big", 10, 10),
                # outside both windows
                _llm(6, NOW - timedelta(days=30), "p@big", 99999, 99999),
            ],
        )
        ins(
            UsageToolCall,
            [
                {
                    "id": "t1",
                    "ts": NOW - h,
                    "tool": "sessions_list",
                    "source": "chat",
                    "ok": True,
                    "elapsed_ms": 50.0,
                    "output_chars": 100,
                    "run_id": "run-1",
                    "skill": "sessions",
                },
                {
                    "id": "t2",
                    "ts": NOW - h,
                    "tool": "sessions_list",
                    "source": "chat",
                    "ok": False,
                    "returncode": 1,
                    "elapsed_ms": 150.0,
                    "output_chars": 10,
                    "run_id": "run-1",
                },
                {
                    "id": "t3",
                    "ts": NOW - h,
                    "tool": "note_read",
                    "source": "chat",
                    "ok": True,
                    "elapsed_ms": None,
                    "output_chars": 0,
                },
            ],
        )
        ins(
            AgentRun,
            [
                {
                    "id": "run-1",
                    "source": "api",
                    "command": "run",
                    "model": "p@big",
                    "status": "completed",
                    "created_at": NOW - 2 * h,
                    "started_at": NOW - 2 * h,
                    "completed_at": NOW - 2 * h + timedelta(seconds=10),
                    "depth": 0,
                },
                {
                    "id": "run-2",
                    "source": "scheduler",
                    "command": "run",
                    "model": "p@big",
                    "status": "failed",
                    "error": "boom",
                    "created_at": NOW - 5 * h,
                    "depth": 0,
                },
                {
                    "id": "run-3",
                    "source": "api",
                    "command": "run",
                    "model": "p@big",
                    "status": "completed",
                    "response": "x\n\nStopped at the step limit (60).",
                    "created_at": NOW - 4 * h,
                    "depth": 0,
                },
            ],
        )
        ins(
            VaultTask,
            [
                {
                    "id": "j1",
                    "key": "k1",
                    "status": "done",
                    "conversation_id": "c",
                    "instruction_hash": "h",
                    "via": "api",
                    "kind": "research",
                    "created_at": NOW - h,
                },
                {
                    "id": "j2",
                    "key": "k2",
                    "status": "failed",
                    "conversation_id": "c",
                    "instruction_hash": "h",
                    "via": "api",
                    "kind": "research",
                    "created_at": NOW - h,
                },
            ],
        )
        ins(Device, [{"id": "d1", "name": "server", "token_hash": "x"}])
        ins(
            DeviceCommand,
            [
                {
                    "id": "c1",
                    "device_id": "d1",
                    "tool": "browse_read",
                    "status": "ok",
                    "created_at": NOW - h,
                    "completed_at": NOW - h + timedelta(seconds=2),
                },
                {
                    "id": "c2",
                    "device_id": "d1",
                    "tool": "browse_read",
                    "status": "error",
                    "created_at": NOW - h,
                    "completed_at": NOW - h + timedelta(seconds=4),
                },
                {
                    "id": "c3",
                    "device_id": "d1",
                    "tool": "browse_act",
                    "status": "expired",
                    "created_at": NOW - h,
                },
                {
                    "id": "c4",
                    "device_id": "d1",
                    "tool": "assistant_speak",
                    "status": "pending",
                    "created_at": NOW - h,
                },
            ],
        )
        ins(
            BrowsePulse,
            [{"id": "p1", "name": "Prices", "recipe": "prices", "sha256": "s", "device": "server"}],
        )
        ins(
            BrowsePulseRun,
            [
                {
                    "id": "pr1",
                    "pulse_id": "p1",
                    "run_at": NOW - h,
                    "new": 2,
                    "changed": 1,
                    "alerted": 1,
                },
                {
                    "id": "pr2",
                    "pulse_id": "p1",
                    "run_at": NOW - 2 * h,
                    "new": 0,
                    "changed": 0,
                    "alerted": 0,
                },
            ],
        )
        ins(
            BrowseWorkflowRun,
            [
                {
                    "id": "w1",
                    "slug": "send",
                    "sha256": "s",
                    "op": "write",
                    "status": "ok",
                    "created_at": (NOW - h).replace(tzinfo=timezone.utc),
                }
            ],
        )
        ins(
            WebPage,
            [
                {
                    "id": "wp1",
                    "url_canonical": "https://a.com/",
                    "url": "https://a.com/",
                    "domain": "a.com",
                }
            ],
        )
        ins(
            WebVisit,
            [
                {"id": "v1", "page_id": "wp1", "visited_at": NOW - h, "dwell_s": 30},
                {"id": "v2", "page_id": "wp1", "visited_at": NOW - h, "dwell_s": 15},
            ],
        )
        ins(PortalChat, [{"id": "chat-uuid", "conversation_key": "chat:a", "title": "Hello"}])
        ins(
            PortalMessage,
            [
                {
                    "id": "m1",
                    "chat_id": "chat-uuid",
                    "seq": 1,
                    "role": "assistant",
                    "content": "",
                    "run_id": "run-1",
                }
            ],
        )


def test_percentile_and_buckets() -> None:
    assert analytics.percentile([], 0.95) is None
    assert analytics.percentile([1, 2, 3, 4, 100], 0.95) == 100.0
    assert analytics.percentile([5], 0.5) == 5.0
    starts = analytics.bucket_starts(NOW - timedelta(hours=24), NOW, "hour", timezone.utc)
    assert len(starts) == 24
    days = analytics.bucket_starts(NOW - timedelta(days=7), NOW, "day", timezone.utc)
    assert len(days) == 8 and days[0].hour == 0  # partial first day included


def test_payload(cfg: Any) -> None:
    _seed(cfg)
    out = analytics.analytics_payload(cfg, "7d", now=NOW)
    t = out["totals"]
    assert t["llm_calls"] == 4 and t["prompt_tokens"] == 1550 and t["completion_tokens"] == 310
    assert t["tokens"] == 1860 and t["llm_errors"] == 1
    assert t["tool_calls"] == 3 and t["tool_failures"] == 1
    assert t["turns"] == 3 and t["turn_failures"] == 1 and t["step_limit_stops"] == 1
    assert t["jobs"] == 2
    assert t["browser_commands"] == 3 and t["browser_failures"] == 2 and t["device_commands"] == 4
    assert t["pulse_runs"] == 2 and t["pulse_alerts"] == 1 and t["workflow_actions"] == 1
    assert t["cost"] == 0 and out["priced"] is False
    assert out["previous"]["llm_calls"] == 1 and out["previous"]["tokens"] == 20

    models = {m["model"]: m for m in out["models"]}
    assert models["p@big"]["calls"] == 2 and models["p@big"]["tokens"] == 1800
    assert models["p@big"]["avg_ms"] == 200.0 and models["p@big"]["p95_ms"] == 300.0
    assert models["p@small"]["errors"] == 1
    assert out["models"][0]["model"] == "p@big"

    sources = {(s["source"], s["purpose"]): s for s in out["sources"]}
    assert sources[("chat", "agent_turn")]["runs"] == 1
    assert sources[("coworker", "coworker.extract")]["tokens"] == 60

    tools = {x["tool"]: x for x in out["tools"]}
    assert tools["sessions_list"]["calls"] == 2 and tools["sessions_list"]["fail_rate"] == 0.5
    assert (
        tools["sessions_list"]["avg_ms"] == 100.0
        and tools["sessions_list"]["top_skill"] == "sessions"
    )
    assert tools["note_read"]["avg_ms"] is None

    by_src = {s["source"]: s for s in out["runs"]["by_source"]}
    assert by_src["api"]["completed"] == 2 and by_src["api"]["avg_s"] == 10.0
    assert out["runs"]["failures"][0]["id"] == "run-2"
    assert out["jobs"][0] == {"kind": "research", "total": 2, "by_status": {"done": 1, "failed": 1}}

    cmds = {c["tool"]: c for c in out["browser"]["commands"]}
    assert cmds["browse_read"]["ok"] == 1 and cmds["browse_read"]["failed"] == 1
    assert cmds["browse_read"]["avg_ms"] == 3000.0 and cmds["browse_read"]["device"] == "server"
    assert cmds["browse_act"]["expired"] == 1
    assert cmds["assistant_speak"]["browser"] is False and cmds["assistant_speak"]["pending"] == 1
    assert out["browser"]["commands"][-1]["tool"] == "assistant_speak"  # browser first
    assert (
        out["browser"]["pulses"][0]["name"] == "Prices"
        and out["browser"]["pulses"][0]["alerted"] == 1
    )
    assert out["browser"]["workflows"][0]["slug"] == "send"
    trail = out["browser"]["trail"]
    assert trail["visits"] == 2 and trail["pages"] == 1 and trail["dwell_s"] == 45
    assert trail["top_hosts"][0]["domain"] == "a.com"

    (conv,) = out["conversations"]
    assert (
        conv["conversation"] == "chat:a"
        and conv["title"] == "Hello"
        and conv["chat_id"] == "chat-uuid"
    )

    assert out["bucket"] == "day" and len(out["series"]) == 8
    assert sum(sum(p["tokens"].values()) for p in out["series"]) == 1860
    assert sum(p["calls"] for p in out["series"]) == 4
    assert sum(p["tool_calls"] for p in out["series"]) == 3
    assert sum(p["turns"] for p in out["series"]) == 3
    assert out["series_models"] == ["p@big", "p@small"]
    assert out["ledger_since"] is not None


def test_series_groups_other_models(cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analytics, "TOP_SERIES_MODELS", 1)
    _seed(cfg)
    out = analytics.analytics_payload(cfg, "24h", now=NOW)
    assert out["series_models"] == ["p@big", "other"]
    assert out["bucket"] == "hour" and len(out["series"]) == 24
    assert (
        sum(p["tokens"]["other"] for p in out["series"]) == 0
    )  # small only had a 0-token error in 24h


def test_cost_when_priced(cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed(cfg)
    monkeypatch.setattr(analytics, "price_table", lambda _c: {"p@big": (1.0, 2.0)})
    out = analytics.analytics_payload(cfg, "7d", now=NOW)
    # (1500 * 1 + 300 * 2) / 1e6
    assert out["priced"] is True and out["totals"]["cost"] == pytest.approx(0.0021)
    models = {m["model"]: m for m in out["models"]}
    assert models["p@big"]["priced"] and not models["p@small"]["priced"]


def test_empty_database(cfg: Any) -> None:
    out = analytics.analytics_payload(cfg, "30d", now=NOW)
    assert out["totals"]["llm_calls"] == 0 and out["models"] == [] and out["ledger_since"] is None
    assert len(out["series"]) == 31


def test_routes(cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed(cfg)
    monkeypatch.setattr(analytics, "_now", lambda: NOW)
    with TestClient(api_server.create_app(cfg)) as client:
        assert client.get("/v1/portal/settings/analytics").status_code == 401
        assert client.get("/v1/portal/settings/analytics?range=1y", headers=AUTH).status_code == 422
        body = client.get("/v1/portal/settings/analytics?range=7d", headers=AUTH).json()
        assert body["totals"]["llm_calls"] == 4

        calls = client.get(
            "/v1/portal/settings/analytics/calls?model=p@big&range=7d", headers=AUTH
        ).json()
        assert calls["kind"] == "llm"
        assert sorted(c["id"] for c in calls["items"]) == ["l1", "l2"]
        assert calls["items"][0]["chat_id"] == "chat-uuid"

        tools = client.get(
            "/v1/portal/settings/analytics/calls?kind=tool&tool=sessions_list&failed=true",
            headers=AUTH,
        ).json()
        assert [c["id"] for c in tools["items"]] == ["t2"]
        assert (
            client.get("/v1/portal/settings/analytics/calls?kind=x", headers=AUTH).status_code
            == 422
        )


def test_cache(cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        analytics, "analytics_payload", lambda c, r: calls.append(r) or {"range": r}
    )
    analytics.cached_payload(cfg, "7d")
    analytics.cached_payload(cfg, "7d")
    analytics.cached_payload(cfg, "24h")
    analytics.cached_payload(cfg, "7d", refresh=True)
    assert calls == ["7d", "24h", "7d"]
