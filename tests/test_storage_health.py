"""Diagnostics → Storage & health and Backups routes (docs/BACKUP.md)."""

from __future__ import annotations

import os
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from pawn_agent.core import worker_status
from pawn_agent.utils.config import AgentConfig, load_config
from pawn_core.config import VaultS3Config
from pawn_server.core import api_server, storage_health
from pawn_server.core.backup import run as backup_run
from pawn_server.core.backup import sources
from tests.test_backup import FakeS3

AUTH = {"Authorization": "Bearer tok"}
Usage = namedtuple("Usage", "total used free")


def _cfg(tmp_path: Path, **extra: Any) -> AgentConfig:
    return AgentConfig(
        db_dsn=f"sqlite:///{tmp_path / 'db.sqlite'}",
        agent={"sallm": {"state_dir": str(tmp_path / "state")}},
        **extra,
    )


def _levels(checks: list[dict]) -> dict[str, str]:
    return {c["id"]: c["level"] for c in checks}


def test_bucket_stats_breakdown_and_asymmetric(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeS3(
        {
            "Pawn/Today.md": b"a" * 10,
            "Pawn/Items/x.md": b"b" * 30,
            "People/ann.md": b"c" * 5,
            "00000~Welcome.md": b"w",
            "root.md": b"r",
        }
    )
    monkeypatch.setattr(sources, "s3_client", lambda conf: fake)
    conf = VaultS3Config(bucket="v")
    out = storage_health.bucket_stats("vault", conf, asymmetric_check=True)
    assert out["reachable"] and out["objects"] == 5 and out["bytes"] == 47
    groups = {g["group"]: g for g in out["breakdown"]}
    assert groups["Pawn/"]["objects"] == 2 and groups["Pawn/"]["bytes"] == 40
    assert groups["(root files)"]["objects"] == 2
    assert out["asymmetric_keys"] == 1
    assert out["versioning"] == "Enabled"
    assert out["largest"][0] == {"key": "Pawn/Items/x.md", "bytes": 30}


def test_unconfigured_and_unreachable_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    conf = VaultS3Config()
    assert storage_health.bucket_stats("vault", conf)["error"] == "not configured"

    def broken(_conf: Any) -> Any:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(sources, "s3_client", broken)
    out = storage_health.bucket_stats("audio", conf.model_copy(update={"bucket": "a"}))
    assert out["reachable"] is False and "refused" in out["error"]


def test_health_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path)
    storage = {
        "database": {
            "reachable": True,
            "connections": 95,
            "max_connections": 100,
            "longest_query_s": 900,
        },
        "buckets": [
            {"role": "vault", "bucket": "v", "reachable": True, "asymmetric_keys": 3},
            {"role": "audio", "bucket": "a", "reachable": False, "error": "timeout"},
        ],
    }
    monkeypatch.setattr(storage_health.shutil, "disk_usage", lambda p: Usage(1000, 980, 20))
    worker_status.reset()
    worker_status.started("scheduler", poll_interval_seconds=30)
    worker_status.update(
        "scheduler", last_tick_at=(datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    )
    worker_status.started("drops", interval_seconds=60)
    worker_status.tick("drops", error="model down")
    try:
        checks = storage_health.health_checks(
            cfg,
            storage,
            db_status={"reachable": True, "revision": "0043", "head": "0044"},
            queues=[{"name": "diarize", "dead_letters": 2, "paused": True}],
        )
    finally:
        worker_status.reset()
    lv = _levels(checks)
    assert lv["db"] == "warn"  # behind head
    assert lv["db_connections"] == "warn" and lv["db_long_query"] == "warn"
    assert lv["s3_vault"] == "fail" and lv["s3_audio"] == "fail"
    assert lv["disk_state_dir"] == "fail"  # 2% free
    assert lv["queue_diarize"] == "warn" and lv["queue_diarize_paused"] == "warn"
    assert lv["worker_scheduler"] == "warn" and lv["worker_drops"] == "warn"
    assert lv["backup"] == "warn"  # none yet
    assert checks[0]["level"] == "fail"  # failures sort first


def test_backup_age_and_failed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path, backup={"enabled": True, "max_age_hours": 24})
    monkeypatch.setattr(storage_health.shutil, "disk_usage", lambda p: Usage(1000, 100, 900))
    db = {"reachable": True, "revision": "1", "head": "1"}
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(
        backup_run,
        "last_ok",
        lambda c: {"at": (now - timedelta(hours=2)).isoformat(), "size_bytes": 10},
    )
    monkeypatch.setattr(backup_run, "list_runs", lambda c, limit=1: [{"status": "ok"}])
    assert _levels(storage_health.health_checks(cfg, {}, db_status=db))["backup"] == "ok"

    monkeypatch.setattr(
        backup_run,
        "last_ok",
        lambda c: {"at": (now - timedelta(days=3)).isoformat(), "size_bytes": 10},
    )
    monkeypatch.setattr(
        backup_run, "list_runs", lambda c, limit=1: [{"status": "failed", "error": "disk full"}]
    )
    lv = _levels(storage_health.health_checks(cfg, {}, db_status=db))
    assert lv["backup"] == "warn" and lv["backup_failed"] == "fail"

    # The next backup would not fit on the backup disk.
    monkeypatch.setattr(
        backup_run, "last_ok", lambda c: {"at": now.isoformat(), "size_bytes": 5000}
    )
    lv = _levels(storage_health.health_checks(cfg, {}, db_status=db))
    assert lv["disk_state_dir"] == "warn"


def test_storage_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path)
    calls = []

    def collect(_cfg: Any) -> dict:
        calls.append(1)
        return {
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "database": {},
            "buckets": [],
            "local": {},
        }

    monkeypatch.setattr(storage_health, "collect_storage", collect)
    assert storage_health.cached_storage(cfg)["cached"] is False
    assert storage_health.cached_storage(cfg)["cached"] is True
    assert storage_health.cached_storage(cfg, refresh=True)["cached"] is False
    assert len(calls) == 2


def test_local_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    state = tmp_path / "state"
    (state / "vectors").mkdir(parents=True)
    (state / "vectors" / "a").write_bytes(b"x" * 100)
    (state / "state.db").write_bytes(b"y" * 10)
    (state / "backups").mkdir()
    (state / "backups" / "pawn-backup-20261201T000000Z.tar").write_bytes(b"z" * 1000)
    out = storage_health.local_stats(cfg)
    names = [e["name"] for e in out["state"]]
    assert names == ["vectors", "state.db"]  # backups listed apart, biggest first
    assert out["state_bytes"] == 110
    assert any(o["name"] == "Backups" and o["bytes"] == 1000 for o in out["other"])
    assert out["disks"] and out["disks"][0]["total_bytes"] > 0


@pytest.fixture
def app_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    for key in list(os.environ):
        if key.startswith("PAWN_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    data = {
        "db_dsn": f"sqlite:///{tmp_path / 'db.sqlite'}",
        "api": {"token": "tok", "portal_dir": ""},
        "agent": {"sallm": {"state_dir": str(tmp_path / "state")}},
    }
    (tmp_path / "pawnai.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config()


def test_routes(app_cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        storage_health,
        "collect_storage",
        lambda c: {
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "database": {},
            "buckets": [],
            "local": {},
        },
    )
    started: list[str] = []
    monkeypatch.setattr(backup_run, "run_backup", lambda cfg, trigger: started.append(trigger))
    with TestClient(api_server.create_app(app_cfg)) as client:
        assert client.get("/v1/portal/settings/storage").status_code == 401
        body = client.get("/v1/portal/settings/storage?refresh=true", headers=AUTH).json()
        assert body["overall"] in ("ok", "warn", "fail")
        assert any(c["id"] == "backup" for c in body["health"])

        summary = client.get("/v1/portal/settings/backups", headers=AUTH).json()
        assert summary["running"] is False and summary["runs"] == [] and summary["local"] == []
        assert summary["config"]["dir"].endswith("backups")

        assert client.post("/v1/portal/settings/backups", headers=AUTH).status_code == 202
        with backup_run.backup_lock(app_cfg):
            assert client.post("/v1/portal/settings/backups", headers=AUTH).status_code == 409
    assert started == ["portal"]
