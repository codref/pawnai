"""Backups (docs/BACKUP.md): archive writer, run, verify, prune, restore, pg plans."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from pawn_agent.utils.config import AgentConfig
from pawn_server.core.backup import archive as arc
from pawn_server.core.backup import pg, restore, run, sources


class FakeS3:
    """Just enough of boto3's S3 client for backups and storage stats."""

    def __init__(self, objects: dict[str, bytes] | None = None) -> None:
        self.objects: dict[str, bytes] = dict(objects or {})
        self.uploaded: list[str] = []

    def get_paginator(self, _name: str) -> Any:
        fake = self

        class _P:
            def paginate(self, Bucket: str, Prefix: str = "") -> Any:  # noqa: N803
                keys = sorted(k for k in fake.objects if k.startswith(Prefix))
                yield {
                    "Contents": [
                        {
                            "Key": k,
                            "Size": len(fake.objects[k]),
                            "LastModified": datetime(2026, 12, 1, tzinfo=timezone.utc),
                        }
                        for k in keys
                    ]
                }

        return _P()

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        if Key not in self.objects:
            raise KeyError(Key)
        return {"ContentLength": len(self.objects[Key])}

    def upload_fileobj(self, fh: Any, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects[Key] = fh.read()

    def upload_file(self, path: str, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects[Key] = Path(path).read_bytes()
        self.uploaded.append(Key)

    def delete_object(self, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects.pop(Key, None)

    def get_bucket_versioning(self, Bucket: str) -> dict:  # noqa: N803
        return {"Status": "Enabled"}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state"
    (state / "vectors" / "t.lance").mkdir(parents=True)
    (state / "vectors" / "t.lance" / "data.bin").write_bytes(b"lance-bytes")
    (state / "settings.override.yaml").write_text("coworker: {}\n")
    (state / "browser").mkdir()
    (state / "browser" / "chrome").write_bytes(b"x" * 100)
    db = sqlite3.connect(state / "state.db")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE t (v TEXT)")
    db.executemany("INSERT INTO t VALUES (?)", [("a",), ("b",)])
    db.commit()  # rows may sit in state.db-wal: the online backup must fold them in
    store = tmp_path / ".matrix-store"
    store.mkdir()
    (store / "keys.db").write_bytes(b"not sqlite, just keys")
    (tmp_path / "pawnai.yaml").write_text("api: {token: secret}\n")

    buckets = {
        "vault": FakeS3({"Pawn/Today.md": b"# today", "People/ann.md": b"Ann", "Pawn/": b""}),
        "audio": FakeS3({"s1/chunk.wav": b"RIFF" + b"0" * 64, "audio-chunks/msg.json": b"{}"}),
        "backups": FakeS3(),
    }
    monkeypatch.setattr(sources, "s3_client", lambda conf: buckets[conf.bucket])
    cfg = AgentConfig(
        db_dsn=f"sqlite:///{tmp_path / 'db.sqlite'}",
        s3={"bucket": "audio"},
        vault={"s3": {"bucket": "vault"}},
        diarize_queue={"topic": "audio-chunks", "bucket_name": "audio"},
        agent={"sallm": {"state_dir": str(state)}},
        matrix_bot={"store_path": str(store)},
        backup={"s3": {"bucket": "backups", "prefix": "pb"}, "keep_last": 2},
    )

    def fake_dump(dsn: str, setting: str, writer: Any) -> tuple[dict, list]:
        size = writer.add_bytes(pg.DUMP_MEMBER, b"PGDMP-fake-dump")
        return {"method": "binary", "tool": "fake", "bytes": size}, []

    monkeypatch.setattr(pg, "dump_database", fake_dump)
    db.close()
    return {"cfg": cfg, "buckets": buckets, "state": state, "tmp": tmp_path, "db": db}


def _names(path: Path) -> set[str]:
    with tarfile.open(path) as tar:
        return {m.name for m in tar.getmembers()}


def test_run_backup_writes_complete_archive(env: dict[str, Any]) -> None:
    cfg = env["cfg"]
    result = run.run_backup(cfg, "cli")
    path = Path(result["path"])
    assert path.exists() and run.ARCHIVE_RE.match(path.name)
    assert not list(path.parent.glob("*.partial"))
    names = _names(path)
    assert {
        "db/pawn.dump",
        "s3/vault/Pawn/Today.md",
        "s3/vault/People/ann.md",
        "s3/audio/s1/chunk.wav",
        "state/state.db",
        "state/settings.override.yaml",
        "state/vectors/t.lance/data.bin",
        "local/matrix_store/keys.db",
        "manifest.json",
    } <= names
    assert "s3/audio/audio-chunks/msg.json" not in names  # queue topic in the same bucket
    assert not any(n.startswith("state/browser/") for n in names)  # include.browser off
    assert not any(n.startswith("state/backups/") for n in names)  # never archive ourselves
    assert not any(n.startswith("local/config/") for n in names)  # secrets off by default
    assert not any(n.endswith("-wal") for n in names)

    # The SQLite snapshot holds the committed rows.
    with tarfile.open(path) as tar:
        data = tar.extractfile("state/state.db").read()  # type: ignore[union-attr]
    snap = env["tmp"] / "snap.db"
    snap.write_bytes(data)
    assert sqlite3.connect(snap).execute("SELECT count(*) FROM t").fetchone()[0] == 2

    manifest = arc.read_manifest(path)
    assert manifest["sections"]["vault"]["objects"] == 2
    assert manifest["sections"]["audio"]["excluded_prefixes"] == ["audio-chunks/"]
    assert arc.verify_archive(path)["ok"] is True
    assert result["remote_uri"] == f"s3://backups/pb/{path.name}"
    assert f"pb/{path.name}" in env["buckets"]["backups"].objects


def test_include_secrets_and_only(env: dict[str, Any]) -> None:
    cfg = env["cfg"]
    from pawn_agent.utils import config as config_mod

    config_mod._loaded_config_file = str(env["tmp"] / "pawnai.yaml")
    try:
        result = run.run_backup(cfg, "cli", only=["state"], include_secrets=True, upload=False)
    finally:
        config_mod._loaded_config_file = None
    names = _names(Path(result["path"]))
    assert "local/config/pawnai.yaml" in names
    assert not any(n.startswith(("db/", "s3/", "local/matrix_store")) for n in names)
    assert result["remote_uri"] is None
    with pytest.raises(run.BackupError):
        run.run_backup(cfg, "cli", only=["nope"])


def test_verify_detects_tampering(env: dict[str, Any], tmp_path: Path) -> None:
    path = Path(run.run_backup(env["cfg"], "cli", upload=False)["path"])
    bad = tmp_path / "bad.tar"
    with tarfile.open(path) as src, tarfile.open(bad, "w") as dst:
        for m in src.getmembers():
            data = src.extractfile(m).read()  # type: ignore[union-attr]
            if m.name == "s3/vault/Pawn/Today.md":
                data = b"# tampered"
                m.size = len(data)
            dst.addfile(m, io.BytesIO(data))
    result = arc.verify_archive(bad)
    assert result["ok"] is False
    assert any("Today.md" in e for e in result["errors"])


def test_failure_leaves_no_partial_and_records_run(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_agent.utils.db import BackupRun
    from pawn_core.database import Base, get_engine

    cfg = env["cfg"]
    Base.metadata.create_all(get_engine(cfg.db_dsn), tables=[BackupRun.__table__])

    def boom(*_a: Any) -> Any:
        raise pg.PgError("pg_dump exited 1")

    monkeypatch.setattr(pg, "dump_database", boom)
    with pytest.raises(run.BackupError, match="pg_dump exited 1"):
        run.run_backup(cfg, "portal")
    directory = run.backup_dir(cfg)
    assert not list(directory.glob("pawn-backup-*"))
    runs = run.list_runs(cfg)
    assert runs[0]["status"] == "failed" and "pg_dump" in runs[0]["error"]
    assert runs[0]["trigger"] == "portal"


def test_lock_refuses_a_second_backup(env: dict[str, Any]) -> None:
    cfg = env["cfg"]
    with run.backup_lock(cfg):
        assert run.is_running(cfg) is True
        with pytest.raises(run.BackupBusy):
            run.run_backup(cfg, "cron")
    assert run.is_running(cfg) is False


def test_prune_keeps_last_local_and_remote(env: dict[str, Any]) -> None:
    cfg = env["cfg"]
    directory = run.backup_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    remote = env["buckets"]["backups"]
    for day in ("01", "02", "03", "04"):
        name = f"pawn-backup-202612{day}T033000Z.tar"
        (directory / name).write_bytes(b"x")
        arc.sidecar_path(directory / name).write_text("{}")
        remote.objects[f"pb/{name}"] = b"x"
    (directory / "notes.txt").write_text("keep me")
    removed = run.prune(cfg)
    assert sorted(removed["local"]) == [
        "pawn-backup-20261201T033000Z.tar",
        "pawn-backup-20261202T033000Z.tar",
    ]
    assert sorted(p.name for p in directory.glob("pawn-backup-*.tar")) == [
        "pawn-backup-20261203T033000Z.tar",
        "pawn-backup-20261204T033000Z.tar",
    ]
    assert not (directory / "pawn-backup-20261201T033000Z.tar.json").exists()
    assert (directory / "notes.txt").exists()
    assert sorted(k for k in remote.objects) == [
        "pb/pawn-backup-20261203T033000Z.tar",
        "pb/pawn-backup-20261204T033000Z.tar",
    ]


def test_restore_state_and_buckets(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = env["cfg"]
    path = Path(run.run_backup(cfg, "cli", upload=False)["path"])
    monkeypatch.setattr(restore, "_serve_running", lambda _cfg: False)
    with pytest.raises(restore.RestoreError, match="--confirm"):
        restore.restore_archive(cfg, path, confirm=False)

    # Lose data, then restore it.
    (env["state"] / "settings.override.yaml").write_text("changed\n")
    env["buckets"]["vault"].objects.clear()
    result = restore.restore_archive(cfg, path, confirm=True, only=["state", "vault"])
    assert result["vault"]["put"] == 2
    assert env["buckets"]["vault"].objects["Pawn/Today.md"] == b"# today"
    assert (env["state"] / "settings.override.yaml").read_text() == "coworker: {}\n"
    aside = Path(result["state"]["moved_aside"])
    assert (aside / "settings.override.yaml").read_text() == "changed\n"
    assert path.exists()  # the backups dir inside state_dir is never moved aside

    # A second restore skips objects already there with the same size.
    again = restore.restore_archive(cfg, path, confirm=True, only=["vault"])
    assert again["vault"] == {"put": 0, "skipped": 2, "bucket": "vault"}


def test_restore_refuses_while_serve_answers(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = env["cfg"]
    path = Path(run.run_backup(cfg, "cli", upload=False)["path"])
    monkeypatch.setattr(restore, "_serve_running", lambda _cfg: True)
    with pytest.raises(restore.RestoreError, match="serve"):
        restore.restore_archive(cfg, path, confirm=True, only=["state"])


def test_unsafe_member_names_are_refused() -> None:
    for bad in ("../etc/passwd", "a/../../b", ""):
        with pytest.raises(arc.ArchiveError):
            arc.safe_member_name(bad)
    assert arc.safe_member_name("/state//x.db") == "state/x.db"


def test_pg_plans_and_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [p.kind for p in pg.resolve_plans("copy")] == ["copy"]
    assert pg.resolve_plans("docker:pg")[0].container == "pg"
    assert (
        pg.resolve_plans("/usr/lib/postgresql/17/bin/pg_dump")[0].binary_dir
        == "/usr/lib/postgresql/17/bin"
    )

    monkeypatch.setattr(pg.shutil, "which", lambda name: None)
    monkeypatch.setattr(pg, "_docker_running", lambda c: True)
    assert [p.kind for p in pg.resolve_plans("auto")] == ["docker", "copy"]
    monkeypatch.setattr(pg.shutil, "which", lambda name: "/usr/bin/pg_dump")
    assert [p.kind for p in pg.resolve_plans("auto")] == ["binary", "docker", "copy"]

    target = pg.db_target("postgresql+psycopg://pawn:s3cret@localhost:5433/pawn")
    assert (target.port, target.user, target.database) == (5433, "pawn", "pawn")
    argv, envv = pg._tool_argv(pg.PgPlan("docker", container="pg"), "pg_dump", target, ["-Fc"])
    assert "s3cret" not in " ".join(argv) and envv["PGPASSWORD"] == "s3cret"
    assert argv[:7] == ["docker", "exec", "-i", "-e", "PGPASSWORD", "pg", "pg_dump"]
    argv, _ = pg._tool_argv(pg.PgPlan("binary", binary_dir="/opt/pg"), "pg_restore", target, [])
    assert argv[0] == "/opt/pg/pg_restore" and "5433" in argv


def test_dump_falls_through_to_next_plan(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        pg, "resolve_plans", lambda s: [pg.PgPlan("binary", binary_dir="/nope"), pg.PgPlan("copy")]
    )

    def fail(plan: Any, target: Any, writer: Any) -> dict:
        raise pg.PgError("server version mismatch")

    monkeypatch.setattr(pg, "_dump_with_tool", fail)
    monkeypatch.setattr(
        pg, "_dump_with_copy", lambda target, writer: {"method": "copy", "bytes": 1}
    )
    writer = arc.ArchiveWriter(tmp_path / "x.tar")
    section, warnings = pg.dump_database("postgresql://u:p@h/db", "auto", writer)
    writer.abort()
    assert section["method"] == "copy"
    assert "server version mismatch" in warnings[0]


def test_inventory_reports_sizes(env: dict[str, Any]) -> None:
    inv = run.inventory(env["cfg"], only=["vault", "audio", "state"])
    assert inv["sections"]["vault"]["objects"] == 2
    assert inv["sections"]["audio"]["objects"] == 1
    assert inv["sections"]["state"]["files"] >= 3
    assert inv["bytes"] > 0
    assert json.dumps(inv)  # serialisable for the CLI / API
