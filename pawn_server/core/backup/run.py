"""Run, list and prune backups (docs/BACKUP.md).

One backup at a time per backup dir (an ``fcntl`` lock on ``{dir}/.lock``),
so the cron loop, the portal button and the CLI never overlap. Each attempt
is a ``backup_runs`` row when the database is reachable; progress goes to
:mod:`pawn_agent.core.worker_status` under ``backup``.
"""

from __future__ import annotations

import fcntl
import logging
import re
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from pawn_server.core.backup import archive as arc
from pawn_server.core.backup import pg, sources

logger = logging.getLogger(__name__)

ARCHIVE_RE = re.compile(r"^pawn-backup-\d{8}T\d{6}Z\.tar$")
SECTIONS = ("db", "vault", "audio", "state", "matrix_store", "browser", "secrets")


class BackupBusy(Exception):
    """Another backup holds the lock."""


class BackupError(Exception):
    """A backup failed."""


def backup_dir(cfg: Any) -> Path:
    raw = (cfg.backup.dir or "").strip()
    if not raw:
        return sources.state_dir(cfg) / "backups"
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def existing_ancestor(path: Path) -> Path:
    """*path* or its nearest existing parent (for disk usage before mkdir)."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path("/")


def archive_name(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"pawn-backup-{now.strftime('%Y%m%dT%H%M%SZ')}.tar"


@contextmanager
def backup_lock(cfg: Any) -> Iterator[None]:
    directory = backup_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    fh = open(directory / ".lock", "a+")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BackupBusy("a backup is already running") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


def is_running(cfg: Any) -> bool:
    try:
        with backup_lock(cfg):
            return False
    except BackupBusy:
        return True


def apply_only(
    cfg: Any, only: Optional[list[str]], include_secrets: bool = False
) -> dict[str, bool]:
    """Effective include flags (``only`` narrows them to the named sections)."""
    flags = {name: bool(getattr(cfg.backup.include, name)) for name in SECTIONS}
    if only:
        unknown = [o for o in only if o not in SECTIONS]
        if unknown:
            raise BackupError(
                f"unknown section(s): {', '.join(unknown)}; use {', '.join(SECTIONS)}"
            )
        flags = {name: name in only for name in SECTIONS}
    if include_secrets:
        flags["secrets"] = True
    return flags


@contextmanager
def _included(cfg: Any, flags: dict[str, bool]) -> Iterator[None]:
    """Temporarily point ``cfg.backup.include`` at *flags*."""
    saved = cfg.backup.include.model_copy()
    for name, value in flags.items():
        setattr(cfg.backup.include, name, value)
    try:
        yield
    finally:
        cfg.backup.include = saved


# ── backup_runs rows (best effort: a backup must not need the DB) ─────────────


def _db_call(cfg: Any, fn: Callable[[Any], Any]) -> Any:
    try:
        from pawn_core.database import _get_session  # noqa: PLC0415

        with _get_session(cfg.db_dsn) as db:
            return fn(db)
    except Exception as exc:  # noqa: BLE001
        logger.debug("backup_runs unavailable: %s", exc)
        return None


def _row_start(cfg: Any, run_id: str, trigger: str, started: datetime) -> None:
    from pawn_agent.utils.db import BackupRun  # noqa: PLC0415

    _db_call(
        cfg,
        lambda db: db.add(
            BackupRun(
                id=run_id,
                trigger=trigger,
                status="running",
                started_at=started.replace(tzinfo=None),
            )
        ),
    )


def _row_finish(cfg: Any, run_id: str, **fields: Any) -> None:
    from pawn_agent.utils.db import BackupRun  # noqa: PLC0415

    def _update(db: Any) -> None:
        row = db.get(BackupRun, run_id)
        if row is None:
            return
        for k, v in fields.items():
            setattr(row, k, v)

    _db_call(cfg, _update)


def list_runs(cfg: Any, limit: int = 30) -> list[dict[str, Any]]:
    from pawn_agent.utils.db import BackupRun  # noqa: PLC0415

    def _rows(db: Any) -> list[dict[str, Any]]:
        rows = db.query(BackupRun).order_by(BackupRun.started_at.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "trigger": r.trigger,
                "status": r.status,
                "started_at": _iso(r.started_at),
                "finished_at": _iso(r.finished_at),
                "path": r.path,
                "remote_uri": r.remote_uri,
                "size_bytes": r.size_bytes,
                "sections": r.sections or {},
                "warnings": r.warnings or [],
                "error": r.error,
            }
            for r in rows
        ]

    return _db_call(cfg, _rows) or []


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


# ── progress ──────────────────────────────────────────────────────────────────


def _status(**fields: Any) -> None:
    from pawn_agent.core import worker_status  # noqa: PLC0415

    worker_status.update("backup", **fields)


# ── run ───────────────────────────────────────────────────────────────────────


def _pawn_version() -> Optional[str]:
    try:
        from pawn_diarize import __version__  # noqa: PLC0415

        return str(__version__)
    except Exception:  # noqa: BLE001
        return None


def run_backup(
    cfg: Any,
    trigger: str = "cli",
    *,
    only: Optional[list[str]] = None,
    include_secrets: bool = False,
    upload: bool = True,
    on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Write one archive; returns a summary dict. Raises BackupBusy / BackupError."""
    flags = apply_only(cfg, only, include_secrets)
    directory = backup_dir(cfg)
    with backup_lock(cfg), _included(cfg, flags):
        for stale in directory.glob("pawn-backup-*.tar.partial"):
            stale.unlink(missing_ok=True)
        started = datetime.now(timezone.utc)
        run_id = uuid.uuid4().hex
        _row_start(cfg, run_id, trigger, started)
        final = directory / archive_name(started)
        writer = arc.ArchiveWriter(final)
        sections: dict[str, Any] = {}
        warnings: list[str] = []

        def phase(name: str, **extra: Any) -> None:
            _status(running=True, phase=name, run_id=run_id, bytes=writer.bytes_written, **extra)
            if on_progress is not None:
                on_progress(name, {"bytes": writer.bytes_written, **extra})

        try:
            if flags["db"]:
                phase("db")
                section, warn = pg.dump_database(cfg.db_dsn, cfg.backup.pg_dump, writer)
                sections["db"] = section
                warnings.extend(warn)
            for src in sources.bucket_sources(cfg):
                phase(src.section, bucket=src.bucket)
                section, warn = sources.add_bucket(
                    writer, src, progress=lambda p, s=src.section: phase(s, **p)
                )
                sections[src.section] = section
                warnings.extend(warn)
            for name, root, skip in sources.local_sources(cfg, directory):
                phase(name)
                arcroot = "state" if name == "state" else f"local/{name}"
                section, warn = sources.add_tree(
                    writer, root, arcroot, skip_dirs=skip, progress=lambda p, n=name: phase(n, **p)
                )
                sections[name] = section
                warnings.extend(warn)
            files = sources.single_files(cfg)
            if files:
                phase("files")
                for arcname, path in files:
                    writer.add_file(arcname, path)
                sections["files"] = {"files": [a for a, _ in files]}
            phase("manifest")
            disk = shutil.disk_usage(directory)
            manifest = {
                "created_at": started.isoformat(),
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "trigger": trigger,
                "run_id": run_id,
                "pawn_version": _pawn_version(),
                "include": flags,
                "sections": sections,
                "warnings": warnings,
                "disk_free_bytes": disk.free,
            }
            path = writer.finish(manifest)
        except Exception as exc:
            writer.abort()
            _row_finish(
                cfg,
                run_id,
                status="failed",
                finished_at=datetime.now(timezone.utc).replace(tzinfo=None),
                error=str(exc)[:2000],
                sections=sections,
                warnings=warnings,
            )
            _status(running=False, phase="failed", error=str(exc)[:300])
            raise BackupError(str(exc)) from exc

        size = path.stat().st_size
        remote_uri = None
        if upload and cfg.backup.s3.bucket:
            phase("upload")
            try:
                remote_uri = upload_archive(cfg, path)
            except Exception as exc:  # noqa: BLE001 - local archive is still good
                warnings.append(f"upload failed: {exc}")
        pruned = prune(cfg)
        _row_finish(
            cfg,
            run_id,
            status="ok",
            finished_at=datetime.now(timezone.utc).replace(tzinfo=None),
            path=str(path),
            remote_uri=remote_uri,
            size_bytes=size,
            sections=sections,
            warnings=warnings,
        )
        _status(
            running=False,
            phase="done",
            last_ok_at=datetime.now(timezone.utc),
            last_path=str(path),
            last_size=size,
            error=None,
        )
        return {
            "id": run_id,
            "path": str(path),
            "remote_uri": remote_uri,
            "size_bytes": size,
            "sections": sections,
            "warnings": warnings,
            "pruned": pruned,
        }


def inventory(
    cfg: Any, *, only: Optional[list[str]] = None, include_secrets: bool = False
) -> dict[str, Any]:
    """What a backup would contain, with sizes (``--dry-run``)."""
    flags = apply_only(cfg, only, include_secrets)
    out: dict[str, Any] = {"include": flags, "sections": {}, "warnings": []}
    directory = backup_dir(cfg)
    with _included(cfg, flags):
        if flags["db"]:
            try:
                from sqlalchemy import text  # noqa: PLC0415

                from pawn_core.database import get_engine  # noqa: PLC0415

                with get_engine(cfg.db_dsn).connect() as conn:
                    size = conn.execute(
                        text("SELECT pg_database_size(current_database())")
                    ).scalar()
                plans = pg.resolve_plans(cfg.backup.pg_dump)
                out["sections"]["db"] = {"bytes": int(size or 0), "method": plans[0].label()}
            except Exception as exc:  # noqa: BLE001
                out["warnings"].append(f"db: {exc}")
        for src in sources.bucket_sources(cfg):
            try:
                out["sections"][src.section] = sources.bucket_inventory(src)
            except Exception as exc:  # noqa: BLE001
                out["warnings"].append(f"{src.section}: {exc}")
        for name, root, skip in sources.local_sources(cfg, directory):
            files, size = sources.tree_size(root, skip)
            out["sections"][name] = {"path": str(root), "files": files, "bytes": size}
        files = sources.single_files(cfg)
        if files:
            out["sections"]["files"] = {"files": [a for a, _ in files]}
    out["bytes"] = sum(int(s.get("bytes") or 0) for s in out["sections"].values())
    out["dir"] = str(directory)
    out["disk_free_bytes"] = shutil.disk_usage(existing_ancestor(directory)).free
    return out


# ── remote copy ───────────────────────────────────────────────────────────────


def _remote(cfg: Any) -> tuple[Any, str, str]:
    conf = cfg.backup.s3
    prefix = (conf.prefix or "").strip("/")
    return sources.s3_client(conf), conf.bucket, f"{prefix}/" if prefix else ""


def upload_archive(cfg: Any, path: Path) -> str:
    client, bucket, prefix = _remote(cfg)
    for local in (path, arc.sidecar_path(path)):
        if local.exists():
            client.upload_file(str(local), bucket, prefix + local.name)
    return f"s3://{bucket}/{prefix}{path.name}"


def list_remote(cfg: Any) -> list[dict[str, Any]]:
    if not cfg.backup.s3.bucket:
        return []
    client, bucket, prefix = _remote(cfg)
    out: list[dict[str, Any]] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            name = obj["Key"][len(prefix) :]
            if ARCHIVE_RE.match(name):
                out.append(
                    {
                        "name": name,
                        "uri": f"s3://{bucket}/{obj['Key']}",
                        "size_bytes": int(obj.get("Size") or 0),
                        "modified_at": _iso(obj.get("LastModified")),
                    }
                )
    return sorted(out, key=lambda r: r["name"], reverse=True)


# ── listing / retention ───────────────────────────────────────────────────────


def list_local(cfg: Any) -> list[dict[str, Any]]:
    directory = backup_dir(cfg)
    if not directory.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir(), reverse=True):
        if not ARCHIVE_RE.match(path.name):
            continue
        row: dict[str, Any] = {
            "name": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "modified_at": _iso(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)),
        }
        try:
            manifest = arc.read_manifest(path)
            row["created_at"] = manifest.get("created_at")
            row["trigger"] = manifest.get("trigger")
            row["sections"] = {
                k: {
                    kk: vv
                    for kk, vv in (v or {}).items()
                    if kk in ("objects", "files", "bytes", "method")
                }
                for k, v in (manifest.get("sections") or {}).items()
            }
            row["warnings"] = len(manifest.get("warnings") or [])
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        out.append(row)
    return out


def prune(cfg: Any) -> dict[str, list[str]]:
    """Drop archives beyond ``keep_last`` locally and remotely (0 keeps all)."""
    removed: dict[str, list[str]] = {"local": [], "remote": []}
    keep = int(cfg.backup.keep_last or 0)
    if keep > 0:
        directory = backup_dir(cfg)
        archives = sorted(
            p for p in directory.glob("pawn-backup-*.tar") if ARCHIVE_RE.match(p.name)
        )
        for old in archives[:-keep]:
            old.unlink(missing_ok=True)
            arc.sidecar_path(old).unlink(missing_ok=True)
            removed["local"].append(old.name)
    rkeep = int(cfg.backup.remote_keep_last or 0) or keep
    if rkeep > 0 and cfg.backup.s3.bucket:
        try:
            client, bucket, prefix = _remote(cfg)
            names = sorted(r["name"] for r in list_remote(cfg))
            for name in names[:-rkeep]:
                client.delete_object(Bucket=bucket, Key=prefix + name)
                client.delete_object(Bucket=bucket, Key=prefix + name + ".json")
                removed["remote"].append(name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("backup: remote prune failed: %s", exc)
    return removed


def last_ok(cfg: Any) -> Optional[dict[str, Any]]:
    """Most recent good backup, from ``backup_runs`` or else the backup dir."""
    for row in list_runs(cfg, limit=20):
        if row["status"] == "ok":
            return {
                "at": row["finished_at"] or row["started_at"],
                "path": row["path"],
                "size_bytes": row["size_bytes"],
            }
    local = list_local(cfg)
    if local:
        top = local[0]
        return {
            "at": top.get("created_at") or top["modified_at"],
            "path": top["path"],
            "size_bytes": top["size_bytes"],
        }
    return None


def summary(cfg: Any) -> dict[str, Any]:
    """Everything the portal Backups page shows."""
    from pawn_agent.core import worker_status  # noqa: PLC0415

    remote: list[dict[str, Any]] = []
    remote_error = None
    try:
        remote = list_remote(cfg)
    except Exception as exc:  # noqa: BLE001
        remote_error = str(exc) or type(exc).__name__
    beat = worker_status.snapshot().get("backup") or {}
    return {
        "config": {
            "enabled": bool(cfg.backup.enabled),
            "cron": cfg.backup.cron,
            "timezone": cfg.backup.timezone or cfg.agent_scheduler.default_timezone,
            "dir": str(backup_dir(cfg)),
            "keep_last": cfg.backup.keep_last,
            "remote_keep_last": cfg.backup.remote_keep_last or cfg.backup.keep_last,
            "remote": (
                f"s3://{cfg.backup.s3.bucket}/{(cfg.backup.s3.prefix or '').strip('/')}"
                if cfg.backup.s3.bucket
                else None
            ),
            "pg_dump": cfg.backup.pg_dump,
            "include": cfg.backup.include.model_dump(),
            "max_age_hours": cfg.backup.max_age_hours,
        },
        "running": is_running(cfg),
        "progress": beat,
        "next_fire": beat.get("next_fire"),
        "runs": list_runs(cfg),
        "local": list_local(cfg),
        "remote": remote,
        "remote_error": remote_error,
    }
