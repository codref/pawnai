"""Settings → Diagnostics → Storage & health (docs/PORTAL.md#diagnostics).

Two layers:

- :func:`collect_storage` walks the database catalog, every S3 bucket Pawn
  uses and the local state directories. Listing buckets can take a while, so
  the result is cached in ``{state_dir}/diagnostics/storage.json`` and only
  recomputed on request or after :data:`CACHE_TTL_S`.
- :func:`health_checks` is cheap and always live: database reachability and
  migration, disk space, worker heartbeats, queues, backup freshness, plus the
  bucket results from the (possibly cached) storage snapshot.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

CACHE_TTL_S = 3600
CACHE_FILE = "storage.json"
MAX_OBJECTS = 250_000  # stop counting a bucket past this (reported as truncated)
TOP_TABLES = 15
TOP_GROUPS = 12

DISK_WARN = 0.10
DISK_FAIL = 0.03


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _parse(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ── database ──────────────────────────────────────────────────────────────────


def database_stats(cfg: Any) -> dict[str, Any]:
    from sqlalchemy import text  # noqa: PLC0415

    from pawn_core.database import get_engine  # noqa: PLC0415

    out: dict[str, Any] = {"reachable": False}
    try:
        with get_engine(cfg.db_dsn).connect() as conn:
            out["reachable"] = True

            def scalar(sql: str) -> Any:
                try:
                    return conn.execute(text(sql)).scalar()
                except Exception as exc:  # noqa: BLE001 - permissions / missing extension
                    logger.debug("storage stat failed (%s): %s", sql, exc)
                    conn.rollback()
                    return None

            out["server_version"] = scalar("SHOW server_version")
            out["pgvector"] = scalar("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            out["size_bytes"] = scalar("SELECT pg_database_size(current_database())")
            out["connections"] = scalar(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
            )
            mc = scalar("SHOW max_connections")
            out["max_connections"] = int(mc) if mc is not None else None
            longest = scalar(
                "SELECT EXTRACT(EPOCH FROM max(now() - query_start)) FROM pg_stat_activity "
                "WHERE state = 'active' AND pid <> pg_backend_pid() AND datname = current_database()"
            )
            out["longest_query_s"] = float(longest) if longest is not None else None
            hit = scalar(
                "SELECT sum(blks_hit)::float / nullif(sum(blks_hit) + sum(blks_read), 0) "
                "FROM pg_stat_database WHERE datname = current_database()"
            )
            out["cache_hit_ratio"] = float(hit) if hit is not None else None
            try:
                rows = conn.execute(
                    text(
                        "SELECT c.relname, pg_total_relation_size(c.oid), pg_relation_size(c.oid), "
                        "pg_indexes_size(c.oid), GREATEST(c.reltuples, 0)::bigint, "
                        "coalesce(s.n_dead_tup, 0), coalesce(s.n_live_tup, 0) "
                        "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid "
                        "WHERE n.nspname = 'public' AND c.relkind = 'r' "
                        "ORDER BY 2 DESC"
                    )
                ).fetchall()
            except Exception as exc:  # noqa: BLE001
                logger.debug("table sizes failed: %s", exc)
                rows = []
            tables = [
                {
                    "name": r[0],
                    "total_bytes": int(r[1] or 0),
                    "table_bytes": int(r[2] or 0),
                    "index_bytes": int(r[3] or 0),
                    "rows": int(r[4] or 0),
                    "dead_rows": int(r[5] or 0),
                    "live_rows": int(r[6] or 0),
                }
                for r in rows
            ]
            out["table_count"] = len(tables)
            out["rows_estimate"] = sum(t["rows"] for t in tables)
            out["tables"] = tables[:TOP_TABLES]
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc) or type(exc).__name__
    return out


# ── S3 ────────────────────────────────────────────────────────────────────────


def _group_of(rel: str, depth: int) -> str:
    parts = rel.split("/")
    if len(parts) <= 1:
        return "(root files)"
    return "/".join(parts[: min(depth, len(parts) - 1)]) + "/"


def bucket_stats(
    role: str, conf: Any, *, depth: int = 1, asymmetric_check: bool = False
) -> dict[str, Any]:
    """Object count, bytes and a by-folder breakdown for one bucket/prefix."""
    from pawn_server.core.backup.sources import s3_client  # noqa: PLC0415

    bucket = getattr(conf, "bucket", "") or ""
    prefix = (getattr(conf, "prefix", "") or "").strip("/")
    full = f"{prefix}/" if prefix else ""
    out: dict[str, Any] = {
        "role": role,
        "bucket": bucket,
        "prefix": prefix,
        "endpoint": getattr(conf, "endpoint_url", None),
        "reachable": False,
    }
    if not bucket:
        out["error"] = "not configured"
        return out
    try:
        client = s3_client(conf)
        started = time.monotonic()
        paginator = client.get_paginator("list_objects_v2")
        count = 0
        total = 0
        groups_n: Counter[str] = Counter()
        groups_b: Counter[str] = Counter()
        largest: list[tuple[int, str]] = []
        newest: Optional[datetime] = None
        oldest: Optional[datetime] = None
        asymmetric = 0
        first = True
        truncated = False
        import re  # noqa: PLC0415

        asym_re = re.compile(r"^00000[^/~]{0,5}~[^/]+$")
        for page in paginator.paginate(Bucket=bucket, Prefix=full):
            if first:
                out["latency_ms"] = round((time.monotonic() - started) * 1000)
                out["reachable"] = True
                first = False
            for obj in page.get("Contents") or []:
                rel = obj["Key"][len(full) :]
                size = int(obj.get("Size") or 0)
                count += 1
                total += size
                g = _group_of(rel, depth)
                groups_n[g] += 1
                groups_b[g] += size
                largest.append((size, rel))
                if len(largest) > 50:
                    largest = sorted(largest, reverse=True)[:5]
                mod = obj.get("LastModified")
                if mod is not None:
                    newest = mod if newest is None or mod > newest else newest
                    oldest = mod if oldest is None or mod < oldest else oldest
                if asymmetric_check and asym_re.match(rel):
                    asymmetric += 1
            if count >= MAX_OBJECTS:
                truncated = True
                break
        if first:  # empty bucket: one call answered
            out["latency_ms"] = round((time.monotonic() - started) * 1000)
            out["reachable"] = True
        top = groups_b.most_common(TOP_GROUPS)
        rest_b = total - sum(b for _, b in top)
        rest_n = count - sum(groups_n[g] for g, _ in top)
        breakdown = [{"group": g, "objects": groups_n[g], "bytes": b} for g, b in top]
        if rest_n > 0:
            breakdown.append({"group": "(other)", "objects": rest_n, "bytes": rest_b})
        out.update(
            objects=count,
            bytes=total,
            truncated=truncated,
            breakdown=breakdown,
            largest=[{"key": k, "bytes": s} for s, k in sorted(largest, reverse=True)[:5]],
            newest_at=_iso(newest),
            oldest_at=_iso(oldest),
        )
        if asymmetric_check:
            out["asymmetric_keys"] = asymmetric
        try:
            ver = client.get_bucket_versioning(Bucket=bucket)
            out["versioning"] = ver.get("Status") or "Off"
        except Exception:  # noqa: BLE001 - not supported by every S3 server
            out["versioning"] = None
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc) or type(exc).__name__
    return out


# ── local ─────────────────────────────────────────────────────────────────────


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def _dir_size(path: Path) -> tuple[int, int]:
    files = 0
    total = 0
    for dirpath, _dirs, names in os.walk(path):
        for name in names:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            files += 1
            total += st.st_size
    return files, total


def _hf_cache(cfg: Any) -> Optional[Path]:
    raw = getattr(getattr(cfg, "models", None), "hf_cache_dir", None) or os.environ.get(
        "HF_HUB_CACHE"
    )
    if raw:
        return _resolve(raw)
    home = os.environ.get("HF_HOME")
    return Path(home) / "hub" if home else Path.home() / ".cache" / "huggingface" / "hub"


def local_stats(cfg: Any) -> dict[str, Any]:
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415
    from pawn_server.core.backup.run import backup_dir, existing_ancestor  # noqa: PLC0415

    sdir = state_dir_of(cfg)
    bdir = backup_dir(cfg)
    entries: list[dict[str, Any]] = []
    if sdir.is_dir():
        for child in sorted(sdir.iterdir()):
            if child.resolve() == bdir.resolve():
                continue
            if child.is_dir():
                files, size = _dir_size(child)
            else:
                files, size = 1, child.stat().st_size
            entries.append({"name": child.name, "path": str(child), "files": files, "bytes": size})
    entries.sort(key=lambda e: e["bytes"], reverse=True)
    others: list[dict[str, Any]] = []
    extra = [
        ("Backups", bdir),
        (
            "Matrix store",
            _resolve(cfg.matrix_bot.store_path) if cfg.matrix_bot.store_path else None,
        ),
        ("Model cache (Hugging Face)", _hf_cache(cfg)),
    ]
    for label, path in extra:
        if path is None or not path.exists():
            continue
        files, size = _dir_size(path)
        others.append({"name": label, "path": str(path), "files": files, "bytes": size})
    disks: dict[int, dict[str, Any]] = {}
    for label, path in [("State dir", sdir), ("Backups", bdir), ("Working dir", Path.cwd())]:
        anchor = existing_ancestor(path)
        try:
            dev = anchor.stat().st_dev
            usage = shutil.disk_usage(anchor)
        except OSError:
            continue
        row = disks.setdefault(
            dev,
            {
                "paths": [],
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "free_ratio": (usage.free / usage.total) if usage.total else None,
            },
        )
        row["paths"].append({"label": label, "path": str(path)})
    return {
        "state_dir": str(sdir),
        "state_bytes": sum(e["bytes"] for e in entries),
        "state": entries,
        "other": others,
        "disks": list(disks.values()),
    }


# ── snapshot + cache ──────────────────────────────────────────────────────────


def _cache_path(cfg: Any) -> Path:
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

    return state_dir_of(cfg) / "diagnostics" / CACHE_FILE


def collect_storage(cfg: Any) -> dict[str, Any]:
    """The full (slow) storage snapshot."""
    started = time.monotonic()
    buckets: list[dict[str, Any]] = []
    if cfg.vault.s3.bucket:
        buckets.append(bucket_stats("vault", cfg.vault.s3, depth=1, asymmetric_check=True))
    audio = getattr(cfg, "s3", None)
    if audio is not None and getattr(audio, "bucket", ""):
        buckets.append(bucket_stats("audio", audio, depth=1))
    if cfg.backup.s3.bucket:
        buckets.append(bucket_stats("backup", cfg.backup.s3, depth=1))
    snapshot = {
        "computed_at": _iso(_now()),
        "database": database_stats(cfg),
        "buckets": buckets,
        "local": local_stats(cfg),
    }
    snapshot["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    return snapshot


def cached_storage(cfg: Any, *, refresh: bool = False) -> dict[str, Any]:
    path = _cache_path(cfg)
    if not refresh and path.is_file():
        try:
            data = json.loads(path.read_text("utf-8"))
            at = _parse(data.get("computed_at"))
            if at is not None and (_now() - at).total_seconds() < CACHE_TTL_S:
                data["cached"] = True
                return data
        except (OSError, ValueError):
            pass
    data = collect_storage(cfg)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, default=str), "utf-8")
    except OSError as exc:
        logger.debug("storage cache write failed: %s", exc)
    data["cached"] = False
    return data


# ── health ────────────────────────────────────────────────────────────────────


def _check(
    cid: str, level: str, title: str, message: str, page: Optional[str] = None
) -> dict[str, Any]:
    out = {"id": cid, "level": level, "title": title, "message": message}
    if page:
        out["page"] = page
    return out


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _ago(seconds: float) -> str:
    if seconds < 3600:
        return f"{int(seconds // 60)} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.0f} h"
    return f"{seconds / 86400:.0f} days"


def health_checks(
    cfg: Any,
    storage: dict[str, Any],
    *,
    db_status: Optional[dict[str, Any]] = None,
    queues: Optional[list[dict[str, Any]]] = None,
    queues_error: Optional[str] = None,
) -> list[dict[str, Any]]:
    from pawn_agent.core import worker_status  # noqa: PLC0415

    checks: list[dict[str, Any]] = []
    now = _now()

    # database
    dbs = db_status or {}
    if not dbs.get("reachable"):
        checks.append(_check("db", "fail", "Database", dbs.get("error") or "unreachable"))
    elif dbs.get("head") and dbs.get("revision") != dbs.get("head"):
        checks.append(
            _check(
                "db",
                "warn",
                "Database",
                f"migration {dbs.get('revision')} is behind head {dbs.get('head')}: run alembic upgrade head",
            )
        )
    else:
        checks.append(
            _check("db", "ok", "Database", f"reachable, migration {dbs.get('revision') or '?'}")
        )
    db = storage.get("database") or {}
    if db.get("reachable") and db.get("max_connections") and db.get("connections") is not None:
        ratio = db["connections"] / db["max_connections"]
        if ratio > 0.8:
            checks.append(
                _check(
                    "db_connections",
                    "warn",
                    "Database connections",
                    f"{db['connections']} of {db['max_connections']} in use",
                )
            )
    if db.get("longest_query_s") and db["longest_query_s"] > 300:
        checks.append(
            _check(
                "db_long_query",
                "warn",
                "Long query",
                f"a query has run for {_ago(db['longest_query_s'])}",
            )
        )

    # buckets
    for b in storage.get("buckets") or []:
        label = {"vault": "Vault bucket", "audio": "Audio bucket", "backup": "Backup bucket"}.get(
            b["role"], b["role"]
        )
        if not b.get("reachable"):
            checks.append(
                _check(
                    f"s3_{b['role']}",
                    "fail",
                    label,
                    f"{b['bucket']}: {b.get('error') or 'unreachable'}",
                )
            )
        elif b.get("asymmetric_keys"):
            checks.append(
                _check(
                    f"s3_{b['role']}",
                    "fail",
                    label,
                    "Sync Engine asymmetric storage keys found; turn off asymmetric storage on every device",
                )
            )
        else:
            checks.append(
                _check(
                    f"s3_{b['role']}",
                    "ok",
                    label,
                    f"{b['bucket']}: {b.get('objects', 0)} objects, {_fmt_bytes(b.get('bytes') or 0)}"
                    + (f", {b['latency_ms']} ms" if b.get("latency_ms") is not None else ""),
                )
            )

    # disks (live, cheap)
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415
    from pawn_server.core.backup.run import backup_dir, existing_ancestor, last_ok  # noqa: PLC0415

    last = None
    try:
        last = last_ok(cfg)
    except Exception as exc:  # noqa: BLE001
        logger.debug("last backup lookup failed: %s", exc)
    by_dev: dict[int, dict[str, Any]] = {}
    for label, path in [("State dir", state_dir_of(cfg)), ("Backups", backup_dir(cfg))]:
        anchor = existing_ancestor(path)
        try:
            dev = anchor.stat().st_dev
            usage = shutil.disk_usage(anchor)
        except OSError:
            continue
        row = by_dev.setdefault(dev, {"labels": [], "anchor": anchor, "usage": usage})
        row["labels"].append(label)
    for row in by_dev.values():
        usage = row["usage"]
        if not usage.total:
            continue
        ratio = usage.free / usage.total
        level = "fail" if ratio < DISK_FAIL else "warn" if ratio < DISK_WARN else "ok"
        msg = f"{_fmt_bytes(usage.free)} free of {_fmt_bytes(usage.total)} ({ratio:.0%}) at {row['anchor']}"
        if (
            "Backups" in row["labels"]
            and last
            and last.get("size_bytes")
            and usage.free < last["size_bytes"] * 1.2
        ):
            level = "fail" if level == "fail" else "warn"
            msg += f"; the next backup (~{_fmt_bytes(last['size_bytes'])}) may not fit"
        first = row["labels"][0]
        title = f"Disk ({' + '.join(row['labels'])})"
        checks.append(_check(f"disk_{first.lower().replace(' ', '_')}", level, title, msg))

    # queues
    if queues_error:
        checks.append(_check("queues", "warn", "Queues", queues_error))
    for q in queues or []:
        if q.get("dead_letters"):
            checks.append(
                _check(
                    f"queue_{q['name']}",
                    "warn",
                    f"Queue {q['name']}",
                    f"{q['dead_letters']} dead letters",
                )
            )
        if q.get("paused"):
            checks.append(
                _check(f"queue_{q['name']}_paused", "warn", f"Queue {q['name']}", "paused")
            )

    # workers (this process only)
    for name, beat in worker_status.snapshot().items():
        if not beat.get("running"):
            continue
        if beat.get("error"):
            checks.append(
                _check(
                    f"worker_{name}", "warn", f"Worker {name}", str(beat["error"])[:200], "activity"
                )
            )
            continue
        interval = beat.get("poll_interval_seconds") or beat.get("interval_seconds")
        last_tick = _parse(beat.get("last_tick_at")) or _parse(beat.get("started_at"))
        if interval and last_tick is not None:
            age = (now - last_tick).total_seconds()
            if age > max(10 * float(interval), 300):
                checks.append(
                    _check(
                        f"worker_{name}",
                        "warn",
                        f"Worker {name}",
                        f"no tick for {_ago(age)}",
                        "activity",
                    )
                )

    # backups
    max_age = float(cfg.backup.max_age_hours or 36) * 3600
    if last is None:
        checks.append(
            _check(
                "backup",
                "warn",
                "Backups",
                "no backup yet: run pawn-server backup run, or Back up now"
                + ("" if cfg.backup.enabled else " (scheduled backups are off)"),
                "backups",
            )
        )
    else:
        at = _parse(last.get("at"))
        age = (now - at).total_seconds() if at else None
        if age is not None and age > max_age:
            checks.append(
                _check(
                    "backup", "warn", "Backups", f"last good backup is {_ago(age)} old", "backups"
                )
            )
        else:
            checks.append(
                _check(
                    "backup",
                    "ok" if cfg.backup.enabled else "warn",
                    "Backups",
                    (f"last good backup {_ago(age)} ago" if age is not None else "a backup exists")
                    + ("" if cfg.backup.enabled else "; scheduled backups are off"),
                    "backups",
                )
            )
    try:
        from pawn_server.core.backup.run import list_runs  # noqa: PLC0415

        runs = list_runs(cfg, limit=1)
        if runs and runs[0]["status"] == "failed":
            checks.append(
                _check(
                    "backup_failed",
                    "fail",
                    "Last backup failed",
                    (runs[0]["error"] or "")[:200],
                    "backups",
                )
            )
    except Exception:  # noqa: BLE001
        pass
    order = {"fail": 0, "warn": 1, "ok": 2}
    checks.sort(key=lambda c: order.get(c["level"], 3))
    return checks


def storage_payload(
    cfg: Any,
    *,
    refresh: bool = False,
    queues: Optional[list[dict[str, Any]]] = None,
    queues_error: Optional[str] = None,
) -> dict[str, Any]:
    from pawn_server.core.settings_api import _db_status  # noqa: PLC0415

    storage = cached_storage(cfg, refresh=refresh)
    db_status = _db_status(cfg)
    storage["database"] = {**(storage.get("database") or {}), "migration": db_status}
    storage["health"] = health_checks(
        cfg, storage, db_status=db_status, queues=queues, queues_error=queues_error
    )
    storage["queues"] = queues or []
    levels = [c["level"] for c in storage["health"]]
    storage["overall"] = "fail" if "fail" in levels else "warn" if "warn" in levels else "ok"
    return storage
