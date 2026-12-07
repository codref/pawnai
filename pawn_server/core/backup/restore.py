"""Restore a Pawn backup archive (CLI only; docs/BACKUP.md#restore).

Safety rails:

- ``confirm`` must be true.
- The database must be empty (no rows outside ``alembic_version``) unless
  ``force``; with ``force`` a pg_dump archive is restored with ``--clean`` and
  a COPY archive truncates each table first.
- A running ``pawn-server serve`` on the configured API port is refused unless
  ``force`` (it would write while the restore runs).
- Local trees are moved aside to ``<dir>.pre-restore-<ts>`` before extraction;
  secrets and TLS files go to ``{state_dir}/restored/`` and never overwrite
  the live ``pawnai.yaml``.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import socket
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from pawn_server.core.backup import archive as arc
from pawn_server.core.backup import pg, sources

logger = logging.getLogger(__name__)

PARTS = ("db", "vault", "audio", "state", "matrix_store", "files")


class RestoreError(Exception):
    """A restore was refused or failed."""


def _serve_running(cfg: Any) -> bool:
    port = int(getattr(cfg, "api_port", 0) or 0)
    if not port:
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def _move_aside(root: Path, keep: set[Path], stamp: str) -> Optional[Path]:
    """Move *root*'s children (except *keep*) into ``<root>.pre-restore-<stamp>``."""
    if not root.exists() or not any(root.iterdir()):
        return None
    aside = root.with_name(f"{root.name}.pre-restore-{stamp}")
    aside.mkdir(parents=True, exist_ok=True)
    for child in root.iterdir():
        if child.resolve() in keep:
            continue
        shutil.move(str(child), str(aside / child.name))
    return aside


def _extract_prefix(tar: tarfile.TarFile, prefix: str, dest: Path) -> int:
    count = 0
    dest = dest.resolve()
    for info, reader in arc.iter_members(tar, prefix):
        rel = info.name[len(prefix) :]
        target = (dest / rel).resolve()
        if dest not in target.parents:
            raise RestoreError(f"refusing to write outside {dest}: {info.name}")
        arc.copy_member_to(reader, target)
        count += 1
    return count


def _restore_bucket(
    tar: tarfile.TarFile,
    section: str,
    client: Any,
    bucket: str,
    prefix: str,
    *,
    overwrite: bool,
    progress: Optional[Callable[[str, dict[str, Any]], None]],
) -> dict[str, int]:
    root = f"s3/{section}/"
    p = (prefix or "").strip("/")
    p = f"{p}/" if p else ""
    put = skipped = 0
    for info, reader in arc.iter_members(tar, root):
        key = p + info.name[len(root) :]
        if not overwrite:
            try:
                head = client.head_object(Bucket=bucket, Key=key)
                if int(head.get("ContentLength") or -1) == info.size:
                    skipped += 1
                    continue
            except Exception:  # noqa: BLE001 - missing object → upload
                pass
        client.upload_fileobj(reader, bucket, key)
        put += 1
        if progress is not None and put % 50 == 0:
            progress(section, {"objects": put})
    return {"put": put, "skipped": skipped}


def restore_archive(
    cfg: Any,
    path: Path,
    *,
    confirm: bool,
    only: Optional[list[str]] = None,
    force: bool = False,
    overwrite_objects: bool = False,
    to_vault_bucket: Optional[str] = None,
    to_audio_bucket: Optional[str] = None,
    progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    if not confirm:
        raise RestoreError("restore needs --confirm")
    path = Path(path)
    if not path.is_file():
        raise RestoreError(f"no such archive: {path}")
    parts = set(only or PARTS)
    unknown = parts - set(PARTS)
    if unknown:
        raise RestoreError(f"unknown part(s): {', '.join(sorted(unknown))}; use {', '.join(PARTS)}")
    if _serve_running(cfg) and not force:
        raise RestoreError(
            "pawn-server serve looks like it is running (API port answers); stop it first "
            "or pass --force"
        )
    check = arc.verify_archive(path)
    if not check["ok"]:
        raise RestoreError("archive failed verification: " + "; ".join(check["errors"][:5]))
    manifest = arc.read_manifest(path)
    sections = manifest.get("sections") or {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result: dict[str, Any] = {"archive": str(path), "created_at": manifest.get("created_at")}

    def note(name: str, info: dict[str, Any]) -> None:
        if progress is not None:
            progress(name, info)

    with tarfile.open(path, "r:") as tar:
        # ── database ──
        if "db" in parts and "db" in sections:
            note("db", {})
            busy = pg.non_empty_tables(cfg.db_dsn)
            if busy and not force:
                raise RestoreError(
                    f"the database already holds data ({', '.join(busy[:5])}"
                    f"{'…' if len(busy) > 5 else ''}); restore into an empty database or pass --force"
                )
            if sections["db"].get("method") == "copy":
                meta_fh = tar.extractfile(f"{pg.COPY_DIR}/meta.json")
                meta = json.loads(meta_fh.read()) if meta_fh else {}
                if meta.get("revision"):
                    pg.alembic_upgrade(meta["revision"])
                readers: dict[str, Any] = {}
                for info, reader in arc.iter_members(tar, pg.COPY_DIR + "/"):
                    if info.name.endswith(".csv.gz"):
                        name = info.name[len(pg.COPY_DIR) + 1 : -len(".csv.gz")]
                        readers[name] = io.BytesIO(reader.read())
                loaded = pg.restore_copy(cfg.db_dsn, readers, meta, truncate=bool(busy))
                result["db"] = {
                    "method": "copy",
                    "tables": loaded,
                    "revision": meta.get("revision"),
                }
            else:
                fh = tar.extractfile(pg.DUMP_MEMBER)
                if fh is None:
                    raise RestoreError("archive has no database dump")
                tool = pg.restore_dump(cfg.db_dsn, cfg.backup.pg_dump, fh)
                result["db"] = {"method": "pg_restore", "tool": tool}

        # ── buckets ──
        for section, override in (("vault", to_vault_bucket), ("audio", to_audio_bucket)):
            if section not in parts or section not in sections:
                continue
            conf = cfg.vault.s3 if section == "vault" else getattr(cfg, "s3", None)
            if conf is None or not (override or conf.bucket):
                result[section] = {"skipped": "no bucket configured"}
                continue
            bucket = override or conf.bucket
            note(section, {"bucket": bucket})
            result[section] = _restore_bucket(
                tar,
                section,
                sources.s3_client(conf),
                bucket,
                conf.prefix or "",
                overwrite=overwrite_objects,
                progress=progress,
            )
            result[section]["bucket"] = bucket

        # ── local trees ──
        if "state" in parts and "state" in sections:
            note("state", {})
            from pawn_server.core.backup.run import backup_dir  # noqa: PLC0415

            sdir = sources.state_dir(cfg)
            keep = {backup_dir(cfg).resolve(), path.resolve().parent}
            aside = _move_aside(sdir, keep, stamp) if sdir.exists() else None
            sdir.mkdir(parents=True, exist_ok=True)
            result["state"] = {
                "files": _extract_prefix(tar, "state/", sdir),
                "moved_aside": str(aside) if aside else None,
            }
        if "matrix_store" in parts and "matrix_store" in sections:
            store = Path(cfg.matrix_bot.store_path).expanduser()
            store = store if store.is_absolute() else (Path.cwd() / store)
            aside = _move_aside(store, set(), stamp) if store.exists() else None
            store.mkdir(parents=True, exist_ok=True)
            result["matrix_store"] = {
                "files": _extract_prefix(tar, "local/matrix_store/", store),
                "moved_aside": str(aside) if aside else None,
            }
        if "files" in parts and "files" in sections:
            dest = sources.state_dir(cfg) / "restored"
            n = _extract_prefix(tar, "local/certs/", dest / "certs")
            n += _extract_prefix(tar, "local/config/", dest / "config")
            result["files"] = {"files": n, "dir": str(dest)}
    return result
