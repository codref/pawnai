"""What goes into a backup besides the database: S3 buckets and local state.

Archive layout (docs/BACKUP.md#layout)::

    s3/vault/<key relative to vault.s3.prefix>
    s3/audio/<key relative to s3.prefix>
    state/<path relative to agent.sallm.state_dir>
    local/matrix_store/<path>
    local/certs/<file>
    local/config/<file>          (only with include.secrets)
"""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

SQLITE_MAGIC = b"SQLite format 3\x00"
SQLITE_SIDE_SUFFIXES = ("-wal", "-shm", "-journal")
# state_dir children never archived (re-created, caches, our own output).
STATE_SKIP = {"diagnostics", "__pycache__"}


# ── S3 ────────────────────────────────────────────────────────────────────────


def s3_client(conf: Any) -> Any:
    """boto3 client from a config object/dict with endpoint/keys/region/path_style."""
    import boto3  # noqa: PLC0415
    from botocore.config import Config as BotoConfig  # noqa: PLC0415

    get = conf.get if isinstance(conf, dict) else (lambda k, d=None: getattr(conf, k, d))
    kwargs: dict[str, Any] = {}
    if get("access_key") and get("secret_key"):
        kwargs["aws_access_key_id"] = get("access_key")
        kwargs["aws_secret_access_key"] = get("secret_key")
    if get("region"):
        kwargs["region_name"] = get("region")
    session = boto3.session.Session(**kwargs)
    return session.client(
        "s3",
        endpoint_url=get("endpoint_url") or None,
        verify=get("verify_ssl", True),
        config=BotoConfig(
            s3={"addressing_style": "path" if get("path_style", True) else "virtual"},
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


@dataclass
class BucketSource:
    """One S3 bucket section of an archive."""

    section: str  # vault | audio
    bucket: str
    prefix: str
    client: Any
    exclude_prefixes: tuple[str, ...] = ()

    @property
    def arcroot(self) -> str:
        return f"s3/{self.section}"

    def full_prefix(self) -> str:
        p = (self.prefix or "").strip("/")
        return f"{p}/" if p else ""


def bucket_sources(cfg: Any) -> list[BucketSource]:
    """Configured buckets (vault, audio) with queue topics in them excluded."""
    out: list[BucketSource] = []
    include = cfg.backup.include
    vault = cfg.vault.s3
    if include.vault and vault.bucket:
        vault_excludes: tuple[str, ...] = ()
        if not getattr(include, "podcast_audio", False):
            # Podcast episodes are large and the feed can give them again.
            try:
                from pawn_server.core.library import library_dir  # noqa: PLC0415

                vault_excludes = (library_dir(cfg).strip("/") + "/podcasts/",)
            except Exception:  # noqa: BLE001 - no library config
                pass
        out.append(
            BucketSource(
                "vault", vault.bucket, vault.prefix or "", s3_client(vault), vault_excludes
            )
        )
    audio = getattr(cfg, "s3", None)
    if include.audio and audio is not None and audio.bucket:
        if not (vault.bucket == audio.bucket and (vault.prefix or "") == (audio.prefix or "")):
            excludes: list[str] = []
            try:
                from pawn_server.core.queue_admin import discover_queue_targets  # noqa: PLC0415

                for target in discover_queue_targets(cfg):
                    if target.bucket_name == audio.bucket:
                        excludes.append(target.topic.strip("/") + "/")
            except Exception:  # noqa: BLE001 - no queues configured
                pass
            out.append(
                BucketSource(
                    "audio", audio.bucket, audio.prefix or "", s3_client(audio), tuple(excludes)
                )
            )
    return out


def iter_objects(src: BucketSource) -> Iterator[dict[str, Any]]:
    """Objects under the source prefix (directory markers and queue topics skipped)."""
    prefix = src.full_prefix()
    paginator = src.client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=src.bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(prefix) :]
            if any(rel.startswith(ex) for ex in src.exclude_prefixes):
                continue
            yield {
                "key": key,
                "rel": rel,
                "size": int(obj.get("Size") or 0),
                "mtime": obj.get("LastModified"),
            }


def add_bucket(
    writer: Any,
    src: BucketSource,
    *,
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
    attempts: int = 3,
) -> tuple[dict[str, Any], list[str]]:
    """Copy every object of *src* into the archive under ``s3/<section>/``."""
    warnings: list[str] = []
    count = 0
    total = 0
    for obj in iter_objects(src):
        mtime = obj["mtime"].timestamp() if obj["mtime"] is not None else None
        for attempt in range(1, attempts + 1):
            try:
                body = src.client.get_object(Bucket=src.bucket, Key=obj["key"])["Body"]
                try:
                    total += writer.add_stream(f"{src.arcroot}/{obj['rel']}", body, mtime=mtime)
                finally:
                    body.close()
                count += 1
                break
            except Exception as exc:  # noqa: BLE001 - retried, then reported
                if attempt == attempts or "duplicate archive member" in str(exc):
                    warnings.append(f"{src.section}: skipped {obj['key']}: {exc}")
                    break
                time.sleep(attempt)
        if progress is not None and count % 50 == 0:
            progress({"objects": count, "bytes": total})
    section = {
        "bucket": src.bucket,
        "prefix": src.prefix,
        "objects": count,
        "bytes": total,
        "excluded_prefixes": list(src.exclude_prefixes),
    }
    return section, warnings


def bucket_inventory(src: BucketSource) -> dict[str, Any]:
    count = 0
    total = 0
    for obj in iter_objects(src):
        count += 1
        total += obj["size"]
    return {"bucket": src.bucket, "prefix": src.prefix, "objects": count, "bytes": total}


# ── local files ───────────────────────────────────────────────────────────────


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def is_sqlite(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(16) == SQLITE_MAGIC
    except OSError:
        return False


def _snapshot_sqlite(path: Path, tmpdir: Path) -> Path:
    """Consistent copy through SQLite's online backup API (WAL content included)."""
    dest = Path(tempfile.mkstemp(dir=str(tmpdir), suffix=".sqlite")[1])
    src = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return dest


def walk_files(root: Path, *, skip_dirs: set[Path]) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if (here / d).resolve() not in skip_dirs and not (here == root and d in STATE_SKIP)
        )
        for name in sorted(filenames):
            path = here / name
            if path.is_symlink() or not path.is_file():
                continue
            if name.endswith(".partial"):
                continue
            yield path


def add_tree(
    writer: Any,
    root: Path,
    arcroot: str,
    *,
    skip_dirs: set[Path],
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[dict[str, Any], list[str]]:
    """Archive the files under *root*; SQLite databases go through the backup API."""
    warnings: list[str] = []
    files = 0
    total = 0
    sqlite_dbs: set[Path] = set()
    paths = list(walk_files(root, skip_dirs=skip_dirs))
    for path in paths:
        if is_sqlite(path):
            sqlite_dbs.add(path)
    tmpdir = Path(writer.final_path.parent)
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if any(
            str(path).endswith(sfx) and Path(str(path)[: -len(sfx)]) in sqlite_dbs
            for sfx in SQLITE_SIDE_SUFFIXES
        ):
            continue  # folded into the online backup of the main file
        try:
            if path in sqlite_dbs:
                snap = _snapshot_sqlite(path, tmpdir)
                try:
                    total += writer.add_file(f"{arcroot}/{rel}", snap)
                finally:
                    snap.unlink(missing_ok=True)
            else:
                total += writer.add_file(f"{arcroot}/{rel}", path)
            files += 1
        except Exception as exc:  # noqa: BLE001 - one unreadable file is not fatal
            warnings.append(f"{arcroot}: skipped {rel}: {exc}")
        if progress is not None and files % 100 == 0:
            progress({"files": files, "bytes": total})
    section = {"path": str(root), "files": files, "bytes": total, "sqlite": len(sqlite_dbs)}
    return section, warnings


def state_dir(cfg: Any) -> Path:
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

    return state_dir_of(cfg)


def local_sources(cfg: Any, backup_dir: Path) -> list[tuple[str, Path, set[Path]]]:
    """(section, root, skip_dirs) for every local tree to archive."""
    include = cfg.backup.include
    out: list[tuple[str, Path, set[Path]]] = []
    sdir = state_dir(cfg)
    if include.state and sdir.is_dir():
        skip = {backup_dir.resolve()}
        browser_dir = _resolve(cfg.browse.server.dir) if cfg.browse.server.dir else sdir / "browser"
        if not include.browser:
            skip.add(browser_dir.resolve())
            # The Tor profile (docs/BROWSE.md#tor); a custom dir lies outside.
            tor_dir = str(getattr(getattr(cfg.browse, "tor", None), "dir", "") or "")
            skip.add((_resolve(tor_dir) if tor_dir else sdir / "browser-tor").resolve())
        out.append(("state", sdir, skip))
    elif include.browser and cfg.browse.server.dir:
        bdir = _resolve(cfg.browse.server.dir)
        if bdir.is_dir():
            out.append(("browser", bdir, set()))
    store = _resolve(cfg.matrix_bot.store_path) if cfg.matrix_bot.store_path else None
    if include.matrix_store and store is not None and store.is_dir():
        out.append(("matrix_store", store, set()))
    return out


def single_files(cfg: Any) -> list[tuple[str, Path]]:
    """(archive name, path) for TLS files and, with include.secrets, the config file."""
    out: list[tuple[str, Path]] = []
    for value in (cfg.api.ssl_certfile, cfg.api.ssl_keyfile):
        if value:
            p = _resolve(value)
            if p.is_file():
                out.append((f"local/certs/{p.name}", p))
    if cfg.backup.include.secrets:
        from pawn_agent.utils.config import loaded_config_file  # noqa: PLC0415

        loaded = loaded_config_file()
        if loaded and Path(loaded).is_file():
            out.append((f"local/config/{Path(loaded).name}", Path(loaded)))
    return out


def tree_size(root: Path, skip_dirs: Optional[set[Path]] = None) -> tuple[int, int]:
    """(files, bytes) under *root*, ignoring *skip_dirs*."""
    files = 0
    total = 0
    for path in walk_files(root, skip_dirs=skip_dirs or set()):
        try:
            total += path.stat().st_size
            files += 1
        except OSError:
            pass
    return files, total
