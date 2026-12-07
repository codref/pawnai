"""Tar archive writer/reader for Pawn backups (docs/BACKUP.md).

An archive is a plain (uncompressed) tar: the database dump is compressed by
pg_dump / gzip and audio is already compressed, so a second pass only costs
CPU. Every member is staged in full before it is appended (a spooled temp file
for streams of unknown or remote origin), so a failed download or a file that
changes while it is read never leaves a truncated member behind.

``manifest.json`` is written last and lists each member's size and sha256.
The archive is written as ``<name>.partial`` and renamed only once the
manifest is in, so a ``pawn-backup-*.tar`` on disk is always complete. A
sidecar ``<name>.json`` holds the same manifest for quick listing.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import IO, Any, Callable, Iterator, Optional

MANIFEST = "manifest.json"
FORMAT_VERSION = 1
CHUNK = 1024 * 1024
SPOOL_MAX = 64 * 1024 * 1024


class ArchiveError(Exception):
    """A backup archive is malformed or could not be written."""


def safe_member_name(name: str) -> str:
    """Normalise *name* for the archive; refuse absolute paths and ``..``."""
    clean = name.replace("\\", "/").lstrip("/")
    parts = [p for p in clean.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ArchiveError(f"unsafe archive member name: {name!r}")
    return "/".join(parts)


def _copy_hashing(src: IO[bytes], dst: IO[bytes]) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = src.read(CHUNK)
        if not chunk:
            break
        digest.update(chunk)
        dst.write(chunk)
        size += len(chunk)
    return size, digest.hexdigest()


class ArchiveWriter:
    """Append staged members to ``<final>.partial``; :meth:`finish` renames it."""

    def __init__(self, final_path: Path) -> None:
        self.final_path = Path(final_path)
        self.partial_path = self.final_path.with_name(self.final_path.name + ".partial")
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self._tar: Optional[tarfile.TarFile] = tarfile.open(self.partial_path, "w")
        self.members: dict[str, dict[str, Any]] = {}
        self.bytes_written = 0
        self.on_member: Optional[Callable[[str, int], None]] = None

    # ── staging ──
    def _append(self, name: str, staged: IO[bytes], size: int, sha: str, mtime: float) -> None:
        if self._tar is None:
            raise ArchiveError("archive is closed")
        name = safe_member_name(name)
        if name == MANIFEST or name in self.members:
            raise ArchiveError(f"duplicate archive member: {name}")
        info = tarfile.TarInfo(name)
        info.size = size
        info.mtime = int(mtime or time.time())
        info.mode = 0o600
        staged.seek(0)
        self._tar.addfile(info, staged)
        self.members[name] = {"size": size, "sha256": sha}
        self.bytes_written += size
        if self.on_member is not None:
            self.on_member(name, size)

    def add_stream(self, name: str, src: IO[bytes], *, mtime: Optional[float] = None) -> int:
        """Stage *src* (any size) in a spooled temp file, then append it."""
        with tempfile.SpooledTemporaryFile(
            max_size=SPOOL_MAX, dir=str(self.final_path.parent)
        ) as staged:
            size, sha = _copy_hashing(src, staged)
            self._append(name, staged, size, sha, mtime or time.time())
        return size

    def add_bytes(self, name: str, data: bytes, *, mtime: Optional[float] = None) -> int:
        return self.add_stream(name, io.BytesIO(data), mtime=mtime)

    def add_file(self, name: str, path: Path) -> int:
        """Snapshot *path* first so a file that changes mid-read stays consistent."""
        path = Path(path)
        mtime = path.stat().st_mtime
        with open(path, "rb") as fh:
            return self.add_stream(name, fh, mtime=mtime)

    # ── end ──
    def finish(self, manifest: dict[str, Any]) -> Path:
        if self._tar is None:
            raise ArchiveError("archive is closed")
        body = dict(manifest)
        body["format"] = FORMAT_VERSION
        body["members"] = self.members
        data = json.dumps(body, indent=2, sort_keys=True, default=str).encode("utf-8")
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(data)
        info.mtime = int(time.time())
        info.mode = 0o600
        self._tar.addfile(info, io.BytesIO(data))
        self._tar.close()
        self._tar = None
        os.chmod(self.partial_path, 0o600)
        os.replace(self.partial_path, self.final_path)
        sidecar_path(self.final_path).write_bytes(data)
        return self.final_path

    def abort(self) -> None:
        if self._tar is not None:
            try:
                self._tar.close()
            except Exception:  # noqa: BLE001 - already failing
                pass
            self._tar = None
        try:
            self.partial_path.unlink()
        except FileNotFoundError:
            pass


def sidecar_path(archive: Path) -> Path:
    return Path(archive).with_name(Path(archive).name + ".json")


# ── reading ───────────────────────────────────────────────────────────────────


def read_manifest(archive: Path) -> dict[str, Any]:
    """The archive's manifest (sidecar when present and readable, else the tar)."""
    side = sidecar_path(archive)
    if side.is_file():
        try:
            return json.loads(side.read_text("utf-8"))
        except (OSError, ValueError):
            pass
    with tarfile.open(archive, "r:") as tar:
        try:
            fh = tar.extractfile(MANIFEST)
        except KeyError as exc:
            raise ArchiveError(f"{archive}: no {MANIFEST}") from exc
        if fh is None:
            raise ArchiveError(f"{archive}: {MANIFEST} is not a file")
        return json.loads(fh.read().decode("utf-8"))


def iter_members(
    tar: tarfile.TarFile, prefix: str = ""
) -> Iterator[tuple[tarfile.TarInfo, IO[bytes]]]:
    """Regular-file members under *prefix* with their readers (manifest skipped)."""
    for info in tar:
        if not info.isfile() or info.name == MANIFEST:
            continue
        if prefix and not info.name.startswith(prefix):
            continue
        name = safe_member_name(info.name)
        if name != info.name:
            raise ArchiveError(f"unsafe archive member name: {info.name!r}")
        fh = tar.extractfile(info)
        if fh is not None:
            yield info, fh


def verify_archive(archive: Path) -> dict[str, Any]:
    """Re-hash every member against the manifest inside the tar."""
    archive = Path(archive)
    errors: list[str] = []
    seen: set[str] = set()
    with tarfile.open(archive, "r:") as tar:
        try:
            fh = tar.extractfile(MANIFEST)
            manifest = json.loads(fh.read().decode("utf-8")) if fh else {}
        except KeyError:
            return {"ok": False, "errors": [f"no {MANIFEST} (incomplete archive)"], "members": 0}
        expected: dict[str, dict[str, Any]] = manifest.get("members") or {}
        for info, reader in iter_members(tar):
            seen.add(info.name)
            want = expected.get(info.name)
            if want is None:
                errors.append(f"unexpected member {info.name}")
                continue
            size, sha = _copy_hashing(reader, _Null())
            if size != want.get("size") or sha != want.get("sha256"):
                errors.append(f"checksum mismatch: {info.name}")
            if info.name == "db/pawn.dump":
                tar_fh = tar.extractfile(info)
                if tar_fh is not None and tar_fh.read(5) != b"PGDMP":
                    errors.append("db/pawn.dump is not a pg_dump custom-format file")
        for name in expected:
            if name not in seen:
                errors.append(f"missing member {name}")
    return {
        "ok": not errors,
        "errors": errors,
        "members": len(seen),
        "bytes": sum(int(m.get("size") or 0) for m in expected.values()),
        "manifest": {k: v for k, v in manifest.items() if k != "members"},
    }


class _Null(io.RawIOBase):
    def write(self, b: Any) -> int:  # type: ignore[override]
        return len(b)


def copy_member_to(reader: IO[bytes], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        shutil.copyfileobj(reader, out, CHUNK)
