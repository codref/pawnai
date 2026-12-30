"""Extract a zip archive into a vault folder (docs/PORTAL.md#zip-archives).

The archive is untrusted input: entry names never leave the target folder, the
declared sizes are checked before anything is read (``zipfile`` stops reading an
entry at its declared size), and every write goes through the vault guards.
"""

from __future__ import annotations

import contextvars
import mimetypes
import re
import stat
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, BinaryIO, Optional

from pawn_core.vault import (
    VaultError,
    VaultStore,
    normalize_vault_key,
)

_WORKERS = 8
#: Clutter that archivers add; dropped without a mention in the result.
_JUNK = {"__macosx", ".ds_store", "thumbs.db", "desktop.ini"}
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class UnzipError(Exception):
    """The archive cannot be extracted; nothing was written."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def safe_path(name: str) -> tuple[Optional[str], str]:
    """``(relative path, "")`` or ``(None, why it is skipped)`` ("" = junk)."""
    parts = [p.strip() for p in _CONTROL_RE.sub("", name).replace("\\", "/").split("/")]
    parts = [p for p in parts if p]
    if not parts or any(p.lower() in _JUNK for p in parts):
        return None, ""
    if name.startswith(("/", "\\")) or ".." in parts or re.match(r"^[A-Za-z]:", parts[0]):
        return None, "unsafe path"
    if any(p.startswith(".") for p in parts):
        return None, "hidden file"
    return "/".join(parts), ""


def _entry_path(info: zipfile.ZipInfo) -> tuple[Optional[str], str]:
    path, reason = safe_path(info.filename)
    if path and stat.S_ISLNK(info.external_attr >> 16):
        return None, "symbolic link"
    return path, reason


def _free_folder(folder: str, keys: set[str]) -> str:
    """*folder*, or ``folder-2``, ``folder-3``… when something is already there."""
    candidate, n = folder, 1
    while candidate in keys or any(k.startswith(candidate + "/") for k in keys):
        n += 1
        candidate = f"{folder}-{n}"
    return candidate


def extract(
    store: VaultStore,
    source: BinaryIO,
    folder: str,
    *,
    fresh: bool = False,
    overwrite: bool = False,
    max_files: int = 2000,
    max_bytes: int = 500 * 1024 * 1024,
) -> dict[str, Any]:
    """Write the files of the zip *source* under *folder*.

    With *fresh* a numbered folder is used when *folder* is taken; otherwise
    existing files raise a 409 unless *overwrite*. Returns ``folder``, ``files``
    (keys written) and ``skipped`` (``{name, reason}``).
    """
    folder = normalize_vault_key(folder).rstrip("/")
    if not folder or any(p in ("", ".", "..") for p in folder.split("/")):
        raise UnzipError("a target folder is required")
    store.assert_tree(folder, "extractions")
    try:
        archive = zipfile.ZipFile(source)
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise UnzipError("not a valid zip archive") from exc

    with archive:
        entries: dict[str, zipfile.ZipInfo] = {}
        skipped: list[dict[str, str]] = []
        for info in archive.infolist():
            if info.is_dir():
                continue
            path, reason = _entry_path(info)
            if path:
                entries[path] = info
            elif reason:
                skipped.append({"name": info.filename, "reason": reason})
        if not entries:
            raise UnzipError("the archive has no files to extract")
        if any(info.flag_bits & 0x1 for info in entries.values()):
            raise UnzipError("the archive is password-protected")
        if len(entries) > max_files:
            raise UnzipError(f"the archive has {len(entries)} files (limit {max_files})", 413)
        if sum(info.file_size for info in entries.values()) > max_bytes:
            raise UnzipError(f"the archive unpacks to more than {max_bytes // 1024**2} MB", 413)

        # "trip.zip" holding one folder "trip/" should not become trip/trip/.
        top = folder.rsplit("/", 1)[-1] + "/"
        if all(p.startswith(top) for p in entries):
            entries = {p[len(top) :]: info for p, info in entries.items()}

        if fresh:
            parent = folder.rpartition("/")[0]
            folder = _free_folder(folder, {s.key for s in store.list_meta(parent)})
        elif not overwrite:
            existing = {s.key for s in store.list_meta(folder)}
            clash = [p for p in entries if f"{folder}/{p}" in existing]
            if clash:
                raise UnzipError(f"{len(clash)} file(s) already exist in {folder}/", 409)

        def _one(item: tuple[str, zipfile.ZipInfo]) -> tuple[str, str]:
            path, info = item
            key = f"{folder}/{path}"
            try:
                data = archive.read(info)
            except (zipfile.BadZipFile, zlib.error, EOFError, OSError):
                return key, "damaged"
            except (NotImplementedError, RuntimeError):
                return key, "unsupported compression"
            media = mimetypes.guess_type(path)[0] or "application/octet-stream"
            if path.lower().endswith(".md"):
                media = "text/markdown; charset=utf-8"
            try:
                store.write_bytes(key, data, content_type=media)
            except VaultError as exc:
                return key, str(exc)
            return key, ""

        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            # Threads start with an empty context: carry the caller's write scope.
            jobs = [
                pool.submit(contextvars.copy_context().run, _one, item)
                for item in sorted(entries.items())
            ]
            results = [job.result() for job in jobs]

    files = [key for key, error in results if not error]
    skipped += [{"name": key, "reason": error} for key, error in results if error]
    if not files:
        raise UnzipError(f"nothing could be extracted: {skipped[-1]['reason']}")
    return {"folder": folder, "files": files, "skipped": skipped}
