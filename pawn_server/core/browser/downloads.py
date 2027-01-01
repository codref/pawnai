"""Files the user downloads in the portal's Browser tab (docs/BROWSE.md#downloads).

A download first lands in a holding folder, ``{browser dir}/downloads/``, as
``{guid}`` with ``{guid}.json`` next to it. Nothing goes to the vault or the
Library until the user says so; what nobody claims is deleted after a day.

Only the live view turns downloads on, for the user's own tabs. Everywhere
else Chromium refuses them (:func:`refuse_by_default`), so a page Pawn reads
cannot put a file on the server.

A download is hostile until proven otherwise: its name is rebuilt, its type is
read from its first bytes and never from the name, and it is not opened beyond
that. Metadata of a book is read in a short-lived process with limits
(:mod:`.book_meta`). There is **no virus scan**, and the portal says so.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import mimetypes
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from pawn_core.onion import host_of
from pawn_server.core.browser.paths import PROFILES, TOR, BrowserPaths

logger = logging.getLogger(__name__)

RUNNING, READY, FAILED = "running", "ready", "failed"
#: Chromium names the file by the download's guid.
_ID = re.compile(r"^[0-9a-fA-F-]{8,64}$")
MAX_RUNNING = 5
MAX_HELD = 50
#: A running download nobody reported on for this long lost its browser.
STALE_S = 180.0
META_TIMEOUT_S = 20.0


class DownloadError(RuntimeError):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── Chromium's own default ──────────────────────────────────────────────────


def refuse_by_default(paths: BrowserPaths) -> None:
    """Set Chromium's "block all downloads" preference (call while it is stopped).

    Without it any page can write into the server's ``~/Downloads``. The live
    view's own setting goes over it, for the user's tabs only. Behind Tor,
    WebRTC is also kept from sending anything around the proxy.
    """
    wanted: dict[str, Any] = {"download_restrictions": 3}
    if paths.profile_name == TOR:
        wanted["webrtc"] = {"ip_handling_policy": "disable_non_proxied_udp"}
    path = paths.profile / "Default" / "Preferences"
    try:
        prefs = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not isinstance(prefs, dict):
            return
        new = dict(prefs)
        for key, value in wanted.items():
            old = prefs.get(key)
            merge = isinstance(value, dict) and isinstance(old, dict)
            new[key] = {**old, **value} if merge else value
        if new == prefs:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("Preferences.pawn")
        tmp.write_text(json.dumps(new), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(path)
    except (OSError, ValueError) as exc:
        logger.warning("browser: cannot turn downloads off: %s", exc)


# ── Names and types ─────────────────────────────────────────────────────────

_RESERVED = set('\\/:*?"<>|#^[]')


def clean_name(raw: str, fallback: str = "download") -> str:
    """A plain file name: no folders, no control or direction marks, not hidden."""
    name = re.split(r"[\\/]", str(raw or ""))[-1]
    name = "".join(
        "-" if ch in _RESERVED else ch for ch in name if ch.isprintable() and ch != "\u202e"
    )
    name = re.sub(r"\s+", " ", name).strip(" .-_")
    stem, dot, ext = name.rpartition(".")
    if not dot or not re.match(r"^[A-Za-z0-9]{1,10}$", ext):
        stem, ext = name, ""
    stem = stem.strip(" .-_")[:120] or fallback
    return f"{stem}.{ext.lower()}" if ext else stem


def _is_epub(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("mimetype")
            if info.file_size > 200:
                return False
            return archive.read(info).strip() == b"application/epub+zip"
    except (KeyError, OSError, ValueError, RuntimeError, zipfile.BadZipFile, NotImplementedError):
        return False


def _audio_ext(head: bytes) -> str:
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE6 == 0xE2):
        return "mp3"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "opus" if b"OpusHead" in head[:128] else "ogg"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[4:8] == b"ftyp" and head[8:11] in (b"M4A", b"M4B"):
        return "m4a"
    return ""


_PROGRAMS = (b"MZ", b"\x7fELF", b"#!", b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe")


def sniff(path: Path, name: str) -> dict[str, str]:
    """``{kind, ext, warning}`` from the content; kind is book, audio or file."""
    with open(path, "rb") as handle:
        head = handle.read(1024)
    named = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    kind, ext = "file", named
    if b"%PDF-" in head:
        kind, ext = "book", "pdf"
    elif head[:4] == b"PK\x03\x04" and _is_epub(path):
        kind, ext = "book", "epub"
    elif audio := _audio_ext(head):
        kind, ext = "audio", audio
    warning = ""
    if head.startswith(_PROGRAMS):
        warning = "This is a program. Do not run it unless you trust where it came from."
    elif kind == "file" and named in ("pdf", "epub", "mp3", "flac", "ogg", "opus", "wav", "m4a"):
        warning = f"It is named .{named}, but its content is something else."
    return {"kind": kind, "ext": ext, "warning": warning}


# ── The holding folder ──────────────────────────────────────────────────────


class Holding:
    """The downloads of one browser profile."""

    def __init__(self, cfg: Any, paths: BrowserPaths) -> None:
        self.paths = paths
        self.dir = paths.root / "downloads"
        settings = cfg.browse.downloads
        self.max_bytes = max(1, int(settings.max_mb)) * 1024 * 1024
        self.keep_s = max(0.1, float(settings.keep_hours)) * 3600

    def ready_dir(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dir.chmod(0o700)
        return self.dir

    def file(self, download_id: str) -> Path:
        if not _ID.match(download_id or ""):
            raise DownloadError("no such download", 404)
        return self.dir / download_id

    def _meta(self, download_id: str) -> Path:
        path = self.file(download_id)
        return path.with_name(f"{path.name}.json")

    def _write(self, record: dict[str, Any]) -> dict[str, Any]:
        record["updated"] = time.time()
        path = self._meta(record["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(path)
        return record

    def get(self, download_id: str) -> dict[str, Any]:
        try:
            data: dict[str, Any] = json.loads(self._meta(download_id).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DownloadError("that download is no longer here", 404) from exc
        return data

    def list(self) -> list[dict[str, Any]]:
        """Newest first."""
        found = []
        for path in self.dir.glob("*.json") if self.dir.is_dir() else []:
            with contextlib.suppress(DownloadError):
                record = self.get(path.stem)
                if record["state"] == RUNNING and time.time() - record["updated"] > STALE_S:
                    record = self.fail(record["id"], "The download was interrupted.")
                found.append(record)
        return sorted(found, key=lambda r: r["created"], reverse=True)

    # ── life of a download ───────────────────────────────────────────────
    def refusal(self) -> str:
        """Why no further download may start, or ""."""
        records = self.list()
        if sum(r["state"] == RUNNING for r in records) >= MAX_RUNNING:
            return f"{MAX_RUNNING} downloads are already running."
        if len(records) >= MAX_HELD:
            return f"{MAX_HELD} downloads are waiting: save or discard some first."
        return ""

    def start(self, download_id: str, url: str, name: str) -> dict[str, Any]:
        self.file(download_id)  # checks the id
        self.ready_dir()
        return self._write(
            {
                "id": download_id,
                "profile": self.paths.profile_name,
                "name": clean_name(name),
                # The site only: a private session keeps no list of pages.
                "site": host_of(url) if url.startswith(("http:", "https:")) else "",
                "state": RUNNING,
                "received": 0,
                "size": 0,
                "kind": "file",
                "warning": "",
                "error": "",
                "created": time.time(),
            }
        )

    def progress(self, download_id: str, received: float, total: float) -> dict[str, Any]:
        record = self.get(download_id)
        record.update(received=int(received or 0), size=int(total or 0))
        return self._write(record)

    def too_big(self, received: float, total: float) -> bool:
        return max(float(received or 0), float(total or 0)) > self.max_bytes

    def finish(self, download_id: str) -> dict[str, Any]:
        record = self.get(download_id)
        path = self.file(download_id)
        if not path.is_file() or path.is_symlink():
            return self.fail(download_id, "The file did not arrive.")
        size = path.stat().st_size
        if self.too_big(size, 0):
            return self.fail(download_id, self.limit_text())
        path.chmod(0o600)  # never executable
        record.update(state=READY, received=size, size=size, **sniff(path, record["name"]))
        ext = record.pop("ext")
        if record["kind"] != "file":  # the content decides the extension
            stem = record["name"].rsplit(".", 1)[0] if "." in record["name"] else record["name"]
            record["name"] = f"{stem}.{ext}"
        return self._write(record)

    def limit_text(self) -> str:
        return f"Larger than the limit of {self.max_bytes // (1024 * 1024)} MB."

    def _drop_file(self, download_id: str) -> None:
        path = self.file(download_id)
        for leftover in (path, path.with_name(f"{path.name}.crdownload")):
            leftover.unlink(missing_ok=True)

    def fail(self, download_id: str, why: str) -> dict[str, Any]:
        record = self.get(download_id)
        self._drop_file(download_id)
        record.update(state=FAILED, error=why)
        return self._write(record)

    def discard(self, download_id: str) -> None:
        self._drop_file(download_id)
        self._meta(download_id).unlink(missing_ok=True)

    def prune(self) -> int:
        """Delete what nobody claimed in time, and files without a record."""
        if not self.dir.is_dir():
            return 0
        count, now = 0, time.time()
        known = set()
        for record in self.list():
            known.add(record["id"])
            if record["state"] != RUNNING and now - record["created"] > self.keep_s:
                self.discard(record["id"])
                count += 1
        for path in self.dir.iterdir():
            if path.name.split(".")[0] in known or not path.is_file():
                continue
            with contextlib.suppress(OSError):
                if now - path.stat().st_mtime > self.keep_s:
                    path.unlink()
                    count += 1
        return count


# ── What the portal does with them ──────────────────────────────────────────


def holdings(cfg: Any) -> list[Holding]:
    return [Holding(cfg, BrowserPaths.from_cfg(cfg, profile)) for profile in PROFILES]


def list_all(cfg: Any) -> list[dict[str, Any]]:
    records = []
    for holding in holdings(cfg):
        holding.prune()
        records += holding.list()
    return sorted(records, key=lambda r: r["created"], reverse=True)


def find(cfg: Any, download_id: str, *, ready: bool = True) -> tuple[Holding, dict[str, Any]]:
    for holding in holdings(cfg):
        with contextlib.suppress(DownloadError):
            record = holding.get(download_id)
            if ready and record["state"] != READY:
                raise DownloadError("the download is not finished", 409)
            return holding, record
    raise DownloadError("that download is no longer here", 404)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def book_meta(path: Path, fmt: str) -> dict[str, Any]:
    """Title, author, language and pages, read in a process that may be killed."""
    script = Path(__file__).with_name("book_meta.py")
    try:
        out = subprocess.run(
            [sys.executable, "-I", str(script), fmt, str(path)],
            capture_output=True,
            text=True,
            timeout=META_TIMEOUT_S,
            cwd="/",
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        ).stdout
        data = json.loads(out)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.info("downloads: no metadata in %s: %s", path.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_to_library(
    cfg: Any, download_id: str, *, title: str = "", store: Any = None
) -> tuple[dict[str, Any], bool]:
    """``(item, created)``. The held file goes once the Library has it."""
    from pawn_server.core import books, library  # noqa: PLC0415

    holding, record = find(cfg, download_id)
    path = holding.file(download_id)
    origin = {
        "kind": "download",
        "via": "tor" if record["profile"] == TOR else "web",
        "site": record["site"],
    }
    digest = _digest(path)
    if record["kind"] == "book":
        fmt = record["name"].rsplit(".", 1)[-1]
        meta = book_meta(path, fmt)
        if title.strip():
            meta["title"] = title
        result = books.add_file(
            cfg,
            str(path),
            fmt=fmt,
            digest=digest,
            filename=record["name"],
            meta=meta,
            origin=origin,
            store=store,
        )
    elif record["kind"] == "audio":
        result = library.add_audio_file(
            cfg,
            str(path),
            record["name"],
            url=f"pawn-media:{digest[:32]}",
            digest=digest,
            title=title.strip(),
            fields={"origin": origin},
            log=f"[download] {record['name']} · {record['size'] // 1024} kB",
            store=store,
        )
    else:
        raise DownloadError("the Library takes books (EPUB, PDF) and audio; use a vault folder")
    holding.discard(download_id)
    return result


def save_to_vault(
    cfg: Any, download_id: str, *, folder: str, name: str = "", store: Any = None
) -> dict[str, Any]:
    """Put the file in a vault folder the user picked. Never overwrites."""
    from pawn_core.vault import normalize_vault_key, user_writes  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    holding, record = find(cfg, download_id)
    path = holding.file(download_id)
    store = store or vault_store_from_config(cfg)
    base = normalize_vault_key(folder).strip("/")
    if ".." in base.split("/"):
        raise DownloadError("not a vault folder")
    wanted = clean_name(name or record["name"])
    stem, dot, ext = wanted.rpartition(".")
    if not dot:
        stem, ext = wanted, ""
    with user_writes():
        key, n = "", 1
        while not key or store.exists(key):
            tail = f"-{n}" if n > 1 else ""
            key = "/".join(p for p in (base, f"{stem}{tail}{dot}{ext}") if p)
            n += 1
        mime = mimetypes.guess_type(wanted)[0] or "application/octet-stream"
        stat = store.write_file(key, str(path), content_type=mime)
    holding.discard(download_id)
    return {"key": stat.key, "size": stat.size}
