"""Pawn browser extension: what the server ships, which browsers run it.

The server serves the extension in this checkout (``browser-extension/pawn``)
as a zip, and every Chrome install reports itself with ``POST
/v1/extension/hello`` (version, a hash of its files, whether it lends the
browser to Pawn). The portal's Settings → Browser extension page shows each
install, whether it runs the files the server has, and can ask one to reload
itself after the user unpacked an update. See docs/BROWSER_CAPTURE.md.

"Latest" means *the same files*: both sides hash the package's files the same
way (path + sha256 of each), so a change without a version bump still shows.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

#: Folder name inside the zip (``Load unpacked`` → this folder).
ZIP_ROOT = "pawn-capture"
_TOP_FILES = ("background.js", "trail.js", "rail.html", "rail.css", "rail.js", "theme.css")
_DIRS = ("content", "connectors", "icons")
_MANIFESTS = {"chrome": "manifest.json", "firefox": "manifest.firefox.json"}
#: An install that said hello this recently counts as running.
ONLINE_S = 120
_LOCK = threading.Lock()
_MAX_INSTALLS = 50


class ExtensionError(ValueError):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def source_dir() -> Path:
    """The extension folder of this checkout (``PAWN_EXTENSION_DIR`` overrides)."""
    raw = os.environ.get("PAWN_EXTENSION_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / "browser-extension" / "pawn"


def package_entries(browser: str = "chrome", root: Optional[Path] = None) -> list[tuple[str, bytes]]:
    """``(path in the package, bytes)``, sorted by path."""
    if browser not in _MANIFESTS:
        raise ExtensionError("browser must be chrome or firefox")
    base = root or source_dir()
    manifest = base / _MANIFESTS[browser]
    if not manifest.is_file():
        raise ExtensionError(f"no browser extension at {base}", status_code=404)
    entries: list[tuple[str, bytes]] = [("manifest.json", manifest.read_bytes())]
    for name in _TOP_FILES:
        path = base / name
        if path.is_file():
            entries.append((name, path.read_bytes()))
    for folder in _DIRS:
        for path in sorted((base / folder).rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                entries.append((path.relative_to(base).as_posix(), path.read_bytes()))
    return sorted(entries)


def files_hash(entries: list[tuple[str, bytes]]) -> str:
    """Same rule as ``connectors/device.js``: sha256 over ``path\\0sha256(bytes)\\n``."""
    outer = hashlib.sha256()
    for path, data in sorted(entries):
        outer.update(f"{path}\0{hashlib.sha256(data).hexdigest()}\n".encode("utf-8"))
    return outer.hexdigest()


def latest(root: Optional[Path] = None) -> dict[str, Any]:
    """Version, hash and file list of the Chrome package the server ships."""
    base = root or source_dir()
    entries = package_entries("chrome", base)
    manifest = json.loads(dict(entries)["manifest.json"].decode("utf-8"))
    newest = max((base / p).stat().st_mtime for p, _ in entries if (base / p).exists())
    return {
        "version": str(manifest.get("version") or ""),
        "hash": files_hash(entries),
        "files": [p for p, _ in entries],
        "updated_at": datetime.fromtimestamp(newest, timezone.utc).isoformat(timespec="seconds"),
        "source": str(base),
    }


def zip_bytes(browser: str = "chrome", root: Optional[Path] = None) -> tuple[bytes, str]:
    """The package as a zip with one ``pawn-capture/`` folder; returns (bytes, filename)."""
    entries = package_entries(browser, root)
    version = json.loads(dict(entries)["manifest.json"].decode("utf-8")).get("version") or "dev"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, data in entries:
            zf.writestr(f"{ZIP_ROOT}/{path}", data)
    suffix = "" if browser == "chrome" else f"-{browser}"
    return buf.getvalue(), f"pawn-capture{suffix}-{version}.zip"


# ── Installs ──────────────────────────────────────────────────────────────────


def _installs_path(cfg: Any) -> Path:
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

    return state_dir_of(cfg) / "extension" / "installs.json"


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".installs-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _clean(value: Any, limit: int = 200) -> str:
    return str(value or "").strip()[:limit]


def _reload_report(raw: Any, version: Any, boot_id: Any = None) -> Optional[dict[str, Any]]:
    """The install's last self-reload: when, from which version, and whether it took."""
    if not isinstance(raw, dict) or not raw.get("at"):
        return None
    try:
        at = datetime.fromtimestamp(float(raw["at"]) / 1000, timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None
    before = _clean(raw.get("from"), 40)
    boot_then, boot_now = _clean(raw.get("boot"), 64), _clean(boot_id, 64)
    if boot_then and boot_now:
        # The worker restarted since the attempt: the reload happened.
        took = boot_then != boot_now
    else:
        took = bool(before) and before != _clean(version, 40)
    return {
        "at": _iso(at),
        "from": before,
        "error": _clean(raw.get("error"), 300),
        "took": took,
    }


_LOG_MAX = 80
_LOG_LEVELS = {"info", "warn", "error"}


def _log_tail(raw: Any, old: Any) -> list[dict[str, Any]]:
    """The extension's activity log tail (``pawnLog``), cleaned. A report
    without one (an older build) keeps what the last report sent."""
    if not isinstance(raw, list):
        return old if isinstance(old, list) else []
    out: list[dict[str, Any]] = []
    for e in raw[-_LOG_MAX:]:
        if not isinstance(e, dict):
            continue
        try:
            at = _iso(datetime.fromtimestamp(float(e.get("at")) / 1000, timezone.utc))
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        level = str(e.get("level") or "info")
        out.append(
            {
                "at": at,
                "level": level if level in _LOG_LEVELS else "info",
                "msg": _clean(e.get("msg"), 500),
                "cmd": _clean(e.get("cmd"), 40),
            }
        )
    return out


def hello(cfg: Any, payload: dict[str, Any], *, root: Optional[Path] = None) -> dict[str, Any]:
    """Record one install's report; returns what the server ships and any request."""
    install_id = _clean(payload.get("install_id"), 64)
    if not install_id or not all(c.isalnum() or c in "-_" for c in install_id):
        raise ExtensionError("install_id is required")
    ship = latest(root)
    path = _installs_path(cfg)
    now = _now()
    with _LOCK:
        data = _load(path)
        old = data.get(install_id) if isinstance(data.get(install_id), dict) else {}
        reload_at = old.get("reload_requested_at")
        record = {
            **old,
            "install_id": install_id,
            "version": _clean(payload.get("version"), 40),
            "hash": _clean(payload.get("hash"), 64),
            "browser": _clean(payload.get("browser"), 120),
            "platform": _clean(payload.get("platform"), 40),
            "lend": bool(payload.get("lend")),
            "device_id": _clean(payload.get("device_id"), 64),
            "server_url": _clean(payload.get("server_url"), 300),
            "last_reload": _reload_report(
                payload.get("last_reload"), payload.get("version"), payload.get("boot_id")
            ),
            "log": _log_tail(payload.get("log"), old.get("log")),
            "first_seen": old.get("first_seen") or _iso(now),
            "last_seen": _iso(now),
        }
        record.pop("reload_requested_at", None)
        data[install_id] = record
        if len(data) > _MAX_INSTALLS:
            ordered = sorted(data.items(), key=lambda kv: str(kv[1].get("last_seen") or ""))
            data = dict(ordered[-_MAX_INSTALLS:])
        _save(path, data)
    return {
        "latest_version": ship["version"],
        "latest_hash": ship["hash"],
        "files": ship["files"],
        "up_to_date": bool(record["hash"]) and record["hash"] == ship["hash"],
        "reload": bool(reload_at),
    }


def _view(record: dict[str, Any], ship: dict[str, Any], now: datetime) -> dict[str, Any]:
    try:
        seen = datetime.fromisoformat(str(record.get("last_seen")))
        age = (now - seen).total_seconds()
    except (TypeError, ValueError):
        age = None
    out = dict(record)
    out["online"] = age is not None and age <= ONLINE_S
    out["seconds_since_seen"] = int(age) if age is not None else None
    if not record.get("hash"):
        out["state"] = "unknown"
    elif record.get("hash") == ship["hash"]:
        out["state"] = "current"
    else:
        out["state"] = "outdated"
    out["reload_pending"] = bool(record.get("reload_requested_at"))
    return out


def overview(cfg: Any, *, root: Optional[Path] = None) -> dict[str, Any]:
    """For the portal: the package the server ships and every install seen."""
    ship = latest(root)
    now = _now()
    installs = [
        _view(rec, ship, now)
        for rec in _load(_installs_path(cfg)).values()
        if isinstance(rec, dict)
    ]
    installs.sort(key=lambda r: str(r.get("last_seen") or ""), reverse=True)
    return {
        "latest": {k: ship[k] for k in ("version", "hash", "updated_at", "source")},
        "installs": installs,
        "online_s": ONLINE_S,
    }


def request_reload(cfg: Any, install_id: str) -> dict[str, Any]:
    """Ask an install to reload itself (it does on its next hello, ≤ 30 s)."""
    path = _installs_path(cfg)
    with _LOCK:
        data = _load(path)
        record = data.get(install_id)
        if not isinstance(record, dict):
            raise ExtensionError("unknown install", status_code=404)
        record["reload_requested_at"] = _iso(_now())
        _save(path, data)
    return {"ok": True}


def forget(cfg: Any, install_id: str) -> dict[str, Any]:
    path = _installs_path(cfg)
    with _LOCK:
        data = _load(path)
        if data.pop(install_id, None) is None:
            raise ExtensionError("unknown install", status_code=404)
        _save(path, data)
    return {"ok": True}
