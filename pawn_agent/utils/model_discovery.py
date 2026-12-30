"""What a local model server has installed, for ``agent.providers.*.fetch_models``.

Sallama and Ollama list their models on ``/api/tags`` and describe each one on
``/api/show`` (chat, vision, tools, embedding, speech). Other OpenAI-compatible
servers only have ``/v1/models``, which gives ids and nothing else.

Network calls happen only in :func:`refresh`. Everything else reads the last
answer, kept in memory and in ``{state_dir}/model_discovery.json`` so CliTool
subprocesses, and a start while the model server is down, see the same list.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

CACHE_FILE = "model_discovery.json"
#: A picker opened again within this many seconds reuses the last answer.
STALE_SECONDS = 30.0
_TIMEOUT = 5.0
_CONNECT_TIMEOUT = 1.0

#: What ``GET /`` answers, lowercased, by backend.
_BANNERS = {"sallama is running": "sallama", "ollama is running": "ollama"}

_lock = threading.RLock()
_refresh_lock = threading.Lock()
# cache file -> {server root: record}
_memory: dict[str, dict[str, dict[str, Any]]] = {}
_revision = 0


def revision() -> int:
    """Grows whenever a server's answer changed; catalogs built before it are old."""
    return _revision


def server_root(base_url: Optional[str]) -> str:
    """``http://host:11434`` for ``http://host:11434/v1``."""
    base = (base_url or "").strip().rstrip("/")
    return base[: -len("/v1")] if base.lower().endswith("/v1") else base


def is_local(base_url: Optional[str]) -> bool:
    """True for a loopback or private address, or a LAN / Docker host name. No DNS lookup."""
    host = (urlsplit(base_url or "").hostname or "").lower()
    if (host and "." not in host and ":" not in host) or host.endswith((".local", ".localhost")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def record(cfg: Any, base_url: Optional[str]) -> dict[str, Any]:
    """The last answer from the server at *base_url* (``{}`` when never reached)."""
    return _load(cfg).get(server_root(base_url)) or {}


def refresh(cfg: Any, *, max_age: float = STALE_SECONDS) -> None:
    """Ask each local or fetching provider again when its answer is older than *max_age*.

    Blocking; call it from a thread in async code. Never raises: a server that is
    down keeps its last list and is marked offline.
    """
    if os.environ.get("PAWN_MODEL_DISCOVERY_DISABLED"):
        return
    providers = getattr(getattr(cfg, "agent", None), "providers", None)
    if not isinstance(providers, dict):
        return
    global _revision
    with _refresh_lock:
        known = _load(cfg)
        fresh: dict[str, dict[str, Any]] = {}
        for provider in providers.values():
            base_url = getattr(provider, "base_url", None)
            root = server_root(base_url)
            fetch = bool(getattr(provider, "fetch_models", False))
            if not root or root in fresh or not (fetch or is_local(base_url)):
                continue
            old = known.get(root) or {}
            due = time.time() - float(old.get("checked_at") or 0) >= max_age
            if not due and not (fetch and "models" not in old and old.get("online")):
                continue
            fresh[root] = _ask(root, getattr(provider, "api_key", None), old, fetch)
        if not fresh:
            return
        with _lock:
            merged = {**known, **fresh}
            if any(_content(known.get(r)) != _content(rec) for r, rec in fresh.items()):
                _revision += 1
            _memory[str(_path(cfg))] = merged
        _save(cfg, merged)


def _content(rec: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in (rec or {}).items() if k != "checked_at"}


def _ask(root: str, api_key: Optional[str], old: dict[str, Any], fetch: bool) -> dict[str, Any]:
    import httpx  # noqa: PLC0415

    now = time.time()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    out = {**old, "checked_at": now, "online": True}
    try:
        with httpx.Client(
            base_url=root,
            headers=headers,
            timeout=httpx.Timeout(_TIMEOUT, connect=_CONNECT_TIMEOUT),
        ) as client:
            banner = client.get("/").text.strip().lower()[:80]
            out["backend"] = _BANNERS.get(banner)
            if fetch:
                out["models"] = _models(client, old.get("models") or [])
    except (
        httpx.HTTPError,
        httpx.InvalidURL,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        logger.warning("model server %s did not answer: %s", root, exc)
        return {**old, "checked_at": now, "online": False}
    return out


def _models(client: Any, old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tags = client.get("/api/tags")
    if tags.status_code == 404:  # not Sallama or Ollama
        listed = client.get("/v1/models")
        listed.raise_for_status()
        return [{"name": str(m["id"])} for m in listed.json()["data"]]
    tags.raise_for_status()
    known = {(m["name"], m.get("digest")): m for m in old if m.get("digest")}

    def describe(tag: dict[str, Any]) -> dict[str, Any]:
        name, digest = str(tag["name"]), tag.get("digest")
        if (name, digest) in known:
            return known[(name, digest)]
        shown = client.post("/api/show", json={"model": name})
        if shown.is_error:  # one broken model must not hide the others
            logger.warning("model server could not describe %s: %s", name, shown.status_code)
            return {"name": name, "capabilities": []}
        info = shown.json()
        details = info.get("details") or {}
        return {
            "name": name,
            "digest": digest,
            "size": tag.get("size"),
            "family": details.get("family") or "",
            "parameter_size": details.get("parameter_size") or "",
            "quantization": details.get("quantization_level") or "",
            "context_window": info.get("context_window"),
            "capabilities": list(info.get("capabilities") or []),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(describe, tags.json()["models"]))
    return sorted(found, key=lambda m: m["name"])


def chat_models(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Models that can hold a chat: no embedding or speech models.

    A server without ``/api/show`` reports no capabilities, so all its models stay.
    """
    return [
        m
        for m in rec.get("models") or []
        if "capabilities" not in m or "completion" in m["capabilities"]
    ]


#: Family prefixes trained on their own call format: Qwen (Bonsai included) and Neutrino. With tools
#: only described in the prompt they announce a step, or write a call the server drops.
NATIVE_TOOL_FAMILIES = ("qwen", "neutrino")


def native_tools(model: dict[str, Any]) -> Optional[bool]:
    """True for a model that reports tools and belongs to :data:`NATIVE_TOOL_FAMILIES`."""
    if "tools" not in (model.get("capabilities") or []):
        return None
    family = str(model.get("family") or "").lower()
    return True if family.startswith(NATIVE_TOOL_FAMILIES) else None


# ── storage ──────────────────────────────────────────────────────────────────


def _path(cfg: Any) -> Path:
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

    return state_dir_of(cfg) / CACHE_FILE


def _load(cfg: Any) -> dict[str, dict[str, Any]]:
    path = _path(cfg)
    with _lock:
        cached = _memory.get(str(path))
        if cached is not None:
            return cached
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        _memory[str(path)] = data if isinstance(data, dict) else {}
        return _memory[str(path)]


def _save(cfg: Any, data: dict[str, Any]) -> None:
    path = _path(cfg)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("could not write %s: %s", path, exc)
