"""Usage ledger: every LLM call and CliTool run, for Settings → Usage & analytics.

How it works:

- :func:`install` registers a ``sallm.llm`` usage hook once per process. Every
  Pawn LLM path (the agent loop and the one-shot helpers) goes through
  ``sallm.llm.complete``, so one hook sees them all. ``edge_api`` streams
  through LiteLLM directly and calls :func:`record_llm` itself.
- :class:`usage_scope` tags the calls made inside it (source, purpose, run id,
  conversation) through a ``ContextVar``; ``asyncio.to_thread`` copies the
  context, so the scope reaches sallm's worker thread.
- CliTool subprocesses install with ``env_fallback=True``: with no scope set,
  ``PAWN_PARENT_RUN_ID`` (exported by ``lineage_env`` for the turn) attributes
  their calls to the parent run with ``source=tool``.
- Rows are buffered and bulk-inserted by a daemon thread (and at exit). A
  database error is logged and dropped; callers never wait on the ledger.

Rows: ``usage_llm_calls`` / ``usage_tool_calls`` (migration 0056). Read by
``pawn_server/core/analytics.py``.
"""

from __future__ import annotations

import atexit
import contextvars
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_S = 2.0
PRUNE_INTERVAL_S = 24 * 3600
MAX_BUFFER = 5000

_ROUTE_SUFFIXES = (":balanced", ":nitro", ":floor", ":exacto")
_LITELLM_PREFIXES = ("openai/", "ollama_chat/", "ollama/", "openrouter/")

_scope: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "pawn_usage_scope", default=None
)


class _State:
    def __init__(self) -> None:
        self.dsn: Optional[str] = None
        self.enabled = False
        self.store_conversation = True
        self.retention_days = 0
        self.env_fallback = False
        self.default_source = "other"
        self.default_purpose: Optional[str] = None
        self.models: dict[tuple[str, str], tuple[str, str]] = {}
        self.bare: dict[str, tuple[str, str]] = {}
        self.lock = threading.Lock()
        self.llm_rows: list[dict[str, Any]] = []
        self.tool_rows: list[dict[str, Any]] = []
        self.thread: Optional[threading.Thread] = None
        self.wake = threading.Event()
        self.last_prune = 0.0
        self.installed = False
        self.cfg: Any = None
        self.revision = -1


_state = _State()


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── scope ────────────────────────────────────────────────────────────────────


class usage_scope:
    """Tag LLM/tool calls made inside the block.

    Fields left ``None`` inherit from the enclosing scope, so an inner
    ``usage_scope(purpose="caption")`` keeps the outer run id and source.
    """

    def __init__(
        self,
        *,
        source: Optional[str] = None,
        purpose: Optional[str] = None,
        run_id: Optional[str] = None,
        conversation: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.fields = {
            "source": source,
            "purpose": purpose,
            "run_id": run_id,
            "conversation": conversation,
            "model": model,
        }
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "usage_scope":
        merged = dict(_scope.get() or {})
        merged.update({k: v for k, v in self.fields.items() if v is not None})
        self._token = _scope.set(merged)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._token is not None:
            _scope.reset(self._token)
            self._token = None


def current_scope() -> dict[str, Any]:
    """The effective scope: context, else the CliTool env fallback, else defaults."""
    scope = dict(_scope.get() or {})
    if _state.env_fallback and not scope.get("run_id"):
        parent = (os.environ.get("PAWN_PARENT_RUN_ID") or "").strip()
        if parent:
            scope.setdefault("run_id", parent)
            scope.setdefault("source", "tool")
    scope.setdefault("source", _state.default_source)
    if _state.default_purpose:
        scope.setdefault("purpose", _state.default_purpose)
    return scope


# ── install ──────────────────────────────────────────────────────────────────


def _bare_model(model: str) -> str:
    name = (model or "").strip()
    for prefix in _LITELLM_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    for suffix in _ROUTE_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _norm_base(api_base: Optional[str]) -> str:
    return (api_base or "").strip().rstrip("/").lower()


def _load_catalog(cfg: Any) -> None:
    from pawn_agent.utils.model_discovery import revision  # noqa: PLC0415

    _state.cfg = cfg
    _state.revision = revision()
    _state.models.clear()
    _state.bare.clear()
    try:
        from pawn_agent.utils.model_catalog import catalog_entries  # noqa: PLC0415

        entries = catalog_entries(cfg)
    except Exception:  # noqa: BLE001 - catalog errors surface elsewhere
        return
    for e in entries:
        value = (e.id, e.provider)
        _state.models[(_norm_base(e.api_base), _bare_model(e.model))] = value
        _state.bare.setdefault(_bare_model(e.model), value)


def resolve_model(model: str, api_base: Optional[str] = None) -> tuple[str, Optional[str]]:
    """``(catalog id, provider)`` for a LiteLLM model id, else ``(bare id, None)``."""
    if _state.cfg is not None:
        from pawn_agent.utils.model_discovery import revision  # noqa: PLC0415

        if revision() != _state.revision:  # a model was installed since
            _load_catalog(_state.cfg)
    bare = _bare_model(model)
    hit = _state.models.get((_norm_base(api_base), bare)) or _state.bare.get(bare)
    if hit:
        return hit
    return bare, None


def install(
    cfg: Any,
    *,
    source: Optional[str] = None,
    purpose: Optional[str] = None,
    env_fallback: bool = False,
) -> bool:
    """Start recording for this process. Idempotent; False when disabled."""
    _state.installed = True
    if os.environ.get("PAWN_USAGE_DISABLED"):
        _state.enabled = False
        return False
    section = getattr(cfg, "analytics", None)
    enabled = getattr(section, "enabled", True) if section is not None else True
    dsn = getattr(cfg, "db_dsn", None)
    if enabled is not True or not isinstance(dsn, str) or not dsn:
        _state.enabled = False
        return False
    _state.dsn = dsn
    _state.enabled = True
    _state.store_conversation = bool(getattr(section, "store_conversation", True))
    _state.retention_days = int(getattr(section, "retention_days", 0) or 0)
    _state.env_fallback = env_fallback
    if source:
        _state.default_source = source
    if purpose:
        _state.default_purpose = purpose
    _load_catalog(cfg)
    try:
        from sallm.llm import set_usage_hook  # noqa: PLC0415
    except ImportError:  # older sallm without the hook
        logger.warning("sallm has no set_usage_hook; LLM usage is not recorded")
    else:
        set_usage_hook(_on_llm)
    if _state.thread is None or not _state.thread.is_alive():
        _state.thread = threading.Thread(target=_flusher, name="pawn-usage", daemon=True)
        _state.thread.start()
        atexit.register(flush)
    return True


def ensure_installed(cfg: Any) -> bool:
    """:func:`install` with defaults unless this process already installed."""
    if _state.installed:
        return _state.enabled
    try:
        return install(cfg)
    except Exception:  # noqa: BLE001 - never block the caller
        logger.debug("usage install failed", exc_info=True)
        return False


def uninstall() -> None:
    """Stop recording and drop the buffer (tests)."""
    try:
        from sallm.llm import set_usage_hook  # noqa: PLC0415

        set_usage_hook(None)
    except ImportError:
        pass
    _state.enabled = False
    _state.installed = False
    with _state.lock:
        _state.llm_rows.clear()
        _state.tool_rows.clear()


# ── recording ────────────────────────────────────────────────────────────────


_SKIP_MODULES = {
    "pawn_agent.core.usage",
    "pawn_agent.core.llm_sub",
    "pawn_server.core.background_llm",
}
_MODULE_PREFIXES = (
    "pawn_agent.core.",
    "pawn_server.core.",
    "pawn_agent.utils.",
    "pawn_agent.",
    "pawn_server.",
    "pawn_core.",
)


def module_purpose(name: str) -> str:
    """``pawn_agent.core.coworker.extract`` → ``coworker.extract``."""
    for prefix in _MODULE_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def caller_purpose(depth: int = 1) -> Optional[str]:
    """Purpose from the nearest Pawn module on the stack (skipping helpers)."""
    import sys  # noqa: PLC0415

    frame: Any
    try:
        frame = sys._getframe(depth + 1)
    except ValueError:
        return None
    while frame is not None:
        name = str(frame.f_globals.get("__name__") or "")
        if (
            name.startswith(("pawn_agent", "pawn_server", "pawn_core"))
            and name not in _SKIP_MODULES
        ):
            return module_purpose(name)
        frame = frame.f_back
    return None


def _append(rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    with _state.lock:
        if len(rows) >= MAX_BUFFER:
            del rows[: len(rows) - MAX_BUFFER + 1]
        rows.append(row)


def _on_llm(event: dict[str, Any]) -> None:
    usage = event.get("usage") or {}
    record_llm(
        model=str(event.get("model") or ""),
        api_base=event.get("api_base"),
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        reasoning_tokens=usage.get("reasoning_tokens", 0),
        elapsed_ms=event.get("elapsed_ms", 0.0),
        ok=bool(event.get("ok", True)),
        error_kind=event.get("error"),
    )


def record_llm(
    *,
    model: str,
    api_base: Optional[str] = None,
    prompt_tokens: Any = 0,
    completion_tokens: Any = 0,
    reasoning_tokens: Any = 0,
    elapsed_ms: Any = 0.0,
    ok: bool = True,
    error_kind: Optional[str] = None,
    purpose: Optional[str] = None,
) -> None:
    """Queue one LLM call row (no-op when the ledger is off)."""
    if not _state.enabled:
        return
    scope = current_scope()
    purpose = purpose or scope.get("purpose") or caller_purpose()
    catalog_id, provider = resolve_model(model, api_base)
    chosen = scope.get("model")
    if chosen and provider is None:
        catalog_id = chosen
    _append(
        _state.llm_rows,
        {
            "id": uuid.uuid4().hex,
            "ts": _now(),
            "model": catalog_id or "",
            "provider": provider or (catalog_id.split("@", 1)[0] if "@" in catalog_id else None),
            "source": scope.get("source") or "other",
            "purpose": purpose,
            "conversation": scope.get("conversation") if _state.store_conversation else None,
            "run_id": scope.get("run_id"),
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "reasoning_tokens": int(reasoning_tokens or 0),
            "elapsed_ms": float(elapsed_ms or 0.0),
            "ok": bool(ok),
            "error_kind": (str(error_kind)[:120] if error_kind else None),
        },
    )
    _state.wake.set()


def _skill_of(result: dict[str, Any]) -> Optional[str]:
    stack = result.get("stack") or []
    for frame in reversed(stack):
        if isinstance(frame, dict) and frame.get("skill"):
            return str(frame["skill"])
    return None


def record_tool_calls(result: Any, *, skill: Optional[str] = None) -> int:
    """Queue one row per tool call in a sallm turn result; returns the count."""
    if not _state.enabled or not isinstance(result, dict):
        return 0
    scope = current_scope()
    skill = skill or _skill_of(result)
    count = 0
    for step in result.get("steps") or []:
        if not isinstance(step, dict) or step.get("kind") != "action":
            continue
        for tc in step.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            rc = tc.get("returncode")
            try:
                rc_int = int(rc if rc is not None else 0)
            except (TypeError, ValueError):
                rc_int = -1
            elapsed = tc.get("elapsed_ms")
            _append(
                _state.tool_rows,
                {
                    "id": uuid.uuid4().hex,
                    "ts": _now(),
                    "run_id": scope.get("run_id"),
                    "conversation": (
                        scope.get("conversation") if _state.store_conversation else None
                    ),
                    "source": scope.get("source") or "other",
                    "tool": str(tc.get("action") or "?")[:120],
                    "skill": skill,
                    "returncode": rc_int,
                    "ok": rc_int == 0,
                    "elapsed_ms": float(elapsed) if elapsed else None,
                    "output_chars": len(str(tc.get("observation") or "")),
                },
            )
            count += 1
    if count:
        _state.wake.set()
    return count


# ── persistence ──────────────────────────────────────────────────────────────


def flush() -> int:
    """Write buffered rows now; returns how many were written (0 on error)."""
    with _state.lock:
        llm, _state.llm_rows = _state.llm_rows, []
        tools, _state.tool_rows = _state.tool_rows, []
    if not (llm or tools) or not _state.dsn:
        return 0
    try:
        from sqlalchemy import insert  # noqa: PLC0415

        from pawn_agent.utils.db import (  # noqa: PLC0415
            UsageLlmCall,
            UsageToolCall,
            make_db_session,
        )

        with make_db_session(_state.dsn) as session:
            if llm:
                session.execute(insert(UsageLlmCall), llm)
            if tools:
                session.execute(insert(UsageToolCall), tools)
            session.commit()
        return len(llm) + len(tools)
    except Exception as exc:  # noqa: BLE001 - the ledger never breaks a turn
        logger.warning(
            "usage ledger flush failed (%d rows dropped): %s", len(llm) + len(tools), exc
        )
        return 0


def prune(dsn: Optional[str] = None, retention_days: Optional[int] = None) -> int:
    """Delete rows older than ``analytics.retention_days``; returns rows deleted."""
    dsn = dsn or _state.dsn
    days = _state.retention_days if retention_days is None else retention_days
    if not dsn or not days or days <= 0:
        return 0
    cutoff = _now() - timedelta(days=days)
    try:
        from sqlalchemy import delete  # noqa: PLC0415

        from pawn_agent.utils.db import (  # noqa: PLC0415
            UsageLlmCall,
            UsageToolCall,
            make_db_session,
        )

        with make_db_session(dsn) as session:
            a = getattr(
                session.execute(delete(UsageLlmCall).where(UsageLlmCall.ts < cutoff)), "rowcount", 0
            )
            b = getattr(
                session.execute(delete(UsageToolCall).where(UsageToolCall.ts < cutoff)),
                "rowcount",
                0,
            )
            session.commit()
        return int(a or 0) + int(b or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("usage ledger prune failed: %s", exc)
        return 0


def _flusher() -> None:
    while True:
        _state.wake.wait(FLUSH_INTERVAL_S)
        _state.wake.clear()
        time.sleep(0.2)  # let a burst of calls land in one insert
        flush()
        if _state.retention_days and time.monotonic() - _state.last_prune > PRUNE_INTERVAL_S:
            _state.last_prune = time.monotonic()
            prune()


def iter_buffer() -> Iterable[dict[str, Any]]:
    """Snapshot of buffered rows (tests / debugging)."""
    with _state.lock:
        return [
            *(dict(r, _kind="llm") for r in _state.llm_rows),
            *(dict(r, _kind="tool") for r in _state.tool_rows),
        ]
