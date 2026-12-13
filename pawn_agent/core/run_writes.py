"""Journal of vault writes made by an agent turn (``agent_run_writes``).

Every Pawn vault write goes through :class:`pawn_core.vault.VaultStore`, which
calls the listeners registered with ``add_write_listener``. This module
registers one that records the write against the current agent run:

- In the server process, :class:`run_writes_scope` (entered by
  ``run_agent_turn``) sets the run id and conversation through a
  ``ContextVar`` (``asyncio.to_thread`` copies it). ``os.environ`` is never
  used there, since concurrent turns share the environment.
- CliTool subprocesses install with ``env_fallback=True`` (``_boot.py``) and
  attribute writes to ``PAWN_PARENT_RUN_ID`` exported by ``lineage_env``.

Writes outside any run are not recorded. A database error is logged and
dropped; the write itself never fails because of the journal.

Read by the portal (chat Resources dock, ``files`` SSE event) through
:func:`keys_for_run` and :func:`writes_for_conversation`.
"""

from __future__ import annotations

import contextvars
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_scope: contextvars.ContextVar[Optional[dict[str, Optional[str]]]] = contextvars.ContextVar(
    "pawn_run_writes_scope", default=None
)


class _State:
    def __init__(self) -> None:
        self.dsn: Optional[str] = None
        self.env_fallback = False
        self.installed = False
        self.conversations: dict[str, Optional[str]] = {}


_state = _State()


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class run_writes_scope:
    """Attribute vault writes made inside the block to *run_id*."""

    def __init__(self, run_id: str, conversation: Optional[str] = None) -> None:
        self.value = {"run_id": run_id, "conversation": conversation}
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "run_writes_scope":
        self._token = _scope.set(self.value)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._token is not None:
            _scope.reset(self._token)
            self._token = None


def current_run() -> tuple[Optional[str], Optional[str]]:
    """``(run_id, conversation)`` the next write belongs to, or ``(None, None)``."""
    scope = _scope.get()
    if scope and scope.get("run_id"):
        return scope.get("run_id"), scope.get("conversation")
    if _state.env_fallback:
        parent = (os.environ.get("PAWN_PARENT_RUN_ID") or "").strip()
        if parent:
            return parent, _conversation_of(parent)
    return None, None


def _conversation_of(run_id: str) -> Optional[str]:
    """``agent_runs.session_id`` for *run_id* (cached per process)."""
    if run_id in _state.conversations:
        return _state.conversations[run_id]
    conv: Optional[str] = None
    if _state.dsn:
        try:
            from pawn_agent.utils.db import AgentRun, _get_session  # noqa: PLC0415

            with _get_session(_state.dsn) as db:
                run = db.get(AgentRun, run_id)
                conv = getattr(run, "session_id", None) if run is not None else None
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.debug("run conversation lookup failed for %s: %s", run_id, exc)
    _state.conversations[run_id] = conv
    return conv


def _on_write(op: str, key: str, dst: Optional[str]) -> None:
    run_id, conversation = current_run()
    if not run_id or not _state.dsn:
        return
    record(_state.dsn, run_id=run_id, conversation=conversation, op=op, key=key, dst=dst)


def record(
    dsn: str,
    *,
    run_id: str,
    conversation: Optional[str],
    op: str,
    key: str,
    dst: Optional[str] = None,
) -> None:
    """Insert one journal row. Never raises."""
    try:
        from pawn_agent.utils.db import AgentRunWrite, _get_session  # noqa: PLC0415

        with _get_session(dsn) as db:
            db.add(
                AgentRunWrite(
                    id=uuid.uuid4().hex,
                    run_id=run_id,
                    conversation=conversation,
                    key=key,
                    op=op,
                    dst_key=dst,
                    created_at=_now(),
                )
            )
            db.commit()
    except Exception as exc:  # noqa: BLE001 - the journal never fails a write
        logger.warning("run write not recorded (%s %s): %s", op, key, exc)


def install(cfg: Any, *, env_fallback: bool = False) -> bool:
    """Start journaling vault writes in this process. Idempotent."""
    dsn = getattr(cfg, "db_dsn", None)
    if not isinstance(dsn, str) or not dsn or os.environ.get("PAWN_RUN_WRITES_DISABLED"):
        return False
    from pawn_core.vault import add_write_listener  # noqa: PLC0415

    _state.dsn = dsn
    _state.env_fallback = _state.env_fallback or env_fallback
    add_write_listener(_on_write)
    _state.installed = True
    return True


# ── reading ──────────────────────────────────────────────────────────────────


def fold_writes(rows: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Fold journal rows (oldest first) into one entry per *current* key.

    Moves carry the entry to the destination key; deletes mark it
    ``deleted``. Each entry: ``key, count, first_at, last_at, run_ids,
    deleted``. Rows may be ORM objects or dicts.
    """

    def g(row: Any, name: str) -> Any:
        return row.get(name) if isinstance(row, dict) else getattr(row, name, None)

    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        op = g(row, "op") or "write"
        key = g(row, "key") or ""
        at = g(row, "created_at")
        run_id = g(row, "run_id")
        if not key:
            continue
        if op == "move":
            dst = g(row, "dst_key") or ""
            entry = out.pop(key, None) or _new_entry(key, at)
            if not dst:
                continue
            prev = out.get(dst)
            entry["key"] = dst
            entry["deleted"] = False
            entry["count"] += 1 + (prev["count"] if prev else 0)
            entry["last_at"] = at or entry["last_at"]
            if run_id and run_id not in entry["run_ids"]:
                entry["run_ids"].append(run_id)
            out[dst] = entry
            continue
        entry = out.setdefault(key, _new_entry(key, at))
        entry["last_at"] = at or entry["last_at"]
        if run_id and run_id not in entry["run_ids"]:
            entry["run_ids"].append(run_id)
        if op == "delete":
            entry["deleted"] = True
        else:
            entry["deleted"] = False
            entry["count"] += 1
    return out


def _new_entry(key: str, at: Any) -> dict[str, Any]:
    return {"key": key, "count": 0, "first_at": at, "last_at": at, "run_ids": [], "deleted": False}


def keys_for_run(dsn: str, run_id: str) -> list[str]:
    """Keys a run left in the vault (moves followed, deletes dropped), first-seen order."""
    if not run_id:
        return []
    try:
        from sqlalchemy import select  # noqa: PLC0415

        from pawn_agent.utils.db import AgentRunWrite, _get_session  # noqa: PLC0415

        with _get_session(dsn) as db:
            rows = [
                _row(r)
                for r in db.scalars(
                    select(AgentRunWrite)
                    .where(AgentRunWrite.run_id == run_id)
                    .order_by(AgentRunWrite.created_at, AgentRunWrite.id)
                )
            ]
    except Exception as exc:  # noqa: BLE001 - no table yet, or a DB hiccup
        logger.debug("run writes not read for %s: %s", run_id, exc)
        return []
    return [k for k, e in fold_writes(rows).items() if not e["deleted"]]


def _row(r: Any) -> dict[str, Any]:
    return {
        "run_id": r.run_id,
        "conversation": r.conversation,
        "key": r.key,
        "op": r.op,
        "dst_key": r.dst_key,
        "created_at": r.created_at,
    }


def writes_for_conversation(
    dsn: str, conversation: str, run_ids: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Journal rows of *conversation* (or of any of *run_ids*), oldest first, as dicts."""
    if not conversation:
        return []
    try:
        from sqlalchemy import or_, select  # noqa: PLC0415

        from pawn_agent.utils.db import AgentRunWrite, _get_session  # noqa: PLC0415

        ids = [r for r in run_ids if r]
        cond = AgentRunWrite.conversation == conversation
        if ids:
            cond = or_(cond, AgentRunWrite.run_id.in_(ids))
        with _get_session(dsn) as db:
            return [
                _row(r)
                for r in db.scalars(
                    select(AgentRunWrite)
                    .where(cond)
                    .order_by(AgentRunWrite.created_at, AgentRunWrite.id)
                )
            ]
    except Exception as exc:  # noqa: BLE001
        logger.debug("conversation writes not read for %s: %s", conversation, exc)
        return []
