"""Triage side effects: run inline, or queue them for the background worker.

A triage action (``actions.apply_action`` / ``apply_bulk``) changes the item
row and records its label. Everything slower is an *effect*:

- ``note``: render the item note from the row (``coworker.item_notes`` decides
  whether the note is kept, created again or removed);
- ``note_delete``: remove a note (``args.key``);
- ``thread_append``: append a line to a thread note (Keep / Task);
- ``label_embed``: embed the item's emergence label.

When :func:`run_effects_loop` runs in this process (``pawn-server serve``),
effects are written to ``coworker_item_effects`` and the request returns at
once; the loop works them, collapsing repeated ``note`` effects per item and
embedding labels in one batch. Anywhere else (CLI, tests, single workers)
they run inline, as before.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import delete, select

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.db import CoworkerItem, CoworkerItemEffect, _get_session

logger = logging.getLogger(__name__)

NOTE = "note"
NOTE_DELETE = "note_delete"
THREAD_APPEND = "thread_append"
LABEL_EMBED = "label_embed"

MAX_ATTEMPTS = 6
_BATCH = 200
_KEEP_DONE = timedelta(days=7)


@dataclass
class Effect:
    effect: str
    item_id: str
    args: dict[str, Any] = field(default_factory=dict)
    # In-memory snapshot of the updated item, used when run inline (the
    # worker re-reads the row instead, so it always renders the latest state).
    item: Optional[dict[str, Any]] = None


class Sink:
    """Collects the effects of one action (or one bulk action)."""

    def __init__(self) -> None:
        self.effects: list[Effect] = []

    def note(self, item: dict[str, Any], status: Optional[str] = None) -> None:
        snap = dict(item)
        if status:
            snap["status"] = status
        self.effects.append(Effect(NOTE, str(item["id"]), {}, snap))

    def delete_note(self, item: dict[str, Any]) -> None:
        key = item.get("note_key")
        if key:
            self.effects.append(Effect(NOTE_DELETE, str(item["id"]), {"key": key}))

    def thread(self, item: dict[str, Any], thread: str, heading: str, line: str) -> None:
        self.effects.append(
            Effect(
                THREAD_APPEND,
                str(item["id"]),
                {"thread": thread, "heading": heading, "line": line},
            )
        )

    def label_embed(self, item: dict[str, Any]) -> None:
        self.effects.append(Effect(LABEL_EMBED, str(item["id"])))


# ── worker state (per process) ────────────────────────────────────────────────

_state: dict[str, Any] = {"active": False, "loop": None, "event": None}


def worker_active() -> bool:
    """True while :func:`run_effects_loop` runs in this process."""
    return bool(_state["active"])


def _kick() -> None:
    loop, event = _state["loop"], _state["event"]
    if loop is None or event is None:
        return
    try:
        loop.call_soon_threadsafe(event.set)
    except RuntimeError:
        pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ── dispatch ──────────────────────────────────────────────────────────────────


def dispatch(cfg: Any, effects: list[Effect], store: Any = None, *, defer: bool) -> None:
    """Queue *effects* for the worker (``defer``) or run them now."""
    if not effects:
        return
    if defer:
        try:
            enqueue(cfg.db_dsn, effects)
            _kick()
            return
        except Exception as exc:  # noqa: BLE001 — fall back to doing it now
            logger.warning("item effects not queued (%s); running inline", exc)
    run_inline(cfg, effects, store)


def enqueue(dsn: str, effects: list[Effect]) -> None:
    now = _now()
    with _get_session(dsn) as db:
        for eff in effects:
            db.add(
                CoworkerItemEffect(
                    item_id=eff.item_id,
                    effect=eff.effect,
                    args=eff.args or None,
                    attempts=0,
                    created_at=now,
                    next_at=now,
                )
            )


def run_inline(cfg: Any, effects: list[Effect], store: Any = None) -> None:
    errors = execute(cfg, effects, store=store, refetch=False)
    for eff, err in zip(effects, errors):
        if err:
            logger.warning("item effect %s for %s failed: %s", eff.effect, eff.item_id, err)


# ── execution ────────────────────────────────────────────────────────────────


class _LazyStore:
    def __init__(self, cfg: Any, store: Any) -> None:
        self._cfg = cfg
        self._store = store
        self._failed = False

    def get(self) -> Any:
        if self._store is None and not self._failed:
            try:
                from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

                self._store = vault_store_from_config(self._cfg)
            except Exception as exc:  # noqa: BLE001
                logger.warning("item effects have no vault: %s", exc)
                self._failed = True
        return self._store


def execute(
    cfg: Any, effects: list[Effect], *, store: Any = None, refetch: bool = True
) -> list[Optional[str]]:
    """Run *effects*; returns one error string (or None) per effect.

    ``note`` effects collapse to the last one per item. ``label_embed`` runs
    as one batch. With ``refetch`` the item row is read again (worker mode);
    otherwise the in-memory snapshot is rendered (inline mode).
    """
    vault = _LazyStore(cfg, store)
    errors: list[Optional[str]] = [None] * len(effects)

    last_note: dict[str, int] = {}
    for i, eff in enumerate(effects):
        if eff.effect == NOTE:
            last_note[eff.item_id] = i

    embed_idx = [i for i, eff in enumerate(effects) if eff.effect == LABEL_EMBED]
    if embed_idx:
        try:
            from pawn_agent.core.emergence.labels import embed_item_labels  # noqa: PLC0415

            embed_item_labels(cfg, [effects[i].item_id for i in embed_idx])
        except Exception as exc:  # noqa: BLE001
            for i in embed_idx:
                errors[i] = str(exc)

    for i, eff in enumerate(effects):
        try:
            if eff.effect == NOTE:
                if last_note.get(eff.item_id) != i:
                    continue  # a later note effect for this item wins
                item = itemdb.get_item(cfg.db_dsn, eff.item_id) if refetch else eff.item
                if item is None:
                    item = eff.item
                if item is not None:
                    sync_note(cfg, vault.get(), item)
            elif eff.effect == NOTE_DELETE:
                _delete_note_key(cfg, vault.get(), str(eff.args.get("key") or ""))
            elif eff.effect == THREAD_APPEND:
                from pawn_agent.core.coworker.actions import _append  # noqa: PLC0415

                _append(
                    vault.get(),
                    cfg,
                    str(eff.args.get("thread") or "Inbox"),
                    str(eff.args.get("heading") or ""),
                    str(eff.args.get("line") or ""),
                )
            elif eff.effect == LABEL_EMBED:
                pass  # done above, as one batch
            else:
                errors[i] = f"unknown effect {eff.effect!r}"
        except Exception as exc:  # noqa: BLE001
            errors[i] = str(exc) or exc.__class__.__name__
    return errors


def note_mode(cfg: Any) -> str:
    mode = str(getattr(getattr(cfg, "coworker", None), "item_notes", "all") or "all")
    return mode if mode in {"all", "open", "none"} else "all"


def keeps_note(cfg: Any, status: str, lane: str = "inbox") -> bool:
    """Whether an item in *status* / *lane* has a vault note.

    ``all`` keeps every note. ``open`` keeps open and planned items, except
    ledger and feed items, which never ask for a decision. ``none`` keeps none.
    """
    mode = note_mode(cfg)
    if mode == "all":
        return True
    if mode == "none":
        return False
    return status in itemdb.ACTIVE_STATUSES and lane not in {"ledger", "feed"}


def sync_note(cfg: Any, vault: Any, item: dict[str, Any]) -> None:
    """Make the item's vault note match the row, under ``coworker.item_notes``."""
    if vault is None:
        return
    from pawn_agent.core.coworker.actions import _rewrite_note, item_note_key  # noqa: PLC0415

    status = str(item.get("status") or "new")
    payload = dict(item.get("payload") or {})
    key = item.get("note_key")
    if keeps_note(cfg, status, str(item.get("lane") or "inbox")):
        if not key and payload.get("note_pruned"):
            # Closed under ``open`` and reopened: write its note again.
            created = _parse_dt(item.get("created_at"))
            key = item_note_key(
                cfg, short_id=item["short_id"], text=item.get("text") or "", created_at=created
            )
            payload.pop("note_pruned", None)
            item = {**item, "note_key": key, "payload": payload}
            itemdb.update_item(cfg.db_dsn, item["id"], note_key=key, payload=payload)
        _rewrite_note(vault, item, status=status)
        return
    if key:
        _delete_note_key(cfg, vault, key)
        payload["note_pruned"] = True
        itemdb.update_item(cfg.db_dsn, item["id"], note_key=None, payload=payload)


def _delete_note_key(cfg: Any, vault: Any, key: str) -> None:
    if not key or vault is None:
        return
    vault.delete(key)
    try:
        from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

        delete_source(cfg.db_dsn, key)
    except Exception as exc:  # noqa: BLE001
        logger.debug("item knowledge index delete skipped: %s", exc)


def _parse_dt(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


# ── worker ───────────────────────────────────────────────────────────────────


def drain(cfg: Any, *, store: Any = None, limit: int = _BATCH) -> int:
    """Work one batch of queued effects. Returns how many rows were handled."""
    now = _now()
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItemEffect)
            .where(CoworkerItemEffect.done_at.is_(None), CoworkerItemEffect.next_at <= now)
            .order_by(CoworkerItemEffect.id)
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()
        if not rows:
            return 0
        effects = [Effect(r.effect, r.item_id, dict(r.args or {})) for r in rows]
        errors = execute(cfg, effects, store=store, refetch=True)
        done = _now()
        for row, err in zip(rows, errors):
            if err is None:
                row.done_at = done
                row.last_error = None
                continue
            row.attempts = int(row.attempts or 0) + 1
            row.last_error = err[:2000]
            if row.attempts >= MAX_ATTEMPTS:
                row.done_at = done  # give up; the error stays on the row
                logger.warning(
                    "item effect %s gave up after %s tries: %s", row.id, row.attempts, err
                )
            else:
                row.next_at = done + timedelta(seconds=min(600, 5 * 2**row.attempts))
        return len(rows)


def prune_done(dsn: str) -> int:
    cutoff = _now() - _KEEP_DONE
    with _get_session(dsn) as db:
        res = db.execute(
            delete(CoworkerItemEffect).where(
                CoworkerItemEffect.done_at.is_not(None), CoworkerItemEffect.done_at < cutoff
            )
        )
        return int(getattr(res, "rowcount", 0) or 0)


def backlog(dsn: str) -> int:
    from sqlalchemy import func  # noqa: PLC0415

    with _get_session(dsn) as db:
        return int(
            db.scalar(
                select(func.count())
                .select_from(CoworkerItemEffect)
                .where(CoworkerItemEffect.done_at.is_(None))
            )
            or 0
        )


def queue_note_reconcile(cfg: Any) -> int:
    """Under ``item_notes: open|none``, queue removal of closed items' notes."""
    if note_mode(cfg) == "all":
        return 0
    with _get_session(cfg.db_dsn) as db:
        rows = db.execute(
            select(CoworkerItem.id, CoworkerItem.status, CoworkerItem.lane).where(
                CoworkerItem.note_key.is_not(None)
            )
        ).all()
    ids = [i for i, status, lane in rows if not keeps_note(cfg, status, lane or "inbox")]
    if ids:
        enqueue(cfg.db_dsn, [Effect(NOTE, i) for i in ids])
    return len(ids)


async def run_effects_loop(cfg: Any, *, interval_s: float = 2.0) -> None:
    """Work queued triage effects (``pawn-server serve``)."""
    if not getattr(getattr(cfg, "coworker", None), "enabled", False):
        return
    _state.update(active=True, loop=asyncio.get_running_loop(), event=asyncio.Event())
    event: asyncio.Event = _state["event"]
    logger.info("item effects worker started (item_notes=%s)", note_mode(cfg))
    try:
        try:
            queued = await asyncio.to_thread(queue_note_reconcile, cfg)
            if queued:
                logger.info("item notes: %s closed item note(s) queued for removal", queued)
        except Exception as exc:  # noqa: BLE001
            logger.warning("item note reconcile skipped: %s", exc)
        ticks = 0
        while True:
            try:
                handled = await asyncio.to_thread(drain, cfg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — db hiccup: next pass
                logger.warning("item effects: %s", exc)
                handled = 0
            if handled:
                continue
            ticks += 1
            if ticks % 1800 == 0:  # about hourly when idle
                try:
                    await asyncio.to_thread(prune_done, cfg.db_dsn)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("item effects prune skipped: %s", exc)
            event.clear()
            try:
                await asyncio.wait_for(event.wait(), timeout=interval_s)
            except asyncio.TimeoutError:
                pass
    finally:
        _state.update(active=False, loop=None, event=None)
