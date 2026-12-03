"""Triage actions shared by the vault watcher, Matrix, and the HTTP API."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker.notes import (
    append_thread_entry,
    parse_item_note,
    render_item_note,
    thread_note_key,
)
from pawn_agent.utils.config import AgentConfig
from pawn_core.goals import slugify
from pawn_core.vault_config import vault_store_from_config

logger = logging.getLogger(__name__)

_COMMAND_RE = re.compile(
    r"^(file|task|later|ignore|mute|unmute|check|done|approve|reject|todo|delete)\s+(\S+)(?:\s+(.+))?$",
    re.IGNORECASE,
)

ACTIONS = frozenset(
    {
        "file",
        "task",
        "later",
        "ignore",
        "mute",
        "unmute",
        "check",
        "done",
        "approve",
        "reject",
        "todo",
        "delete",
    }
)

_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def parse_coworker_command(text: str) -> Optional[tuple[str, str, Optional[str]]]:
    """Parse ``<action> <id> [arg]`` for any action in ``ACTIONS``."""
    match = _COMMAND_RE.match((text or "").strip())
    if not match:
        return None
    action = match.group(1).lower()
    item_id = match.group(2).strip()
    arg = (match.group(3) or "").strip() or None
    return action, item_id, arg


def _store(cfg: AgentConfig, store: Any) -> Any:
    if store is not None:
        return store
    return vault_store_from_config(cfg)


def _existing_note_fields(store: Any, key: str) -> dict[str, str]:
    """Keep ``opened_at`` / source fields across triage rewrites."""
    out = {"opened_at": "", "source_kind": "", "source_ref": ""}
    try:
        text = store.read(key)
    except Exception:
        return out
    try:
        parsed = parse_item_note(text)
    except ValueError:
        return out
    out["opened_at"] = str(parsed.get("opened_at") or "").strip()
    out["source_kind"] = str(parsed.get("source_kind") or "").strip()
    out["source_ref"] = str(parsed.get("source_ref") or "").strip()
    return out


def _rewrite_note(store: Any, item: dict[str, Any], *, status: str, action: str = "") -> None:
    key = item.get("note_key")
    if not key or store is None:
        return
    existing = _existing_note_fields(store, key)
    source_kind = (item.get("source_kind") or existing["source_kind"] or "").strip()
    source_ref = (item.get("source_ref") or existing["source_ref"] or "").strip()
    body = render_item_note(
        item_id=item["id"],
        short_id=item["short_id"],
        status=status,
        kind=item.get("kind") or "",
        text=item.get("text") or "",
        thread=item.get("thread") or "",
        context=item.get("context") or "",
        quote=item.get("quote") or "",
        source_kind=source_kind,
        source_ref=source_ref,
        reason=item.get("reason") or "",
        interrupt=bool(item.get("interrupt")),
        action=action,
        opened_at=existing["opened_at"],
        start_sec=(item.get("payload") or {}).get("start_sec"),
    )
    store.write(key, body)


def _delete_note(store: Any, item: dict[str, Any], *, dsn: str = "") -> None:
    key = item.get("note_key")
    if not key or store is None:
        return
    try:
        store.delete(key)
    except Exception as exc:
        logger.warning("could not delete item note %s: %s", key, exc)
    if dsn:
        try:
            from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

            delete_source(dsn, key)
        except Exception as exc:
            logger.debug("item knowledge index delete skipped: %s", exc)


def _append(store: Any, cfg: AgentConfig, thread: str, heading: str, line: str) -> None:
    if not thread or store is None:
        return
    key = thread_note_key(cfg.coworker.threads_dir, thread)
    try:
        existing = store.read(key)
    except Exception:
        existing = ""
    store.write(key, append_thread_entry(existing, heading=heading, line=line, title=thread))


def _task_stem(title: str) -> str:
    cleaned = _UNSAFE.sub(" ", title or "").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    if len(cleaned) > 80:
        cleaned = cleaned[:80].strip()
    return cleaned or "task"


async def apply_action(
    cfg: AgentConfig,
    item_id: str,
    action: str,
    arg: Optional[str] = None,
    *,
    registry: Any = None,
    store: Any = None,
    surface: str = "inbox",
) -> str:
    """Apply a triage action. Returns a one-line receipt.

    ``surface`` (inbox | matrix | note | chat) is recorded on the emergence
    label the action implies.
    """
    action = (action or "").strip().lower()
    if action not in ACTIONS:
        return f"Unknown action {action!r}."
    item = itemdb.get_item(cfg.db_dsn, item_id)
    if item is None:
        return f"No item {item_id}."
    receipt = await _apply(cfg, item, action, arg, registry=registry, store=store)
    from pawn_agent.core.emergence.labels import (  # noqa: PLC0415
        drop_item_label,
        record_item_label,
    )

    if action == "unmute":
        await asyncio.to_thread(drop_item_label, cfg, item, ("background",))
    else:
        await asyncio.to_thread(
            record_item_label,
            cfg,
            item,
            action,
            surface=surface,
            # Bulk mutes (Keep top, Mute background) are the importance signal.
            embed=surface != "bulk" or action == "mute",
        )
    return receipt


async def _apply(
    cfg: AgentConfig,
    item: dict[str, Any],
    action: str,
    arg: Optional[str],
    *,
    registry: Any,
    store: Any,
) -> str:
    vault = None
    try:
        vault = _store(cfg, store)
    except Exception as exc:
        logger.warning("coworker action has no vault: %s", exc)

    if action == "file":
        _append(vault, cfg, item.get("thread") or "Inbox", "Filed", item.get("text") or "")
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="filed")
        _rewrite_note(vault, updated or item, status="filed")
        return f"Filed {item['short_id']}."

    if action == "task":
        _append(vault, cfg, item.get("thread") or "Inbox", "Open loops", item.get("text") or "")
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="task")
        _rewrite_note(vault, updated or item, status="task")
        return f"Task captured for {item['short_id']}."

    if action in ("check", "todo"):
        # ``todo`` is the old verb: a TODO is now a check on the Day checklist.
        # A non-date argument (the old TODO project) falls back to the next
        # working day.
        from pawn_agent.core.coworker import checks  # noqa: PLC0415

        day = checks.parse_check_day(cfg, arg)
        updated = itemdb.update_item(
            cfg.db_dsn,
            item["id"],
            status=checks.PLANNED,
            snooze_until=None,
            payload=checks.planned_payload(item, day),
        )
        _rewrite_note(vault, updated or item, status=checks.PLANNED)
        return f"Check {item['short_id']} on {day}."

    if action == "done":
        from pawn_agent.core.coworker import checks  # noqa: PLC0415

        updated = itemdb.update_item(
            cfg.db_dsn, item["id"], status=checks.DONE, payload=checks.done_payload(item)
        )
        _rewrite_note(vault, updated or item, status=checks.DONE)
        return f"Done {item['short_id']}."

    if action == "later":
        until = _parse_until(arg)
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="snoozed", snooze_until=until)
        _rewrite_note(vault, updated or item, status="snoozed")
        return f"Snoozed {item['short_id']} until {until.date().isoformat()}."

    if action == "ignore":
        itemdb.add_suppression(cfg.db_dsn, item["fingerprint"])
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
        _rewrite_note(vault, updated or item, status="dismissed")
        return f"Ignored {item['short_id']}."

    if action == "mute":
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="muted", snooze_until=None)
        _rewrite_note(vault, updated or item, status="muted")
        return f"Muted {item['short_id']}."

    if action == "unmute":
        if item.get("status") != "muted":
            return f"{item['short_id']} is not muted."
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="new")
        _rewrite_note(vault, updated or item, status="new")
        return f"Unmuted {item['short_id']}."

    if action == "delete":
        return _delete_item_record(cfg, item, vault, label=False)

    if action == "approve" and item.get("kind") == "proposal":
        from pawn_agent.core.coworker.pipeline import _run_research  # noqa: PLC0415

        await _run_research(cfg, item, vault)
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="filed")
        _rewrite_note(vault, updated or item, status="filed")
        return f"Ran research for {item['short_id']}."

    if action in {"approve", "reject"} and item.get("kind") == "task_proposal":
        from pawn_agent.core.coworker import task_proposals  # noqa: PLC0415

        return task_proposals.resolve(cfg, item, action)

    if action == "approve" and item.get("kind") == "people_update":
        return await _approve_people_update(cfg, item, vault)

    if action == "reject" and item.get("kind") == "people_update":
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
        _rewrite_note(vault, updated or item, status="dismissed")
        return f"Rejected people update {item['short_id']}."

    if action in {"approve", "reject"} and item.get("kind") == "pulse_proposal":
        return _resolve_pulse(cfg, item, action, vault)

    if action in {"approve", "reject"}:
        return _resolve_proposal(cfg, item, action, vault)

    return f"Unknown action {action!r}."


def _resolve_pulse(cfg: AgentConfig, item: dict[str, Any], action: str, vault: Any) -> str:
    """Approve or reject a proposed pulse, or a changed recipe hash for one."""
    from pawn_server.core import pulses  # noqa: PLC0415

    payload = item.get("payload") or {}
    pulse_id = str(payload.get("pulse_id") or "")
    try:
        current = pulses.get_pulse(cfg.db_dsn, pulse_id)
        wanted = str(payload.get("sha256") or "")
        if wanted and wanted not in (current["sha256"], current["pending_sha256"]):
            raise pulses.PulseError("the recipe changed again since this was proposed")
        if action == "approve":
            view = pulses.approve_pulse(cfg.db_dsn, pulse_id)
            receipt, status = f"Pulse {view['name']} is on ({view['schedule']}).", "filed"
        else:
            if current["pending_sha256"] and current["status"] != "proposed":
                pulses.set_status(cfg.db_dsn, pulse_id, "paused", "the changed recipe was rejected")
                receipt = f"Kept pulse {current['name']} paused; the change was rejected."
            else:
                pulses.set_status(cfg.db_dsn, pulse_id, "rejected")
                receipt = f"Rejected pulse {current['name']}."
            status = "dismissed"
    except pulses.PulseError as exc:
        receipt, status = f"Pulse {item['short_id']} is stale ({exc}); closed it.", "dismissed"
    updated = itemdb.update_item(cfg.db_dsn, item["id"], status=status)
    _rewrite_note(vault, updated or item, status=status)
    return receipt


def _delete_item_record(
    cfg: AgentConfig,
    item: dict[str, Any],
    vault: Any,
    *,
    label: bool = True,
    surface: str = "inbox",
) -> str:
    """Sync delete: suppress fingerprint, mark dismissed, remove vault note."""
    if label:
        from pawn_agent.core.emergence.labels import record_item_label  # noqa: PLC0415

        record_item_label(cfg, item, "delete", surface=surface, embed=surface != "bulk")
    itemdb.add_suppression(cfg.db_dsn, item["fingerprint"])
    itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
    _delete_note(vault, item, dsn=cfg.db_dsn)
    return f"Deleted {item['short_id']}."


def _resolve_delete_ids(
    cfg: AgentConfig,
    *,
    ids: Optional[list[str]],
    all_open: bool,
    statuses: Optional[list[str]],
    kind: Optional[str],
    q: Optional[str],
) -> list[str]:
    """Resolve bulk-delete targets (DB only; safe to run in a worker thread)."""
    if all_open:
        # None → open defaults; [] → no status filter; else explicit list.
        if statuses is None:
            status_arg: Optional[list[str]] = list(itemdb.OPEN_STATUSES)
        elif len(statuses) == 0:
            status_arg = None
        else:
            status_arg = statuses
        return itemdb.list_item_ids(
            cfg.db_dsn,
            statuses=status_arg,
            kind=kind,
            q=q,
        )
    if not ids:
        return []
    # Resolve short_ids to canonical ids via get_item.
    seen: set[str] = set()
    target_ids: list[str] = []
    for raw in ids:
        item = itemdb.get_item(cfg.db_dsn, raw)
        if item and item["id"] not in seen:
            seen.add(item["id"])
            target_ids.append(item["id"])
    return target_ids


def _delete_items_blocking(
    cfg: AgentConfig,
    target_ids: list[str],
    store: Any = None,
    surface: str = "inbox",
) -> list[str]:
    """Delete many items synchronously (DB + S3). Must not run on the event loop."""
    vault = None
    try:
        vault = _store(cfg, store)
    except Exception as exc:
        logger.warning("coworker bulk delete has no vault: %s", exc)
    receipts: list[str] = []
    for item_id in target_ids:
        item = itemdb.get_item(cfg.db_dsn, item_id)
        if item is None:
            receipts.append(f"No item {item_id}.")
            continue
        receipts.append(_delete_item_record(cfg, item, vault, surface=surface))
    return receipts


async def delete_items(
    cfg: AgentConfig,
    *,
    ids: Optional[list[str]] = None,
    all_open: bool = False,
    statuses: Optional[list[str]] = None,
    kind: Optional[str] = None,
    q: Optional[str] = None,
    registry: Any = None,
    store: Any = None,
    surface: str = "inbox",
) -> dict[str, Any]:
    """Delete many items. Returns ``{deleted, receipts}``.

    One explicit id is a deliberate reject on ``surface``; anything larger
    (Delete all, multi-select) is labelled ``bulk`` and not trained on.

    Resolution and per-item DB/S3 work run in a worker thread so long bulk
    deletes (plugin flushClosed batches) do not stall Matrix sync / SSE.
    """
    del registry  # unused; kept for call-site symmetry with apply_action
    target_ids = await asyncio.to_thread(
        _resolve_delete_ids,
        cfg,
        ids=ids,
        all_open=all_open,
        statuses=statuses,
        kind=kind,
        q=q,
    )
    label_surface = surface if (not all_open and len(target_ids) == 1) else "bulk"
    receipts = await asyncio.to_thread(
        _delete_items_blocking, cfg, target_ids, store, surface=label_surface
    )
    return {"deleted": len(target_ids), "receipts": receipts}


def item_note_key(
    cfg: AgentConfig, *, short_id: str, text: str, created_at: Optional[datetime] = None
) -> str:
    """Readable vault key for a new item note."""
    day = (created_at or datetime.now(timezone.utc)).date().isoformat()
    slug = slugify(" ".join((text or "").split())[:40])
    if slug == "thread":
        slug = "item"
    folder = cfg.coworker.items_dir.strip("/")
    return f"{folder}/{day}-{slug}-{short_id}.md"


def _parse_until(arg: Optional[str]) -> datetime:
    now = datetime.now(timezone.utc)
    if arg:
        text = arg.strip()
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(text, fmt)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc)
            except ValueError:
                continue
    return now + timedelta(days=1)


async def _approve_people_update(cfg: AgentConfig, item: dict[str, Any], vault: Any) -> str:
    """Apply a proposed People/ note update payload."""
    from pawn_agent.core.people.refresh import apply_people_updates  # noqa: PLC0415

    payload = item.get("payload") or {}
    updates = payload.get("updates") or []
    if not isinstance(updates, list) or not updates:
        return f"People update {item['short_id']} has no payload."
    keys = apply_people_updates(cfg, updates, store=vault)
    updated = itemdb.update_item(cfg.db_dsn, item["id"], status="filed")
    _rewrite_note(vault, updated or item, status="filed")
    return f"Applied people update {item['short_id']} ({len(keys)} note(s))."


def _resolve_proposal(cfg: AgentConfig, item: dict[str, Any], action: str, vault: Any) -> str:
    payload = item.get("payload") or {}
    proposal_id = str(payload.get("proposal_id") or "")
    if item.get("kind") != "schedule_proposal" or not proposal_id:
        return f"{item['short_id']} is not a schedule proposal."
    from pawn_agent.core.scheduler import AgentSchedulerService  # noqa: PLC0415

    service = AgentSchedulerService(
        cfg.db_dsn, default_timezone=cfg.agent_scheduler.default_timezone
    )
    verb = "Approved" if action == "approve" else "Rejected"
    try:
        if action == "approve":
            service.approve_proposal(proposal_id, reviewed_by="coworker")
            status = "filed"
        else:
            service.reject_proposal(proposal_id, reviewed_by="coworker")
            status = "dismissed"
        receipt = f"{verb} schedule {item['short_id']}."
    except ValueError as exc:
        reason = str(exc)
        if not (reason.startswith("Unknown proposal") or reason.startswith("Proposal is already")):
            # E.g. the proposed payload no longer validates: keep the item open.
            return f"Could not {action} schedule {item['short_id']}: {reason}"
        # The proposal is gone or was already resolved elsewhere (CLI, another
        # tab): the item is stale, so close it instead of failing every click.
        status = "dismissed"
        receipt = f"Schedule {item['short_id']} is stale ({reason}); closed it."
    updated = itemdb.update_item(cfg.db_dsn, item["id"], status=status)
    _rewrite_note(vault, updated or item, status=status)
    return receipt


BULK_ACTIONS = frozenset({"file", "later", "ignore", "mute", "unmute", "check", "done"})


async def apply_bulk(
    cfg: AgentConfig,
    ids: list[str],
    action: str,
    arg: Optional[str] = None,
    *,
    registry: Any = None,
    store: Any = None,
) -> dict[str, Any]:
    """Apply one reversible triage action to many items (surface ``bulk``).

    Bulk labels are recorded without embeddings and never trained on.
    """
    action = (action or "").strip().lower()
    if action not in BULK_ACTIONS:
        raise ValueError(f"bulk action must be one of {', '.join(sorted(BULK_ACTIONS))}")
    receipts: list[str] = []
    for item_id in ids:
        receipts.append(
            await apply_action(
                cfg, item_id, action, arg, registry=registry, store=store, surface="bulk"
            )
        )
    return {"count": len(receipts), "receipts": receipts}
