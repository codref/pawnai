"""Triage actions shared by the vault watcher, Matrix, and the HTTP API."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker import effects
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

# The id must look like one (short id or full UUID): these verbs also start
# ordinary sentences ("check the internet for …") that belong to the agent.
_ITEM_ID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{8}"
_COMMAND_RE = re.compile(
    r"^(file|task|later|ignore|mute|unmute|check|done|approve|reject|todo|delete|promote|reopen|remind|track|not_mine)"
    rf"\s+({_ITEM_ID})(?:\s+(.+))?$",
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
        # Inbox v2: move an item into the inbox lane / bring an expired one back.
        "promote",
        "reopen",
        # Inbox v2 phase 4 (impact): someone else's item that affects you.
        "remind",
        "track",
        "not_mine",
    }
)

_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def parse_coworker_command(text: str) -> Optional[tuple[str, str, Optional[str]]]:
    """Parse ``<action> <id> [arg]`` for any action in ``ACTIONS``.

    Returns None unless the second word has the shape of an item id.
    """
    match = _COMMAND_RE.match((text or "").strip())
    if not match:
        return None
    action = match.group(1).lower()
    item_id = match.group(2).lower()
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


# ── single actions ───────────────────────────────────────────────────────────
#
# An action changes the item row and records its label; the note rewrite,
# thread append and label embedding are effects (``effects.py``). Inside
# ``pawn-server serve`` effects are queued and the request returns at once;
# elsewhere they run inline. Blocking work never runs on the event loop.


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
    del registry  # kept for call-site symmetry
    action = (action or "").strip().lower()
    if action not in ACTIONS:
        return f"Unknown action {action!r}."
    item = await asyncio.to_thread(itemdb.get_item, cfg.db_dsn, item_id)
    if item is None:
        return f"No item {item_id}."
    defer = effects.worker_active()
    sink = effects.Sink()
    if action == "approve" and item.get("kind") == "proposal":
        receipt = await _approve_research(cfg, item, sink, store)
    else:
        receipt = await asyncio.to_thread(_apply_sync, cfg, item, action, arg, sink, store)
    await asyncio.to_thread(_finish, cfg, [item], action, surface, sink, store, defer, True)
    return receipt


def _finish(
    cfg: AgentConfig,
    items: list[dict[str, Any]],
    action: str,
    surface: str,
    sink: effects.Sink,
    store: Any,
    defer: bool,
    embed: bool,
) -> None:
    """Labels for *items* (pre-action rows), then run or queue the effects."""
    from pawn_agent.core.emergence.labels import (  # noqa: PLC0415
        drop_item_label,
        labels_enabled,
        record_item_label,
    )

    queue_embed = embed and defer and labels_enabled(cfg)
    for item in items:
        if action == "unmute":
            drop_item_label(cfg, item, ("background",))
            continue
        record_item_label(cfg, item, action, surface=surface, embed=embed and not defer)
        if queue_embed and item.get("kind") != "pulse":
            sink.label_embed(item)
    effects.dispatch(cfg, sink.effects, store, defer=defer)


class _Plan:
    """What a simple action does to one item (shared by single and bulk)."""

    __slots__ = ("fields", "receipt", "suppress", "thread")

    def __init__(
        self,
        receipt: str,
        fields: Optional[dict[str, Any]] = None,
        *,
        suppress: bool = False,
        thread: Optional[tuple[str, str]] = None,
    ) -> None:
        self.receipt = receipt
        self.fields = fields
        self.suppress = suppress
        self.thread = thread  # (heading, line) appended to the item's thread


SIMPLE_ACTIONS = frozenset(
    {
        "file",
        "task",
        "check",
        "todo",
        "done",
        "later",
        "ignore",
        "mute",
        "unmute",
        "promote",
        "reopen",
        "remind",
        "not_mine",
    }
)


def _plan(cfg: AgentConfig, item: dict[str, Any], action: str, arg: Optional[str]) -> _Plan:
    sid = item["short_id"]
    if action == "file":
        return _Plan(f"Filed {sid}.", {"status": "filed"}, thread=("Filed", item.get("text") or ""))
    if action == "task":
        return _Plan(
            f"Task captured for {sid}.",
            {"status": "task"},
            thread=("Open loops", item.get("text") or ""),
        )
    if action in ("check", "todo"):
        # ``todo`` is the old verb: a TODO is now a check on the Day checklist.
        # A non-date argument (the old TODO project) falls back to the next
        # working day.
        from pawn_agent.core.coworker import checks  # noqa: PLC0415

        day = checks.parse_check_day(cfg, arg)
        return _Plan(
            f"Check {sid} on {day}.",
            {
                "status": checks.PLANNED,
                "snooze_until": None,
                "payload": checks.planned_payload(item, day),
            },
        )
    if action == "done":
        from pawn_agent.core.coworker import checks  # noqa: PLC0415

        return _Plan(f"Done {sid}.", {"status": checks.DONE, "payload": checks.done_payload(item)})
    if action == "later":
        until = _parse_until(arg)
        return _Plan(
            f"Snoozed {sid} until {until.date().isoformat()}.",
            {"status": "snoozed", "snooze_until": until},
        )
    if action == "ignore":
        return _Plan(f"Ignored {sid}.", {"status": "dismissed"}, suppress=True)
    if action == "mute":
        return _Plan(f"Muted {sid}.", {"status": "muted", "snooze_until": None})
    if action == "unmute":
        if item.get("status") != "muted":
            return _Plan(f"{sid} is not muted.")
        return _Plan(f"Unmuted {sid}.", {"status": "new"})
    if action == "remind":
        # Someone else's commitment: a check on its due date (if one is set
        # and still ahead), else on the day given, else the next working day.
        from pawn_agent.core.coworker import admission, checks  # noqa: PLC0415

        today = checks.today_local(cfg)
        due = admission._due_date(item.get("due"))
        if arg:
            day = checks.parse_check_day(cfg, arg)
        elif due is not None and due.date().isoformat() >= today:
            day = due.date().isoformat()
        else:
            day = checks.next_working_day(cfg)
        payload = checks.planned_payload(item, day)
        payload["reminded"] = True
        payload.pop("not_mine", None)
        return _Plan(
            f"Reminding you of {sid} on {day}.",
            {
                "status": checks.PLANNED,
                "snooze_until": None,
                "expires_at": None,
                "payload": payload,
            },
        )
    if action == "not_mine":
        from pawn_agent.core.coworker import admission  # noqa: PLC0415

        payload = dict(item.get("payload") or {})
        payload["not_mine"] = True
        payload["not_mine_from"] = item.get("lane")
        payload.pop("reminded", None)
        return _Plan(
            f"{sid} is not your concern: moved to the ledger.",
            {"lane": admission.LEDGER, "expires_at": None, "payload": payload},
        )
    if action in ("promote", "reopen"):
        from pawn_agent.core.coworker import admission  # noqa: PLC0415

        payload = dict(item.get("payload") or {})
        if action == "promote":
            if item.get("lane") == admission.INBOX:
                return _Plan(f"{sid} is already in your inbox.")
            payload.pop("over_budget", None)
            payload["promoted_from"] = item.get("lane")
            return _Plan(
                f"Moved {sid} to your inbox.",
                {
                    "lane": admission.INBOX,
                    "payload": payload,
                    "expires_at": admission.expiry_for(cfg, item, admission.INBOX),
                },
            )
        if item.get("status") != admission.EXPIRED:
            return _Plan(f"{sid} is not expired.")
        payload.pop("expired_at", None)
        payload.pop("expired_by", None)
        return _Plan(
            f"Reopened {sid}.",
            {
                "status": "new",
                "payload": payload,
                "expires_at": admission.expiry_for(
                    cfg, item, str(item.get("lane") or admission.INBOX)
                ),
            },
        )
    raise ValueError(f"not a simple action: {action}")


def _plan_effects(
    sink: effects.Sink,
    item: dict[str, Any],
    updated: Optional[dict[str, Any]],
    plan: _Plan,
) -> None:
    if plan.fields is None:
        return
    if plan.thread is not None:
        sink.thread(item, item.get("thread") or "Inbox", plan.thread[0], plan.thread[1])
    sink.note(updated or item, plan.fields.get("status"))


def _apply_sync(
    cfg: AgentConfig,
    item: dict[str, Any],
    action: str,
    arg: Optional[str],
    sink: effects.Sink,
    store: Any,
) -> str:
    if action in SIMPLE_ACTIONS:
        plan = _plan(cfg, item, action, arg)
        if plan.fields is None:
            return plan.receipt
        if plan.suppress:
            itemdb.add_suppression(cfg.db_dsn, item["fingerprint"])
        updated = itemdb.update_item(cfg.db_dsn, item["id"], **plan.fields)
        _plan_effects(sink, item, updated, plan)
        return plan.receipt

    if action == "delete":
        return _delete_item_record(cfg, item, sink, label=False)

    if action == "track":
        return _track(cfg, item, arg, sink)

    if action in {"approve", "reject"} and item.get("kind") == "task_proposal":
        from pawn_agent.core.coworker import task_proposals  # noqa: PLC0415

        return task_proposals.resolve(cfg, item, action)

    if action == "approve" and item.get("kind") == "people_update":
        return _approve_people_update(cfg, item, sink, store)

    if action == "reject" and item.get("kind") == "people_update":
        updated = itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
        sink.note(updated or item, "dismissed")
        return f"Rejected people update {item['short_id']}."

    if action in {"approve", "reject"} and item.get("kind") == "voice_unknown":
        from pawn_server.core import unknown_voices  # noqa: PLC0415

        receipt = unknown_voices.resolve_item(cfg, item, action, arg)
        fresh = itemdb.get_item(cfg.db_dsn, item["id"]) or item
        sink.note(fresh, fresh.get("status") or "")
        return receipt

    if action in {"approve", "reject"} and item.get("kind") == "pulse_proposal":
        return _resolve_pulse(cfg, item, action, sink)

    if action in {"approve", "reject"} and item.get("kind") in {
        "workflow_action",
        "workflow_proposal",
    }:
        from pawn_server.core.browser import workflows  # noqa: PLC0415
        from pawn_server.core.browser.workflow_followup import continue_chat  # noqa: PLC0415

        # An approved send carries on in the chat that asked for it.
        receipt = workflows.resolve_item(cfg, item, action, follow_up=continue_chat)
        fresh = itemdb.get_item(cfg.db_dsn, item["id"]) or item
        if sink is not None:
            sink.note(fresh, fresh.get("status") or "")
        return receipt

    if action in {"approve", "reject"} and item.get("kind") == "skill_proposal":
        from pawn_agent.core import skill_proposals  # noqa: PLC0415

        receipt = skill_proposals.resolve_item(cfg, item, action, store=store)
        fresh = itemdb.get_item(cfg.db_dsn, item["id"]) or item
        if sink is not None:
            sink.note(fresh, fresh.get("status") or "")
        return receipt

    if action in {"approve", "reject"}:
        return _resolve_proposal(cfg, item, action, sink)

    return f"Unknown action {action!r}."


_TRACK_KINDS = {"commitment": "commitment", "decision": "decision", "open_question": "question"}


def _track(
    cfg: AgentConfig, item: dict[str, Any], subject_id: Optional[str], sink: effects.Sink
) -> str:
    """Track someone else's item as an emergence subject.

    *subject_id* links it to an existing subject; otherwise the ledger subject
    its observation already has is reused, or a new one is created. The item
    is then filed (the subject carries it) and remembered as tracked.
    """
    from pawn_agent.core.coworker.tasks import _linked_subjects, _obs_ids  # noqa: PLC0415
    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

    sid = item["short_id"]
    obs = _obs_ids(item)
    subject: Optional[dict[str, Any]] = None
    if subject_id:
        subject = subj.get_subject(cfg.db_dsn, subject_id)
        if subject is None:
            raise ValueError(f"no subject {subject_id}")
    else:
        linked = [
            s for s in _linked_subjects(cfg.db_dsn, obs) if s["status"] not in ("done", "dismissed")
        ]
        if linked:
            subject = subj.get_subject(cfg.db_dsn, linked[0]["id"])
    created = subject is None
    if subject is None:
        kind = _TRACK_KINDS.get(str(item.get("kind") or ""), "thread")
        fields = {
            k: v
            for k, v in {
                "owner": item.get("owner") or "",
                "due": item.get("due") or "",
                "what": item.get("text") or "",
                "item_id": item["id"],
            }.items()
            if v
        }
        subject = subj.create_subject(
            cfg.db_dsn,
            kind=kind,
            title=" ".join(str(item.get("text") or sid).split())[:200],
            origin="user",
            status="open" if kind in ("commitment", "question") else "active",
            fields=fields,
            source_ref=item.get("source_ref"),
        )
    fields = dict(subject.get("fields") or {})
    if not fields.get("affects_me"):
        fields["affects_me"] = True
        subj.update_subject(cfg.db_dsn, subject["id"], fields=fields)
    for oid in obs:
        subj.link(cfg.db_dsn, oid, subject["id"], role="mentions", linked_by="user")
    subj.add_event(
        cfg.db_dsn, subject["id"], "tracked", diff={"item_id": item["id"]}, causes=obs or None
    )
    payload = dict(item.get("payload") or {})
    payload["tracked_subject"] = subject["id"]
    payload.pop("not_mine", None)
    updated = itemdb.update_item(
        cfg.db_dsn, item["id"], status="filed", expires_at=None, payload=payload
    )
    sink.note(updated or item, "filed")
    verb = "Tracking" if created else "Linked to"
    return f"{verb} {subject['kind']} “{subject['title']}” for {sid}."


async def _approve_research(
    cfg: AgentConfig, item: dict[str, Any], sink: effects.Sink, store: Any
) -> str:
    from pawn_agent.core.coworker.pipeline import _run_research  # noqa: PLC0415

    vault = None
    try:
        vault = await asyncio.to_thread(_store, cfg, store)
    except Exception as exc:
        logger.warning("coworker action has no vault: %s", exc)
    await _run_research(cfg, item, vault)
    updated = await asyncio.to_thread(itemdb.update_item, cfg.db_dsn, item["id"], status="filed")
    sink.note(updated or item, "filed")
    return f"Ran research for {item['short_id']}."


def _resolve_pulse(
    cfg: AgentConfig, item: dict[str, Any], action: str, sink: Optional[effects.Sink]
) -> str:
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
    if sink is not None:
        sink.note(updated or item, status)
    return receipt


def _delete_item_record(
    cfg: AgentConfig,
    item: dict[str, Any],
    sink: effects.Sink,
    *,
    label: bool = True,
    surface: str = "inbox",
    defer: bool = False,
) -> str:
    """Suppress the fingerprint, mark dismissed, and queue the note removal."""
    if label:
        from pawn_agent.core.emergence.labels import (  # noqa: PLC0415
            labels_enabled,
            record_item_label,
        )

        embed = surface != "bulk"
        record_item_label(cfg, item, "delete", surface=surface, embed=embed and not defer)
        if embed and defer and labels_enabled(cfg) and item.get("kind") != "pulse":
            sink.label_embed(item)
    itemdb.add_suppression(cfg.db_dsn, item["fingerprint"])
    itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
    sink.delete_note(item)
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
    """Delete many items (DB now, notes as effects). Must not run on the event loop."""
    defer = effects.worker_active()
    sink = effects.Sink()
    receipts: list[str] = []
    for item_id in target_ids:
        item = itemdb.get_item(cfg.db_dsn, item_id)
        if item is None:
            receipts.append(f"No item {item_id}.")
            continue
        receipts.append(_delete_item_record(cfg, item, sink, surface=surface, defer=defer))
    effects.dispatch(cfg, sink.effects, store, defer=defer)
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

    Resolution and per-item DB work run in a worker thread so long bulk
    deletes do not stall Matrix sync / SSE.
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


def _approve_people_update(
    cfg: AgentConfig, item: dict[str, Any], sink: Optional[effects.Sink], store: Any
) -> str:
    """Apply a proposed People/ note update payload."""
    from pawn_agent.core.people.refresh import apply_people_updates  # noqa: PLC0415

    payload = item.get("payload") or {}
    updates = payload.get("updates") or []
    if not isinstance(updates, list) or not updates:
        return f"People update {item['short_id']} has no payload."
    keys = apply_people_updates(cfg, updates, store=store)
    updated = itemdb.update_item(cfg.db_dsn, item["id"], status="filed")
    if sink is not None:
        sink.note(updated or item, "filed")
    return f"Applied people update {item['short_id']} ({len(keys)} note(s))."


def _resolve_proposal(
    cfg: AgentConfig, item: dict[str, Any], action: str, sink: Optional[effects.Sink]
) -> str:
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
    if sink is not None:
        sink.note(updated or item, status)
    return receipt


# ── bulk ─────────────────────────────────────────────────────────────────────

BULK_ACTIONS = frozenset(
    {
        "file",
        "later",
        "ignore",
        "mute",
        "unmute",
        "check",
        "done",
        "promote",
        "reopen",
        "remind",
        "not_mine",
    }
)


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

    The rows change in one transaction. Bulk labels are recorded without
    embeddings and never trained on, except mute (the importance signal).
    """
    del registry
    action = (action or "").strip().lower()
    if action not in BULK_ACTIONS:
        raise ValueError(f"bulk action must be one of {', '.join(sorted(BULK_ACTIONS))}")
    return await asyncio.to_thread(
        _apply_bulk_sync, cfg, list(ids), action, arg, store, effects.worker_active()
    )


def _apply_bulk_sync(
    cfg: AgentConfig,
    ids: list[str],
    action: str,
    arg: Optional[str],
    store: Any,
    defer: bool,
) -> dict[str, Any]:
    plans: dict[str, _Plan] = {}

    def compute(item: dict[str, Any]) -> Optional[dict[str, Any]]:
        plan = _plan(cfg, item, action, arg)
        plans[item["id"]] = plan
        return plan.fields

    pairs = itemdb.update_items(cfg.db_dsn, ids, compute)
    by_key: dict[str, tuple[dict[str, Any], Optional[dict[str, Any]]]] = {}
    for before, after in pairs:
        by_key[before["id"]] = (before, after)
        by_key[before["short_id"]] = (before, after)

    suppress = [b["fingerprint"] for b, _a in pairs if plans[b["id"]].suppress]
    if suppress:
        itemdb.add_suppressions(cfg.db_dsn, suppress)

    sink = effects.Sink()
    receipts: list[str] = []
    seen: set[str] = set()
    labelled: list[dict[str, Any]] = []
    for raw in ids:
        hit = by_key.get(raw)
        if hit is None:
            receipts.append(f"No item {raw}.")
            continue
        before, after = hit
        receipts.append(plans[before["id"]].receipt)
        if before["id"] in seen:
            continue
        seen.add(before["id"])
        _plan_effects(sink, before, after, plans[before["id"]])
        labelled.append(before)
    # Bulk mutes (Keep top, Mute background) are the importance signal.
    _finish(cfg, labelled, action, "bulk", sink, store, defer, action == "mute")
    return {"count": len(receipts), "receipts": receipts}
