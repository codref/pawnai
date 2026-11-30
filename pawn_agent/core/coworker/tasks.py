"""Guided tasks: an item becomes a tracked commitment or decision.

The portal's **Task** opens a side chat (``origin.kind = "item_task"``). Every
turn carries :func:`item_snapshot`, and the agent runs with
:class:`pawn_agent.core.item_task_profile.ItemTaskProfile`: it asks at most
three short questions (outcome, owner, by when / what "done" looks like),
proposing answers from the context, then calls the ``task_commit`` CliTool,
which lands here in :func:`commit_task`.

A committed task is an emergence subject (``commitment``, or ``decision``
when the item is a decision) linked to the item's observations, with the
agreed outcome as a subject event. The commitments and assumption-watch night
jobs then track it, and it shows on boards. Milestones become Day checks.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pawn_agent.core.coworker import db as itemdb

logger = logging.getLogger(__name__)

TASK_KINDS = ("commitment", "decision")


def _obs_ids(item: dict[str, Any]) -> list[str]:
    payload = item.get("payload") or {}
    ids = [str(payload["observation_id"])] if payload.get("observation_id") else []
    ids += [str(o) for o in payload.get("merged_observation_ids") or [] if o]
    return list(dict.fromkeys(ids))


def _linked_subjects(dsn: str, obs_ids: list[str]) -> list[dict[str, Any]]:
    if not obs_ids:
        return []
    try:
        from sqlalchemy import select  # noqa: PLC0415

        from pawn_agent.utils.db import EmLink, EmSubject, _get_session  # noqa: PLC0415

        with _get_session(dsn) as db:
            rows = db.execute(
                select(EmSubject.id, EmSubject.kind, EmSubject.title, EmSubject.status)
                .join(EmLink, EmLink.subject_id == EmSubject.id)
                .where(EmLink.observation_id.in_(obs_ids))
                .distinct()
            ).all()
        return [{"id": r[0], "kind": r[1], "title": r[2], "status": r[3]} for r in rows]
    except Exception as exc:
        logger.debug("linked subjects unavailable: %s", exc)
        return []


def _session_title(dsn: str, session_id: str) -> str:
    try:
        from pawn_server.core.sessions_api import _load_analyses  # noqa: PLC0415

        a = _load_analyses(dsn, [session_id]).get(session_id)
        return str(getattr(a, "title", "") or "")
    except Exception:
        return ""


def item_snapshot(cfg: Any, item_id: str) -> str:
    """The item as compact text for the guided-task chat (every turn)."""
    item = itemdb.get_item(cfg.db_dsn, item_id)
    if item is None:
        return f"Item {item_id} no longer exists."
    payload = item.get("payload") or {}
    lines = [
        f"Item {item['short_id']} (id {item['id']}, kind {item.get('kind')}, status {item.get('status')})",
        f"Text: {item.get('text') or ''}",
    ]
    for label, key in (
        ("Owner", "owner"),
        ("Due", "due"),
        ("Thread", "thread"),
        ("Quote", "quote"),
        ("Context", "context"),
        ("Why it surfaced", "reason"),
    ):
        if item.get(key):
            lines.append(f"{label}: {item[key]}")
    if item.get("source_kind") == "session" and item.get("source_ref"):
        ref = item["source_ref"]
        title = _session_title(cfg.db_dsn, ref)
        when = f" at {int(float(payload['start_sec']))}s" if payload.get("start_sec") is not None else ""
        lines.append(
            f"Source: session {ref}{f' “{title}”' if title else ''}{when} "
            f"(session_transcript --session-id {ref} for the conversation)"
        )
    elif item.get("source_ref"):
        lines.append(f"Source: {item.get('source_kind')} {item['source_ref']}")
    subjects = _linked_subjects(cfg.db_dsn, _obs_ids(item))
    if subjects:
        lines.append("Already linked to:")
        lines += [f"- {s['kind']} “{s['title']}” ({s['status']}, subject {s['id']})" for s in subjects]
    if payload.get("subject_id"):
        lines.append(f"Already committed as subject {payload['subject_id']}.")
    return "\n".join(lines)


def commit_task(
    cfg: Any,
    item_id: str,
    *,
    title: str,
    outcome: str = "",
    owner: str = "",
    due: str = "",
    done_when: str = "",
    kind: str = "",
    milestones: Optional[list[tuple[str, str]]] = None,
    store: Any = None,
) -> dict[str, Any]:
    """Create the tracked subject, link the evidence, add milestone checks,
    and mark the item ``task``. Returns ``{subject, checks, item}``."""
    from pawn_agent.core.coworker import checks  # noqa: PLC0415
    from pawn_agent.core.coworker.actions import _append, _rewrite_note, _store  # noqa: PLC0415
    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

    item = itemdb.get_item(cfg.db_dsn, item_id)
    if item is None:
        raise ValueError(f"no item {item_id}")
    name = " ".join((title or item.get("text") or "").split())
    if not name:
        raise ValueError("a task needs a title")
    skind = kind if kind in TASK_KINDS else ("decision" if item.get("kind") == "decision" else "commitment")
    fields = {
        k: v
        for k, v in {
            "owner": owner.strip(),
            "due": due.strip(),
            "done_when": done_when.strip(),
            "outcome": outcome.strip(),
            "item_id": item["id"],
        }.items()
        if v
    }
    state = "\n".join(
        line
        for line in (
            f"**Outcome:** {outcome.strip()}" if outcome.strip() else "",
            f"**Owner:** {owner.strip()}" if owner.strip() else "",
            f"**Due:** {due.strip()}" if due.strip() else "",
            f"**Done when:** {done_when.strip()}" if done_when.strip() else "",
        )
        if line
    )
    subject = subj.create_subject(
        cfg.db_dsn,
        kind=skind,
        title=name,
        origin="user",
        status="open" if skind == "commitment" else "active",
        state_md=state or None,
        fields=fields,
        source_ref=item.get("source_ref"),
    )
    obs = _obs_ids(item)
    for oid in obs:
        subj.link(cfg.db_dsn, oid, subject["id"], role="origin", linked_by="user")
    subj.add_event(cfg.db_dsn, subject["id"], "task_agreed", diff=fields, causes=obs or None)

    made: list[dict[str, Any]] = []
    for day, text in milestones or []:
        check = checks.create_check(cfg, f"{name}: {text}" if text else name, day)
        check_payload = dict(check.get("payload") or {})
        check_payload["subject_id"] = subject["id"]
        made.append(itemdb.update_item(cfg.db_dsn, check["id"], payload=check_payload) or check)

    payload = dict(item.get("payload") or {})
    payload["subject_id"] = subject["id"]
    updated = itemdb.update_item(cfg.db_dsn, item["id"], status="task", payload=payload)
    try:
        vault = _store(cfg, store)
        _append(vault, cfg, item.get("thread") or "Inbox", "Open loops", name)
        _rewrite_note(vault, updated or item, status="task")
    except Exception as exc:
        logger.warning("task note update skipped: %s", exc)
    return {"subject": subject, "checks": made, "item": updated}
