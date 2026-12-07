"""Night job ``task_proposals``: suggest which open items deserve a task.

No model calls. An open decision, commitment or block is suggested when it
keeps coming back (``recurrence`` at least ``RECURRENCE``) or when it sits on
an active goal thread (an ``origin: goal`` thread subject whose slug matches
the item's thread). Each suggestion is a ``task_proposal`` item in the Inbox
(``payload.item_id`` points at the original). Approve in the portal opens the
guided Task chat on the original item; reject dismisses the suggestion. An
item is suggested at most once (``payload.task_proposal_id``).
"""

from __future__ import annotations

import logging
from typing import Any

from pawn_agent.core.coworker import db as itemdb

logger = logging.getLogger(__name__)

KIND = "task_proposal"
CANDIDATE_KINDS = ("decision", "commitment", "block")
RECURRENCE = 2
MAX_PER_NIGHT = 3


def _goal_slugs(dsn: str) -> dict[str, str]:
    """Active goal thread slug → name (empty without the emergence tables)."""
    try:
        from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

        return {
            s["slug"]: s["title"]
            for s in subj.list_subjects(dsn, kinds=("thread",), statuses=("active",))
            if s.get("origin") == "goal"
        }
    except Exception as exc:
        logger.debug("goal threads unavailable: %s", exc)
        return {}


def _why(item: dict[str, Any], goals: dict[str, str]) -> str:
    from pawn_agent.core.emergence.subjects import slugify  # noqa: PLC0415

    reasons = []
    if int(item.get("recurrence") or 0) >= RECURRENCE:
        reasons.append(f"came up {int(item['recurrence']) + 1} times")
    thread = slugify(item.get("thread") or "") if item.get("thread") else ""
    if thread and thread in goals:
        reasons.append(f"on your goal thread “{goals[thread]}”")
    return " and ".join(reasons)


def propose_tasks(cfg: Any, *, limit: int = MAX_PER_NIGHT) -> list[dict[str, Any]]:
    """Create up to *limit* ``task_proposal`` items. Returns them."""
    goals = _goal_slugs(cfg.db_dsn)
    rows = itemdb.list_items(
        cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), lanes=["inbox"], limit=500
    )
    made: list[dict[str, Any]] = []
    for item in sorted(rows, key=lambda r: -int(r.get("recurrence") or 0)):
        if len(made) >= limit:
            break
        payload = dict(item.get("payload") or {})
        if item.get("kind") not in CANDIDATE_KINDS or payload.get("task_proposal_id"):
            continue
        why = _why(item, goals)
        if not why:
            continue
        proposal = itemdb.insert_item(
            cfg.db_dsn,
            source_kind=item["source_kind"],
            source_ref=item["source_ref"],
            kind=KIND,
            text=f"Make a task of: {item.get('text') or ''}",
            owner=item.get("owner"),
            thread=item.get("thread"),
            quote=item.get("quote"),
            reason=f"It {why}.",
            fingerprint=f"taskprop:{item['id']}",
            payload={"item_id": item["id"], "why": why},
        )
        payload["task_proposal_id"] = proposal["id"]
        itemdb.update_item(cfg.db_dsn, item["id"], payload=payload)
        made.append(proposal)
    return made


def resolve(cfg: Any, proposal: dict[str, Any], action: str) -> str:
    """Approve or reject a suggestion (the guided chat itself runs in the portal)."""
    status = "filed" if action == "approve" else "dismissed"
    itemdb.update_item(cfg.db_dsn, proposal["id"], status=status)
    target = str((proposal.get("payload") or {}).get("item_id") or "")
    original = itemdb.get_item(cfg.db_dsn, target) if target else None
    short = original["short_id"] if original else target
    if action == "approve":
        return f"OK: press Task on item {short} (or use the portal) to set it up."
    return f"Dropped the task suggestion for {short}."
