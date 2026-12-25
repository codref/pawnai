"""Admission: which lane a coworker item belongs in.

Pawn has one user. The Inbox only holds what that user can act on; the rest
is still stored and searchable, but does not ask for a decision.

| Lane | Gets |
|---|---|
| ``inbox`` | Items owned by ``coworker.me``; unowned commitments and blocks; manual checks; anything not matched below |
| ``approvals`` | Proposals: schedule, pulse, task, people updates, research follow-ups |
| ``watch`` | Someone else's item that touches the user (names them, or is on a goal thread) |
| ``ledger`` | Someone else's item that does not; unowned decisions and questions; unknown speakers |
| ``feed`` | Pulse alerts that do not ask to interrupt |
| ``fold`` | Would be ``inbox``, but today's budget is used ("below the fold") |

Items in ``coworker.inbox.expire_lanes`` get ``expires_at`` and become
``expired`` when untouched past it; a topic that returns after expiring or
being muted is marked ``mentions`` and boosted (phase 2).

See docs/plans/INBOX_V2.md (phase 1) and docs/COWORKER.md#lanes.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

INBOX = "inbox"
APPROVALS = "approvals"
WATCH = "watch"
LEDGER = "ledger"
FEED = "feed"
FOLD = "fold"
LANES = (INBOX, APPROVALS, WATCH, LEDGER, FEED, FOLD)
EXPIRED = "expired"
# Closed statuses a returning topic is matched against.
RESURFACE_FROM = ("expired", "muted")
# Lanes whose items may interrupt (notify) and show in Today.md / ``/inbox``.
ACTION_LANES = (INBOX, APPROVALS)

PROPOSAL_KINDS = frozenset(
    {
        "schedule_proposal",
        "pulse_proposal",
        "task_proposal",
        "people_update",
        "proposal",
        "skill_proposal",
        "workflow_action",
        "workflow_proposal",
        "voice_unknown",
    }
)
# Unowned items of these kinds are still the user's to act on.
UNOWNED_MINE = frozenset({"commitment", "block"})
_SPEAKER = re.compile(r"^speaker[_ ]?\d+$", re.IGNORECASE)


def me_names(cfg: Any) -> list[str]:
    names = getattr(getattr(cfg, "coworker", None), "me", None) or []
    return [str(n).strip() for n in names if str(n or "").strip()]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[\w'-]+", (text or "").lower()))


def is_me(owner: str, names: Iterable[str]) -> bool:
    """True when *owner* is one of the user's names (whole words, any case).

    "Davide", "davide rossi" and "Davide and Paul" all match ``["Davide"]``.
    """
    owner = (owner or "").strip().lower()
    if not owner:
        return False
    words = _words(owner)
    for name in names:
        name = name.strip().lower()
        if not name:
            continue
        if owner == name:
            return True
        parts = _words(name)
        if parts and parts <= words:
            return True
    return False


def names_me(fields: dict[str, Any], names: Iterable[str]) -> bool:
    text = " ".join(str(fields.get(k) or "") for k in ("text", "quote", "context"))
    words = _words(text)
    for name in names:
        parts = _words(name)
        if parts and parts <= words:
            return True
    return False


def route(fields: dict[str, Any], cfg: Any = None) -> str:
    """The lane for a new item (*fields* as passed to ``insert_item``).

    Without *cfg* (or without ``coworker.me``) ownership cannot be judged, so
    owned items stay in the inbox: nothing is hidden by mistake.
    """
    kind = str(fields.get("kind") or "")
    source_kind = str(fields.get("source_kind") or "")
    if kind in PROPOSAL_KINDS:
        return APPROVALS
    if kind == "pulse" or source_kind == "pulse":
        return INBOX if fields.get("interrupt") else FEED
    if source_kind in {"manual", "schedule"}:
        return INBOX
    names = me_names(cfg) if cfg is not None else []
    owner = str(fields.get("owner") or "").strip()
    if not owner:
        if kind in UNOWNED_MINE or not names or names_me(fields, names):
            return INBOX
        return LEDGER
    if _SPEAKER.match(owner):
        return LEDGER if names else INBOX
    if not names or is_me(owner, names):
        return INBOX
    if names_me(fields, names) or str(fields.get("thread") or "").strip():
        return WATCH
    return LEDGER


# ── backfill ──────────────────────────────────────────────────────────────────


def reroute_open(cfg: Any, *, apply: bool = False) -> dict[str, Any]:
    """Route every open item again. Returns ``{moves: {"inbox→ledger": n}, changed}``.

    With ``apply`` the lanes are written; statuses are never touched.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    moves: dict[str, int] = {}
    changed = 0
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(CoworkerItem.status.in_(itemdb.OPEN_STATUSES))
        ).all()
        for row in rows:
            have = row.lane or INBOX
            # The budget's and the user's own choices stand: below-the-fold
            # items and promoted items keep their lane.
            if have == FOLD or (row.payload or {}).get("promoted_from"):
                moves[have] = moves.get(have, 0) + 1
                continue
            want = route(itemdb.item_dict(row), cfg)
            key = f"{have}→{want}" if have != want else want
            moves[key] = moves.get(key, 0) + 1
            if have != want:
                changed += 1
                if apply:
                    row.lane = want
        if not apply:
            db.rollback()
    return {"moves": dict(sorted(moves.items())), "changed": changed, "applied": apply}


# ── schedule proposals ────────────────────────────────────────────────────────


def proposal_fingerprint(action: str, payload: dict[str, Any], schedule_id: Optional[str]) -> str:
    """Same proposal, whatever its exact time: action + target + name + prompt.

    Agents retry a "create X once at 15:52" a minute later as "15:53"; both
    map to one fingerprint so the newer one replaces the older.
    """
    name = " ".join(str(payload.get("name") or "").lower().split())
    prompt = " ".join(str(payload.get("prompt") or "").lower().split())[:300]
    raw = f"schedule|{action}|{schedule_id or ''}|{name}|{prompt}"
    return hashlib.sha256(raw.encode()).hexdigest()


def supersede_proposals(cfg: Any, fingerprint_value: str, *, keep_proposal_id: str) -> int:
    """Close open schedule-proposal items with this fingerprint (older copies).

    Their proposals, when still pending, are rejected as superseded. Returns
    how many items were closed.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import (  # noqa: PLC0415
        AgentScheduleProposal,
        CoworkerItem,
        _get_session,
    )

    closed: list[dict[str, Any]] = []
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.kind == "schedule_proposal",
                CoworkerItem.fingerprint == fingerprint_value,
                CoworkerItem.status.in_(itemdb.OPEN_STATUSES),
            )
        ).all()
        for row in rows:
            payload = dict(row.payload or {})
            old_id = str(payload.get("proposal_id") or "")
            if old_id == keep_proposal_id:
                continue
            if old_id:
                prop = db.get(AgentScheduleProposal, old_id)
                if prop is not None and prop.status == "proposed":
                    prop.status = "rejected"
                    prop.reviewed_by = "superseded"
                    prop.reviewed_at = itemdb._now()
            payload["superseded_by"] = keep_proposal_id
            row.payload = payload
            row.status = "dismissed"
            row.updated_at = itemdb._now()
            closed.append(itemdb.item_dict(row))
    _queue_notes(cfg, closed)
    return len(closed)


def close_stale_proposals(cfg: Any) -> int:
    """Close open schedule-proposal items whose proposal is gone or resolved.

    A proposal approved or rejected elsewhere (CLI, another tab), or removed,
    leaves its inbox item behind; this closes it. Returns how many.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import (  # noqa: PLC0415
        AgentScheduleProposal,
        CoworkerItem,
        _get_session,
    )

    closed: list[dict[str, Any]] = []
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.kind == "schedule_proposal",
                CoworkerItem.status.in_(itemdb.OPEN_STATUSES),
            )
        ).all()
        ids = {str((r.payload or {}).get("proposal_id") or "") for r in rows} - {""}
        live = (
            {
                p.id: p.status
                for p in db.scalars(
                    select(AgentScheduleProposal).where(AgentScheduleProposal.id.in_(ids))
                ).all()
            }
            if ids
            else {}
        )
        for row in rows:
            pid = str((row.payload or {}).get("proposal_id") or "")
            state = live.get(pid)
            if state == "proposed":
                continue
            payload = dict(row.payload or {})
            payload["stale"] = state or "missing"
            row.payload = payload
            row.status = "filed" if state in {"approved", "applied"} else "dismissed"
            row.updated_at = itemdb._now()
            closed.append(itemdb.item_dict(row))
    _queue_notes(cfg, closed)
    return len(closed)


def _queue_notes(cfg: Any, items: list[dict[str, Any]]) -> None:
    if not items:
        return
    try:
        from pawn_agent.core.coworker import effects  # noqa: PLC0415

        sink = effects.Sink()
        for item in items:
            sink.note(item)
        effects.dispatch(cfg, sink.effects, defer=effects.worker_active())
    except Exception as exc:  # noqa: BLE001 — notes are a mirror
        logger.warning("proposal item notes not updated: %s", exc)


# ── expiry ────────────────────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc)


def inbox_cfg(cfg: Any) -> Any:
    from pawn_agent.utils.config import CoworkerInboxConfig  # noqa: PLC0415

    found = getattr(getattr(cfg, "coworker", None), "inbox", None)
    return found if found is not None else CoworkerInboxConfig()


def _due_date(due: Any) -> Optional[datetime]:
    text = str(due or "").strip()[:10]
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def expiry_for(
    cfg: Any, fields: dict[str, Any], lane: str, *, start: Optional[datetime] = None
) -> Optional[datetime]:
    """When an item in *lane* expires, or None when it never does."""
    icfg = inbox_cfg(cfg)
    if lane not in set(icfg.expire_lanes or ()):
        return None
    if str(fields.get("source_kind") or "") == "manual":
        return None  # a check you wrote yourself
    base = start or _now()
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    kind = str(fields.get("kind") or "")
    if kind == "commitment":
        due = _due_date(fields.get("due"))
        if due is not None:
            return max(due + timedelta(days=1), base + timedelta(days=1))
    ttl = icfg.ttl_days or {}
    days = ttl.get(kind, ttl.get("default", 7))
    if not days or int(days) <= 0:
        return None
    return base + timedelta(days=int(days))


def expire_due(cfg: Any, now: Optional[datetime] = None) -> int:
    """Move open items past ``expires_at`` to ``expired``. Returns how many.

    Snoozed items and planned checks are left alone (you chose a date), and
    nothing is labelled: expiring is not a rejection.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    moment = now or _now()
    lanes = list(inbox_cfg(cfg).expire_lanes or ())
    if not lanes:
        return 0
    closed: list[dict[str, Any]] = []
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.status.in_(("new", "notified")),
                CoworkerItem.lane.in_(lanes),
                CoworkerItem.expires_at.is_not(None),
                CoworkerItem.expires_at <= moment,
            )
        ).all()
        for row in rows:
            payload = dict(row.payload or {})
            payload["expired_at"] = moment.isoformat()
            row.payload = payload
            row.status = EXPIRED
            row.updated_at = moment
            closed.append(itemdb.item_dict(row))
    _queue_notes(cfg, closed)
    return len(closed)


def backfill_expiry(cfg: Any, *, apply: bool = False) -> dict[str, Any]:
    """Give open items without ``expires_at`` one, counted from their creation.

    Returns ``{set, already_due}``: how many get a date and how many of those
    are already past it (they expire on the next tick).
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    now = _now()
    counted = 0
    due = 0
    by_lane: dict[str, int] = {}
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.status.in_(itemdb.OPEN_STATUSES),
                CoworkerItem.expires_at.is_(None),
            )
        ).all()
        for row in rows:
            created = row.created_at or now
            when = expiry_for(cfg, itemdb.item_dict(row), row.lane or INBOX, start=created)
            if when is None:
                continue
            counted += 1
            if when.replace(tzinfo=None) <= now.replace(tzinfo=None):
                due += 1
                by_lane[row.lane or INBOX] = by_lane.get(row.lane or INBOX, 0) + 1
            if apply:
                row.expires_at = when
        if not apply:
            db.rollback()
    return {"set": counted, "already_due": due, "due_by_lane": by_lane, "applied": apply}


def expire_before(cfg: Any, before: datetime, *, lanes: Optional[list[str]] = None) -> list[str]:
    """ "Bankruptcy": expire open items created before *before*. Returns their ids."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    moment = _now()
    want = lanes or [INBOX, WATCH, FOLD, FEED]
    closed: list[dict[str, Any]] = []
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.status.in_(itemdb.OPEN_STATUSES),
                CoworkerItem.lane.in_(want),
                CoworkerItem.created_at < before,
            )
        ).all()
        for row in rows:
            payload = dict(row.payload or {})
            payload["expired_at"] = moment.isoformat()
            payload["expired_by"] = "bankruptcy"
            row.payload = payload
            row.status = EXPIRED
            row.updated_at = moment
            closed.append(itemdb.item_dict(row))
    _queue_notes(cfg, closed)
    return [c["id"] for c in closed]


def expired_since(cfg: Any, since: datetime) -> int:
    from sqlalchemy import func, select  # noqa: PLC0415

    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        return int(
            db.scalar(
                select(func.count())
                .select_from(CoworkerItem)
                .where(CoworkerItem.status == EXPIRED, CoworkerItem.updated_at >= since)
            )
            or 0
        )


# ── priority, resurfacing and the daily budget ────────────────────────────────

_KIND_WEIGHT = {"block": 0.7, "commitment": 0.65, "decision": 0.5, "open_question": 0.4}


def mentions(item: dict[str, Any]) -> int:
    try:
        return max(1, int((item.get("payload") or {}).get("mentions") or 1))
    except (TypeError, ValueError):
        return 1


def priority(item: dict[str, Any]) -> float:
    """How much an item deserves one of today's inbox slots (higher first).

    The learned ``importance_score`` when there is one, else a kind weight;
    plus interrupt, recurrence and resurfacing bonuses.
    """
    payload = item.get("payload") or {}
    base = payload.get("importance_score")
    try:
        score = float(base) if base is not None else _KIND_WEIGHT.get(str(item.get("kind")), 0.4)
    except (TypeError, ValueError):
        score = _KIND_WEIGHT.get(str(item.get("kind")), 0.4)
    if item.get("interrupt"):
        score += 0.35  # above any kind weight on its own
    score += 0.05 * min(int(item.get("recurrence") or 0), 4)
    score += 0.15 * min(mentions(item) - 1, 4)
    return score


def find_resurfaced(
    cfg: Any, fingerprint_value: str, hits: Optional[list[dict[str, Any]]] = None
) -> Optional[dict[str, Any]]:
    """An expired or muted item this new one repeats, or None.

    Same fingerprint first; else a knowledge-index item hit within
    ``coworker.inbox.resurface_max_distance`` (needs the old item's note, so
    it works with ``item_notes: all``).
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    limit = float(inbox_cfg(cfg).resurface_max_distance or 0)
    keys = []
    for hit in hits or []:
        dist = hit.get("distance")
        if hit.get("source_kind") != "item" or not isinstance(dist, (int, float)):
            continue
        if dist <= limit and hit.get("source_ref"):
            keys.append(str(hit["source_ref"]))
    with _get_session(cfg.db_dsn) as db:
        row = db.scalars(
            select(CoworkerItem)
            .where(
                CoworkerItem.fingerprint == fingerprint_value,
                CoworkerItem.status.in_(RESURFACE_FROM),
            )
            .order_by(CoworkerItem.updated_at.desc())
        ).first()
        if row is None and keys:
            row = db.scalars(
                select(CoworkerItem)
                .where(
                    CoworkerItem.note_key.in_(keys),
                    CoworkerItem.status.in_(RESURFACE_FROM),
                )
                .order_by(CoworkerItem.updated_at.desc())
            ).first()
        return itemdb.item_dict(row) if row is not None else None


def mark_resurfaced(cfg: Any, old_id: str, new_id: str) -> None:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    old = itemdb.get_item(cfg.db_dsn, old_id)
    if old is None:
        return
    payload = dict(old.get("payload") or {})
    payload["resurfaced_as"] = new_id
    itemdb.update_item(cfg.db_dsn, old_id, payload=payload)


def day_start(cfg: Any, now: Optional[datetime] = None) -> datetime:
    """Start of the user's local day, in UTC."""
    from zoneinfo import ZoneInfo  # noqa: PLC0415

    name = str(getattr(getattr(cfg, "coworker", None), "timezone", "") or "UTC")
    try:
        zone = ZoneInfo(name)
    except Exception:  # noqa: BLE001
        zone = ZoneInfo("UTC")
    local = (now or _now()).astimezone(zone)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def admit(cfg: Any, fields: dict[str, Any], lane: str) -> tuple[str, Optional[str]]:
    """Apply today's inbox budget to a new session item routed to *lane*.

    Returns ``(lane, displaced_id)``: ``fold`` when the budget is used and the
    item does not outscore the weakest one admitted today; or ``inbox`` plus
    the id of that weakest item, which this call moved below the fold.
    Interrupts and topics mentioned ``resurface_admit`` times always get in.
    """
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    icfg = inbox_cfg(cfg)
    budget = int(icfg.daily_budget or 0)
    if lane != INBOX or budget <= 0 or str(fields.get("source_kind") or "") != "session":
        return lane, None
    if fields.get("interrupt") or mentions(fields) >= int(icfg.resurface_admit or 3):
        return INBOX, None
    start = day_start(cfg)
    with _get_session(cfg.db_dsn) as db:
        today = db.scalars(
            select(CoworkerItem).where(
                CoworkerItem.lane == INBOX,
                CoworkerItem.source_kind == "session",
                CoworkerItem.created_at >= start,
            )
        ).all()
        if len(today) < budget:
            return INBOX, None
        icfg_admit = int(icfg.resurface_admit or 3)
        movable = [
            r
            for r in today
            if r.status in ("new", "notified")
            and not r.interrupt
            and mentions(itemdb.item_dict(r)) < icfg_admit
        ]
        if not movable:
            return FOLD, None
        weakest = min(movable, key=lambda r: priority(itemdb.item_dict(r)))
        if priority(fields) <= priority(itemdb.item_dict(weakest)):
            return FOLD, None
        weakest.lane = FOLD
        payload = dict(weakest.payload or {})
        payload["over_budget"] = True
        weakest.payload = payload
        weakest.updated_at = _now()
        return INBOX, weakest.id


# ── impact (inbox v2 phase 4) ────────────────────────────────────────────────

# "Not my concern" this many times for one owner (and nothing kept since):
# that owner's items stop reaching Watch unless they name the user.
NOT_MINE_LIMIT = 2


def watch_reason(item: dict[str, Any], cfg: Any = None) -> str:
    """Why a Watch item affects the user: the routing rule that matched."""
    payload = item.get("payload") or {}
    if payload.get("tracked_subject"):
        return "you track it"
    if payload.get("reminded"):
        return "you asked to be reminded"
    names = me_names(cfg) if cfg is not None else []
    if names and names_me(item, names):
        return "it names you"
    thread = str(item.get("thread") or "").strip()
    if thread:
        return f"on your thread “{thread}”"
    return "routed to watch"


def owner_key(owner: Any) -> str:
    return " ".join(str(owner or "").split()).lower()


def not_mine_owners(cfg: Any) -> dict[str, int]:
    """Owner → how many of their items the user marked "Not my concern" since
    the last one they kept (remind / track / check)."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import CoworkerItem, _get_session  # noqa: PLC0415

    out: dict[str, int] = {}
    kept: set[str] = set()
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(CoworkerItem)
            .where(CoworkerItem.owner.is_not(None))
            .where(CoworkerItem.lane.in_([WATCH, LEDGER]))
            .order_by(CoworkerItem.updated_at.desc())
            .limit(2000)
        ).all()
        for row in rows:
            key = owner_key(row.owner)
            payload = row.payload or {}
            if not key or key in kept:
                continue
            if payload.get("not_mine"):
                out[key] = out.get(key, 0) + 1
            elif payload.get("reminded") or payload.get("tracked_subject"):
                kept.add(key)  # newest first: a keep resets the count
    return out


def learned_lane(
    cfg: Any, fields: dict[str, Any], lane: str, counts: Optional[dict[str, int]] = None
) -> str:
    """Watch → ledger for owners the user keeps marking "Not my concern",
    unless the item names the user. *counts* is :func:`not_mine_owners`,
    computed once per run by callers that route many items."""
    if lane != WATCH:
        return lane
    names = me_names(cfg)
    if names and names_me(fields, names):
        return lane
    key = owner_key(fields.get("owner"))
    if counts is None:
        counts = not_mine_owners(cfg)
    if key and counts.get(key, 0) >= NOT_MINE_LIMIT:
        return LEDGER
    return lane


def affects_me(item: dict[str, Any]) -> bool:
    """Someone else's item the user cares about: Watch, reminded or tracked."""
    payload = item.get("payload") or {}
    if payload.get("not_mine"):
        return False
    return item.get("lane") == WATCH or bool(
        payload.get("reminded") or payload.get("tracked_subject")
    )


def others_commitments(
    cfg: Any, items: list[dict[str, Any]], *, today: Optional[str] = None
) -> dict[str, list[dict[str, Any]]]:
    """Commitments by other people that affect the user, for the weekly review
    and People notes: ``{"affecting": [...], "overdue": [...]}``. *items* are
    item dicts (any status); only open or planned ones count."""
    names = me_names(cfg)
    day = today or datetime.now(timezone.utc).date().isoformat()
    live = ("new", "notified", "snoozed", "planned")
    affecting: list[dict[str, Any]] = []
    overdue: list[dict[str, Any]] = []
    for item in items:
        tracked = bool((item.get("payload") or {}).get("tracked_subject"))
        if item.get("kind") != "commitment":
            continue
        if item.get("status") not in live and not (tracked and item.get("status") == "filed"):
            continue
        owner = str(item.get("owner") or "").strip()
        if not owner or _SPEAKER.match(owner) or (names and is_me(owner, names)):
            continue
        if not affects_me(item):
            continue
        affecting.append(item)
        due = str(item.get("due") or "")[:10]
        if re.match(r"^\d{4}-\d{2}-\d{2}$", due) and due < day:
            overdue.append(item)
    return {"affecting": affecting, "overdue": overdue}
