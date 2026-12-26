"""Drops timeline logic: list, edit, nest, accept/reject proposals, delete.

The vault note holds the text; ``portal_drops`` holds structure. See
``pawn_agent/tools/drops_impl.py`` for writing and docs/PORTAL.md "Drops".
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

from pawn_agent.tools.drops_impl import _tz, drops_root
from pawn_core.vault import dump_frontmatter, parse_frontmatter

REJECTED = "rejected"


class DropError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _db(dsn: str) -> Any:
    from pawn_core.database import _get_session  # noqa: PLC0415

    return _get_session(dsn)


def _model() -> Any:
    from pawn_server.core.portal_models import PortalDrop  # noqa: PLC0415

    return PortalDrop


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.replace(tzinfo=timezone.utc).isoformat() if dt else None


def drop_out(row: Any, text: Optional[str] = None) -> dict[str, Any]:
    return {
        "id": row.id,
        "kind": row.kind,
        "note_key": row.note_key,
        "source": row.source,
        "device": row.device,
        "title": row.title or "",
        "text": text,
        "thread_id": row.thread_id,
        "parent_id": row.parent_id,
        "status": row.status,
        "proposal": row.proposal,
        "extract": bool(row.extract),
        "pinned": bool(row.pinned),
        "captured_at": _iso(row.captured_at),
        "remind_at": _iso(row.remind_at),
        "remind_state": row.remind_state,
        "fired_at": _iso(row.fired_at),
        "when_text": row.when_text,
        "remind_guess": bool(row.remind_guess),
    }


def _read_text(store: Any, key: Optional[str]) -> str:
    if not key:
        return ""
    try:
        return parse_frontmatter(store.read(key))[1].strip()
    except Exception:  # noqa: BLE001 - a missing note must not break the list
        return ""


def _day_bounds(cfg: Any, day: str, span: int) -> tuple[datetime, datetime]:
    try:
        start_local = datetime.fromisoformat(day).replace(tzinfo=_tz(cfg))
    except ValueError as exc:
        raise DropError("date must be YYYY-MM-DD") from exc
    end_local = start_local + timedelta(days=max(1, min(span, 31)))

    def naive(dt: datetime) -> datetime:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)

    return naive(start_local), naive(end_local)


def list_timeline(
    cfg: Any, store: Any, *, day: str, days: int = 1, reminders: bool = False
) -> dict[str, Any]:
    """Drops captured in ``[day, day+days)`` plus the threads they belong to.

    With *reminders*, ``reminders`` also lists every open reminder (pending or
    failed, any day) and those fired in the last day, soonest first.
    """
    Drop = _model()
    lo, hi = _day_bounds(cfg, day, days)
    with _db(cfg.db_dsn) as db:
        open_reminders: list[dict[str, Any]] = []
        if reminders:
            since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1)
            rows = (
                db.query(Drop)
                .filter(
                    Drop.kind == "drop",
                    Drop.remind_at.isnot(None),
                    (Drop.remind_state.in_(("pending", "failed")))
                    | ((Drop.remind_state == "fired") & (Drop.fired_at >= since)),
                )
                .order_by(Drop.remind_at.asc())
                .all()
            )
            open_reminders = [drop_out(d, _read_text(store, d.note_key)) for d in rows]
        drops = (
            db.query(Drop)
            .filter(Drop.kind == "drop", Drop.captured_at >= lo, Drop.captured_at < hi)
            .order_by(Drop.captured_at.asc())
            .all()
        )
        thread_ids = {d.thread_id for d in drops if d.thread_id}
        threads = db.query(Drop).filter(Drop.id.in_(thread_ids)).all() if thread_ids else []
        return {
            "date": day,
            "days": days,
            "drops": [drop_out(d, _read_text(store, d.note_key)) for d in drops],
            "threads": [drop_out(t) for t in threads],
            **({"reminders": open_reminders} if reminders else {}),
        }


def _get(db: Any, drop_id: str) -> Any:
    row = db.get(_model(), drop_id)
    if row is None:
        raise DropError("drop not found", 404)
    return row


def _write_frontmatter(store: Any, row: Any, **changes: Any) -> None:
    if not row.note_key:
        return
    try:
        meta, body = parse_frontmatter(store.read(row.note_key))
    except Exception:  # noqa: BLE001
        return
    for k, v in changes.items():
        if v in (None, ""):
            meta.pop(k, None)
        else:
            meta[k] = v
    store.write(row.note_key, dump_frontmatter(meta, body), skip_guards=True)


def _new_thread(db: Any, title: str, now: datetime) -> Any:
    Drop = _model()
    row = Drop(
        id=uuid4().hex,
        kind="thread",
        source="portal",
        title=(title or "Thread").strip()[:120],
        status="nested",
        captured_at=now,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.flush()
    return row


def patch_drop(cfg: Any, store: Any, drop_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Set title, thread, parent, pinned or extract. ``thread_id`` may be ``"new"``."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        fm: dict[str, Any] = {}
        if "title" in fields and fields["title"] is not None:
            row.title = str(fields["title"]).strip()[:120]
            fm["title"] = row.title
        if "thread_id" in fields:
            tid = fields["thread_id"]
            if tid == "new":
                tid = _new_thread(db, row.title or "Thread", now).id
            elif tid:
                if _get(db, tid).kind != "thread":
                    raise DropError("thread_id is not a thread", 400)
            row.thread_id = tid or None
            if row.thread_id:
                row.status = "nested"
            fm["thread"] = row.thread_id or ""
        if "parent_id" in fields:
            pid = fields["parent_id"] or None
            if pid == row.id:
                raise DropError("a drop cannot be its own parent", 400)
            if pid:
                _get(db, pid)
            row.parent_id = pid
        for flag in ("pinned", "extract"):
            if fields.get(flag) is not None:
                setattr(row, flag, bool(fields[flag]))
        if "remind_at" in fields:
            due = _due(fields["remind_at"], cfg)
            if due is not None and due <= now:
                raise DropError("remind_at must be in the future", 400)
            _set_reminder(row, due)
            fm["remind_at"] = _local_iso(cfg, due)
            fm["remind_state"] = row.remind_state or ""
        row.updated_at = now
        if fm:
            _write_frontmatter(store, row, **fm)
        return drop_out(row, _read_text(store, row.note_key))


def _due(value: Any, cfg: Any) -> Optional[datetime]:
    """Naive UTC from an ISO string or datetime; no offset means local time."""
    if value in (None, ""):
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise DropError("remind_at must be ISO-8601", 400) from exc
    if not isinstance(value, datetime):
        raise DropError("remind_at must be ISO-8601", 400)
    if value.tzinfo is None:
        value = value.replace(tzinfo=_tz(cfg))
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _local_iso(cfg: Any, due: Optional[datetime]) -> str:
    if due is None:
        return ""
    return due.replace(tzinfo=timezone.utc).astimezone(_tz(cfg)).isoformat()


def _set_reminder(row: Any, due: Optional[datetime]) -> None:
    row.remind_at = due
    row.remind_state = "pending" if due else None
    row.fired_at = None
    row.remind_guess = False
    row.remind_tries = 0


def complete_reminder(cfg: Any, store: Any, drop_id: str) -> dict[str, Any]:
    """Mark a reminder done (it stays on the timeline as a note)."""
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        if row.remind_at is None:
            raise DropError("this drop is not a reminder", 409)
        row.remind_state = "done"
        row.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        _write_frontmatter(store, row, remind_state="done")
        return drop_out(row, _read_text(store, row.note_key))


def snooze_reminder(
    cfg: Any,
    store: Any,
    drop_id: str,
    *,
    minutes: Optional[int] = None,
    remind_at: Any = None,
) -> dict[str, Any]:
    """Push a reminder forward (default +60 min) and make it pending again."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if remind_at not in (None, ""):
        due = _due(remind_at, cfg)
    else:
        due = now + timedelta(minutes=max(1, min(int(minutes or 60), 60 * 24 * 30)))
    if due is None or due <= now:
        raise DropError("snooze time must be in the future", 400)
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        if row.kind != "drop":
            raise DropError("threads cannot be reminders", 400)
        _set_reminder(row, due)
        row.updated_at = now
        _write_frontmatter(store, row, remind_at=_local_iso(cfg, due), remind_state="pending")
        return drop_out(row, _read_text(store, row.note_key))


def rename_thread(cfg: Any, drop_id: str, title: str) -> dict[str, Any]:
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        row.title = title.strip()[:120]
        row.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        return drop_out(row)


def set_proposal(cfg: Any, drop_id: str, proposal: dict[str, Any]) -> None:
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        if row.status == "nested":
            return
        row.proposal = proposal
        row.status = "proposed"
        row.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)


def accept(cfg: Any, store: Any, drop_id: str) -> dict[str, Any]:
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        prop = dict(row.proposal or {})
        if row.status != "proposed" or not prop:
            raise DropError("no proposal to accept", 409)
    fields: dict[str, Any] = {}
    action = prop.get("action")
    if prop.get("title"):
        fields["title"] = prop["title"]
    if action == "attach" and (prop.get("thread_id") or prop.get("parent_id")):
        if prop.get("thread_id"):
            fields["thread_id"] = prop["thread_id"]
        fields["parent_id"] = prop.get("parent_id")
    elif action == "new_thread":
        fields["thread_id"] = "new"
    out = patch_drop(cfg, store, drop_id, fields)
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        row.proposal = None
        row.status = "nested" if row.thread_id else "raw"
    out["status"] = "nested" if out.get("thread_id") else "raw"
    return out


def reject(cfg: Any, drop_id: str) -> dict[str, Any]:
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        if row.status != "proposed":
            raise DropError("no proposal to reject", 409)
        # Keep a marker so the nesting worker does not propose again.
        row.proposal = {"action": REJECTED}
        row.status = "raw"
        return drop_out(row)


def delete_drop(cfg: Any, store: Any, drop_id: str) -> dict[str, Any]:
    Drop = _model()
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        key = row.note_key
        if row.kind == "thread":
            for child in db.query(Drop).filter(Drop.thread_id == row.id).all():
                child.thread_id = None
                child.parent_id = None
                child.status = "raw"
        else:
            for child in db.query(Drop).filter(Drop.parent_id == row.id).all():
                child.parent_id = row.parent_id
        db.delete(row)
    if key:
        try:
            store.delete(key)
        except Exception:  # noqa: BLE001 - already gone is fine
            pass
    return {"deleted": drop_id}


def note_key_for(cfg: Any, drop_id: str) -> tuple[str, str]:
    """Return ``(note_key, root)`` for a drop; used by promote and reconcile."""
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        if not row.note_key:
            raise DropError("thread rows have no note", 400)
        return row.note_key, drops_root(cfg)


# ── background nesting ───────────────────────────────────────────────────────

logger = logging.getLogger(__name__)

NEST_MIN_CONFIDENCE = 0.4
NEST_MAX_TRIES = 3
_RECENT_THREAD_DAYS = 7
_RECENT_DROP_HOURS = 36
_tries: dict[str, int] = {}

_NEST_PROMPT = """You file quick notes ("drops") into a personal timeline.
Decide where the NEW drop belongs. Reply with ONLY a JSON object (no fences):
{{"action": "attach" | "new_thread" | "standalone", "thread_id": "", "parent_id": "", "title": "", "confidence": 0.0}}
- attach: it continues an existing thread (thread_id from THREADS) and/or replies to one
  recent drop (parent_id from RECENT). Use ids exactly as listed.
- new_thread: it starts a topic that several drops will likely follow; give a title.
- standalone: a one-off thought; give a short title only if it helps.
- title: 2-6 words, specific, no quotes. confidence: 0 to 1.
Same language as the drop. Prefer attach when the topic clearly matches.

THREADS:
{threads}

RECENT DROPS:
{recent}

NEW DROP:
{text}"""


def _snippet(text: str, n: int = 140) -> str:
    one = " ".join((text or "").split())
    return one if len(one) <= n else one[: n - 1] + "…"


def pending(cfg: Any, limit: int = 5) -> list[str]:
    """Ids of raw drops the worker has not tried yet, oldest first."""
    Drop = _model()
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=2)
    with _db(cfg.db_dsn) as db:
        rows = (
            db.query(Drop)
            .filter(Drop.kind == "drop", Drop.status == "raw", Drop.captured_at >= since)
            .order_by(Drop.captured_at.asc())
            .all()
        )
        ids = [r.id for r in rows if not r.proposal and not r.thread_id and not r.parent_id]
    return [i for i in ids if _tries.get(i, 0) < NEST_MAX_TRIES][:limit]


def _context(cfg: Any, store: Any, drop_id: str) -> Optional[dict[str, Any]]:
    Drop = _model()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with _db(cfg.db_dsn) as db:
        row = db.get(Drop, drop_id)
        if row is None or row.kind != "drop" or row.status != "raw" or row.thread_id:
            return None
        recent_drops = (
            db.query(Drop)
            .filter(
                Drop.kind == "drop",
                Drop.id != drop_id,
                Drop.captured_at >= now - timedelta(hours=_RECENT_DROP_HOURS),
            )
            .order_by(Drop.captured_at.desc())
            .limit(12)
            .all()
        )
        recent_threads = (
            db.query(Drop)
            .filter(Drop.kind == "thread")
            .order_by(Drop.updated_at.desc())
            .limit(10)
            .all()
        )
        counts: dict[str, int] = {}
        for d in db.query(Drop).filter(
            Drop.kind == "drop",
            Drop.thread_id.in_([t.id for t in recent_threads] or [""]),
            Drop.captured_at >= now - timedelta(days=_RECENT_THREAD_DAYS),
        ):
            counts[d.thread_id] = counts.get(d.thread_id, 0) + 1
        threads = [
            {"id": t.id, "title": t.title, "recent": counts.get(t.id, 0)}
            for t in recent_threads
            if counts.get(t.id)
            or (t.updated_at and t.updated_at >= now - timedelta(days=_RECENT_THREAD_DAYS))
        ]
        recent = [
            {
                "id": d.id,
                "title": d.title,
                "text": _read_text(store, d.note_key),
                "thread_id": d.thread_id,
            }
            for d in recent_drops
        ]
        return {"text": _read_text(store, row.note_key), "threads": threads, "recent": recent}


def _clean_proposal(data: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    thread_ids = {t["id"] for t in ctx["threads"]}
    recent = {d["id"]: d for d in ctx["recent"]}
    action = str(data.get("action") or "").strip().lower()
    title = " ".join(str(data.get("title") or "").split()).strip(" .\"'")[:120]
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence") or 0)))
    except (TypeError, ValueError):
        conf = 0.0
    thread_id = str(data.get("thread_id") or "").strip()
    parent_id = str(data.get("parent_id") or "").strip()
    thread_id = thread_id if thread_id in thread_ids else ""
    parent = recent.get(parent_id)
    if parent is None:
        parent_id = ""
    elif not thread_id and parent.get("thread_id") in thread_ids:
        thread_id = parent["thread_id"]
    out: dict[str, Any] = {"action": "standalone", "title": title, "confidence": conf}
    if action == "attach" and (thread_id or parent_id) and conf >= NEST_MIN_CONFIDENCE:
        out.update(action="attach", thread_id=thread_id or None, parent_id=parent_id or None)
    elif action == "new_thread" and title and conf >= NEST_MIN_CONFIDENCE:
        out["action"] = "new_thread"
    return out


def propose_nesting(
    cfg: Any, drop_id: str, store: Any = None, complete: Optional[Callable[..., str]] = None
) -> Optional[dict[str, Any]]:
    """Ask the background model where a raw drop belongs; store the proposal.

    Returns the stored proposal, or None when there was nothing to do or the
    model gave no usable answer. A ``standalone`` answer is stored without
    raising the drop to ``proposed``, so it is not asked about again and no
    ghost appears.
    """
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    ctx = _context(cfg, store, drop_id)
    if ctx is None or not ctx["text"]:
        return None
    prompt = _NEST_PROMPT.format(
        threads="\n".join(
            f'- id={t["id"]} "{t["title"]}" ({t["recent"]} recent)' for t in ctx["threads"]
        )
        or "(none)",
        recent="\n".join(
            f'- id={d["id"]} thread={d["thread_id"] or "-"}: {_snippet(d["text"])}'
            for d in ctx["recent"]
        )
        or "(none)",
        text=_snippet(ctx["text"], 1500),
    )
    run = complete or complete_text
    raw = run(cfg, [{"role": "user", "content": prompt}], session="pawn-drops-nest")
    data = parse_json_object(raw)
    if not data:
        return None
    proposal = _clean_proposal(data, ctx)
    if proposal["action"] == "standalone":
        with _db(cfg.db_dsn) as db:
            row = _get(db, drop_id)
            if row.status == "raw" and not row.proposal:
                row.proposal = proposal
                if proposal.get("title") and not row.title:
                    row.title = proposal["title"]
        return proposal
    set_proposal(cfg, drop_id, proposal)
    return proposal


def nest_pass(
    cfg: Any, store: Any = None, complete: Optional[Callable[..., str]] = None
) -> dict[str, int]:
    """One worker pass over pending drops. Never raises for a single bad drop."""
    stats = {"seen": 0, "proposed": 0, "standalone": 0, "failed": 0}
    if store is None:
        from pawn_core import vault_config  # noqa: PLC0415

        store = vault_config.vault_store_from_config(cfg)
    for drop_id in pending(cfg):
        stats["seen"] += 1
        _tries[drop_id] = _tries.get(drop_id, 0) + 1
        try:
            result = propose_nesting(cfg, drop_id, store, complete)
        except Exception as exc:  # noqa: BLE001
            logger.warning("drop nesting failed for %s: %s", drop_id, exc)
            stats["failed"] += 1
            continue
        if result is None:
            stats["failed"] += 1
        elif result["action"] == "standalone":
            stats["standalone"] += 1
        else:
            stats["proposed"] += 1
    return stats


async def run_drops_loop(cfg: Any) -> None:
    """Propose nesting for new drops forever (``portal.drops_interval_seconds``)."""
    portal = getattr(cfg, "portal", None)
    interval = int(getattr(portal, "drops_interval_seconds", 20) or 0)
    if interval <= 0 or not getattr(portal, "drops_nest", True):
        return
    from pawn_agent.core import worker_status  # noqa: PLC0415

    worker_status.started("drops", interval_seconds=interval)
    try:
        await asyncio.sleep(5)
        while True:
            try:
                stats = await asyncio.to_thread(nest_pass, cfg)
                if stats["seen"]:
                    logger.info("drops nesting: %s", stats)
                worker_status.tick("drops", last_pass=stats)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - vault/db/model hiccups retry next pass
                logger.warning("drops nesting pass failed: %s", exc)
                worker_status.tick("drops", error=str(exc) or type(exc).__name__)
            await asyncio.sleep(interval)
    finally:
        worker_status.stopped("drops")


# ── reminders ────────────────────────────────────────────────────────────────
#
# A reminder is a drop with ``remind_at``. The ``reminders`` loop fires it
# once: first on an assistant (the one that captured it if it is fresh, else
# the most recently active desktop) as a ``notify`` device command, which it
# shows and speaks; else, or if no assistant takes the command in time, on
# the phone channels of ``notify.py`` (ntfy / Matrix). See docs/QUICK_DROP.md.

REMIND_MAX_TRIES = 3
REMIND_ACK_WAIT_S = 15.0
REMIND_FRESH_S = 600.0
REMIND_LATE = timedelta(minutes=10)
REMIND_TITLE = {"it": "Promemoria", "en": "Reminder"}


def claim_due(cfg: Any, *, now: Optional[datetime] = None, limit: int = 10) -> list[str]:
    """Atomically move due pending reminders to ``firing``; return their ids.

    The conditional UPDATE means two processes (API and ``--scheduler-only``)
    never fire the same reminder twice.
    """
    import sqlalchemy as sa  # noqa: PLC0415

    Drop = _model()
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(tzinfo=None)
    with _db(cfg.db_dsn) as db:
        ids = [
            r.id
            for r in db.query(Drop.id)
            .filter(Drop.remind_state == "pending", Drop.remind_at <= stamp)
            .order_by(Drop.remind_at.asc())
            .limit(limit)
        ]
    claimed: list[str] = []
    for drop_id in ids:
        with _db(cfg.db_dsn) as db:
            result = db.execute(
                sa.update(Drop)
                .where(Drop.id == drop_id, Drop.remind_state == "pending")
                .values(remind_state="firing", updated_at=stamp)
            )
            if result.rowcount == 1:
                claimed.append(drop_id)
    return claimed


def _reminder_text(cfg: Any, store: Any, row: Any, now: datetime) -> tuple[str, str]:
    """(title, text) for the alert, in the drop's language guess (Italian default)."""
    text = _read_text(store, row.note_key) or row.title or ""
    lang = "en" if re.search(r"\b(?:the|to|and|call|send|buy)\b", text, re.I) else "it"
    late = row.remind_at is not None and now - row.remind_at > REMIND_LATE
    if late:
        text += " (in ritardo)" if lang == "it" else " (late)"
    return REMIND_TITLE[lang], text


def _pick_assistant(cfg: Any, row: Any) -> Optional[Any]:
    """A fresh assistant that can show ``notify``: the capturing one first."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import Device  # noqa: PLC0415
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    with _db(cfg.db_dsn) as db:
        rows = list(db.scalars(select(Device)).all())
        for r in rows:
            db.expunge(r)
    able = [r for r in rows if "notify" in (r.capabilities or [])]
    now = dc._now()
    fresh = [r for r in able if dc._is_fresh(r, REMIND_FRESH_S, now)]
    for r in fresh:
        if row.remind_device and r.id == row.remind_device:
            return r
    desktops = [r for r in fresh if (r.kind or "phone") == "desktop"]
    return dc.pick_auto(desktops, tool="notify", fresh_s=REMIND_FRESH_S) if desktops else None


def _to_assistant(
    cfg: Any, row: Any, title: str, text: str, sleep: Callable[[float], None]
) -> bool:
    """Queue ``notify`` on an assistant and wait until it takes it."""
    from pawn_server.core import device_commands as dc  # noqa: PLC0415

    target = _pick_assistant(cfg, row)
    if target is None:
        return False
    try:
        _dev, command_id, push_error = dc.queue_command(
            cfg.db_dsn,
            "notify",
            {"title": title, "text": text[:500]},
            device=target.id,
            ttl_s=REMIND_ACK_WAIT_S + 30,
        )
    except dc.CommandError as exc:
        logger.info("reminder %s: assistant %s refused: %s", row.id, target.id, exc)
        return False
    if push_error:
        logger.info("reminder %s: push to %s failed: %s", row.id, target.id, push_error)
    waited = 0.0
    while waited < REMIND_ACK_WAIT_S:
        view = dc.get_command(cfg.db_dsn, command_id) or {}
        status = view.get("status")
        if status in ("delivered", "ok"):
            return True
        if status in ("error", "denied", "expired"):
            return False
        sleep(1.0)
        waited += 1.0
    # Withdraw it before falling back to the phone, or an assistant that
    # reconnects would alert a second time. If one took it just now, it is done.
    if dc.withdraw_command(cfg.db_dsn, command_id):
        return False
    return (dc.get_command(cfg.db_dsn, command_id) or {}).get("status") in ("delivered", "ok")


def _phone_channels(cfg: Any) -> bool:
    notify_cfg = getattr(getattr(cfg, "coworker", None), "notify", None)
    ntfy = bool(getattr(notify_cfg, "ntfy_url", "") and getattr(notify_cfg, "topic", ""))
    target = getattr(getattr(cfg, "coworker", None), "matrix_target", None) or "matrix"
    matrix = bool(getattr(cfg, "queue_producers", None)) and target in (cfg.queue_producers or {})
    return ntfy or matrix


def deliver_reminder(
    cfg: Any,
    store: Any,
    drop_id: str,
    *,
    now: Optional[datetime] = None,
    sleep: Callable[[float], None] = __import__("time").sleep,
    phone: Optional[Callable[..., Any]] = None,
) -> str:
    """Fire one claimed reminder. Returns the channel used, or ``""`` on failure.

    On failure the reminder goes back to ``pending`` (retried next pass) until
    ``REMIND_MAX_TRIES``, then ``failed``. With no assistant online and no
    phone channel configured it waits for an assistant without using a try.
    """
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(tzinfo=None)
    with _db(cfg.db_dsn) as db:
        row = _get(db, drop_id)
        db.expunge(row)
    title, text = _reminder_text(cfg, store, row, stamp)
    channel = ""
    if _to_assistant(cfg, row, title, text, sleep):
        channel = "assistant"
    elif _phone_channels(cfg) or phone is not None:
        try:
            if phone is not None:
                phone(cfg, kind="reminder", text=f"{title}: {text}", link=row.note_key or "")
            else:
                from pawn_server.core.notify import notify  # noqa: PLC0415

                sent = asyncio.run(
                    notify(cfg, kind="reminder", text=f"{title}: {text}", link=row.note_key or "")
                )
                if not sent:  # notify() records channel errors instead of raising
                    raise RuntimeError("no phone channel took it")
            channel = "phone"
        except Exception as exc:  # noqa: BLE001
            logger.warning("reminder %s: phone notify failed: %s", drop_id, exc)
    with _db(cfg.db_dsn) as db:
        live = _get(db, drop_id)
        if channel:
            live.remind_state = "fired"
            live.fired_at = stamp
        elif not _phone_channels(cfg) and phone is None:
            live.remind_state = "pending"  # nobody to tell yet: wait for an assistant
        else:
            live.remind_tries = int(live.remind_tries or 0) + 1
            live.remind_state = "failed" if live.remind_tries >= REMIND_MAX_TRIES else "pending"
        live.updated_at = stamp
        state = live.remind_state
    if state in ("fired", "failed"):
        _write_frontmatter(store, row, remind_state=state)
    return channel


def reminders_pass(
    cfg: Any, store: Any = None, *, now: Optional[datetime] = None, **kwargs: Any
) -> dict[str, int]:
    """Claim and fire due reminders. Never raises for a single bad reminder."""
    stats = {"due": 0, "assistant": 0, "phone": 0, "failed": 0}
    ids = claim_due(cfg, now=now)
    if not ids:
        return stats
    if store is None:
        from pawn_core import vault_config  # noqa: PLC0415

        store = vault_config.vault_store_from_config(cfg)
    for drop_id in ids:
        stats["due"] += 1
        try:
            channel = deliver_reminder(cfg, store, drop_id, now=now, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("reminder %s failed: %s", drop_id, exc)
            with _db(cfg.db_dsn) as db:
                row = db.get(_model(), drop_id)
                if row is not None and row.remind_state == "firing":
                    row.remind_state = "pending"
                    row.remind_tries = int(row.remind_tries or 0) + 1
                    if row.remind_tries >= REMIND_MAX_TRIES:
                        row.remind_state = "failed"
            channel = ""
        stats[channel or "failed"] += 1
    return stats


def recover_firing(cfg: Any) -> int:
    """Put reminders left ``firing`` by a crash back to ``pending``."""
    Drop = _model()
    with _db(cfg.db_dsn) as db:
        rows = db.query(Drop).filter(Drop.remind_state == "firing").all()
        for row in rows:
            row.remind_state = "pending"
        return len(rows)


async def run_reminders_loop(cfg: Any) -> None:
    """Fire due reminders forever (``portal.reminders_interval_seconds``, default 30)."""
    portal = getattr(cfg, "portal", None)
    interval = int(getattr(portal, "reminders_interval_seconds", 30) or 0)
    if interval <= 0:
        return
    from pawn_agent.core import worker_status  # noqa: PLC0415

    worker_status.started("reminders", interval_seconds=interval)
    try:
        await asyncio.to_thread(recover_firing, cfg)
        while True:
            try:
                stats = await asyncio.to_thread(reminders_pass, cfg)
                if stats["due"]:
                    logger.info("reminders: %s", stats)
                worker_status.tick("reminders", last_pass=stats)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("reminders pass failed: %s", exc)
                worker_status.tick("reminders", error=str(exc) or type(exc).__name__)
            await asyncio.sleep(interval)
    finally:
        worker_status.stopped("reminders")


# ── side-chat grounding ("Ask about these") ──────────────────────────────────

ORIGIN_MAX_DROPS = 40


def origin_digest(cfg: Any, store: Any, ref: str) -> tuple[str, list[str]]:
    """Text and note paths for a side chat on drops.

    *ref* is a comma-separated list of drop ids; a thread id stands for all of
    its drops. Returns ``("", [])`` when nothing matches.
    """
    Drop = _model()
    ids = [i.strip() for i in (ref or "").split(",") if i.strip()][:ORIGIN_MAX_DROPS]
    if not ids:
        return "", []
    tz = _tz(cfg)
    with _db(cfg.db_dsn) as db:
        rows = db.query(Drop).filter(Drop.id.in_(ids)).all()
        thread_ids = [r.id for r in rows if r.kind == "thread"]
        titles = {r.id: r.title for r in rows if r.kind == "thread"}
        picked = [r for r in rows if r.kind == "drop"]
        if thread_ids:
            picked += db.query(Drop).filter(Drop.thread_id.in_(thread_ids)).all()
        seen: set[str] = set()
        unique = []
        for r in sorted(picked, key=lambda r: r.captured_at or datetime.min):
            if r.id not in seen:
                seen.add(r.id)
                unique.append(r)
        unique = unique[:ORIGIN_MAX_DROPS]
        lines = []
        if titles:
            lines.append("Threads: " + ", ".join(t or "Untitled" for t in titles.values()))
        for r in unique:
            when = (
                r.captured_at.replace(tzinfo=timezone.utc).astimezone(tz).strftime("%Y-%m-%d %H:%M")
                if r.captured_at
                else "?"
            )
            text = _snippet(_read_text(store, r.note_key), 600)
            line = f"- {when}" + (f" [{r.title}]" if r.title else "") + f": {text}"
            if r.remind_at is not None:
                due = r.remind_at.replace(tzinfo=timezone.utc).astimezone(tz)
                line += f" (reminder {due:%Y-%m-%d %H:%M}, {r.remind_state or 'off'})"
            lines.append(line)
        paths = [r.note_key for r in unique if r.note_key]
    if not unique:
        return "", []
    header = f"The user's drops (quick notes and reminders), {len(unique)}:"
    return "\n".join([header, *lines]), paths
