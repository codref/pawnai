"""Drops timeline logic: list, edit, nest, accept/reject proposals, delete.

The vault note holds the text; ``portal_drops`` holds structure. See
``pawn_agent/tools/drops_impl.py`` for writing and docs/PORTAL.md "Drops".
"""

from __future__ import annotations

import asyncio
import logging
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


def list_timeline(cfg: Any, store: Any, *, day: str, days: int = 1) -> dict[str, Any]:
    """Drops captured in ``[day, day+days)`` plus the threads they belong to."""
    Drop = _model()
    lo, hi = _day_bounds(cfg, day, days)
    with _db(cfg.db_dsn) as db:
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
        row.updated_at = now
        if fm:
            _write_frontmatter(store, row, **fm)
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
