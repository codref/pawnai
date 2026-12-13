"""Browsing history ("Trail") from the browser companion.

The extension records every visit (URL, title, time, how long the tab was in
front) and, for pages the user stayed on past ``web_trail.dwell_text_s``,
sends the rendered page once; the readable text is kept on ``web_pages`` and
chunked into ``knowledge_chunks`` (``source_kind: web_page``) so "that pricing
page from March about vector DBs" can be found by meaning, not only by words.

Pages are keyed by canonical URL (``reader.canonical_url``), like web notes.
Hosts on ``web_trail.denylist`` are refused here too, whatever the client sent.
Times are stored as naive UTC. See docs/BROWSER_COMPANION.md#trail.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

from sqlalchemy import and_, delete, func, or_, select

from pawn_core.database import _get_session
from pawn_server.core.portal_models import WebPage, WebVisit

logger = logging.getLogger(__name__)

SOURCE_KIND = "web_page"
MAX_BATCH = 500
MAX_DWELL_S = 12 * 3600
#: Cosine distance past which a semantic hit is noise.
MAX_DISTANCE = 0.75
_PRUNE_EVERY_S = 3600.0
_last_prune = 0.0


class TrailError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── config / urls ──────────────────────────────────────────────────────────────


def trail_config(cfg: Any) -> Any:
    found = getattr(cfg, "web_trail", None)
    if found is not None:
        return found
    from pawn_agent.utils.config import WebTrailConfig  # noqa: PLC0415

    return WebTrailConfig()


def client_config(cfg: Any) -> dict[str, Any]:
    """What the extension needs to record: on/off, dwell threshold, denylist."""
    tc = trail_config(cfg)
    return {
        "enabled": bool(tc.enabled),
        "dwell_text_s": int(tc.dwell_text_s),
        "denylist": list(tc.denylist or []),
        "retention_days": int(tc.retention_days),
    }


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def host_denied(host: str, patterns: Iterable[str]) -> bool:
    """True when *host* matches a denylist entry: exact host, ``*.example.com``
    (the domain and its subdomains) or any other glob."""
    host = (host or "").lower().strip(".")
    if not host:
        return True
    for raw in patterns or []:
        pat = str(raw or "").strip().lower()
        if not pat:
            continue
        if pat.startswith("*.") and (host == pat[2:] or host.endswith(pat[1:])):
            return True
        if host == pat or fnmatch.fnmatchcase(host, pat):
            return True
    return False


def canonical(cfg: Any, url: str) -> Optional[str]:
    """The page key for *url*, or None when it must not be recorded."""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    raw = (url or "").strip()
    parts = urlparse(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    if host_denied(parts.hostname, trail_config(cfg).denylist):
        return None
    return canonical_url(raw)


def _require_enabled(cfg: Any) -> None:
    if not trail_config(cfg).enabled:
        raise TrailError("browsing history is off (web_trail.enabled)", 409)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.replace(tzinfo=timezone.utc).isoformat() if value else None


def parse_time(value: Any) -> Optional[datetime]:
    """ISO string or epoch milliseconds → naive UTC."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000.0, timezone.utc).replace(tzinfo=None)
    try:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def source_ref(page_id: str) -> str:
    return f"web:{page_id}"


# ── views ──────────────────────────────────────────────────────────────────────


def page_view(page: WebPage, *, snippet: str = "", score: Optional[float] = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": page.id,
        "url": page.url_canonical,
        "open_url": page.url,
        "title": page.title or page.domain,
        "domain": page.domain,
        "first_seen": _iso(page.first_seen),
        "last_seen": _iso(page.last_seen),
        "visit_count": page.visit_count,
        "dwell_total_s": page.dwell_total_s,
        "has_text": bool(page.excerpt),
        "indexed": page.indexed_at is not None,
        "library_id": page.library_id,
    }
    if snippet:
        out["snippet"] = snippet
    if score is not None:
        out["score"] = round(score, 4)
    return out


def visit_view(visit: WebVisit, page: WebPage) -> dict[str, Any]:
    return {
        "id": visit.id,
        "visited_at": _iso(visit.visited_at),
        "left_at": _iso(visit.left_at),
        "dwell_s": visit.dwell_s,
        "referrer": visit.referrer,
        "transition": visit.transition,
        "device": visit.device,
        "page": page_view(page),
    }


# ── recording ──────────────────────────────────────────────────────────────────


def _get_page(db: Any, ref: str) -> Optional[WebPage]:
    return db.scalars(select(WebPage).where(WebPage.url_canonical == ref)).first()


def _ensure_page(db: Any, ref: str, url: str, title: str, at: datetime) -> WebPage:
    page = _get_page(db, ref)
    if page is None:
        page = WebPage(
            id=str(uuid.uuid4()),
            url_canonical=ref,
            url=url,
            title=(title or "").strip()[:500],
            domain=domain_of(ref),
            first_seen=at,
            last_seen=at,
            visit_count=0,
            dwell_total_s=0,
            text_chars=0,
        )
        db.add(page)
        db.flush()
    return page


def record_visits(cfg: Any, visits: list[dict[str, Any]]) -> dict[str, int]:
    """Store a batch of visits. Idempotent by visit ``id``: sending a visit
    again (its tab stayed open longer) only updates ``left_at`` / ``dwell_s``."""
    _require_enabled(cfg)
    if len(visits) > MAX_BATCH:
        raise TrailError(f"at most {MAX_BATCH} visits per batch")
    stored = updated = skipped = 0
    with _get_session(cfg.db_dsn) as db:
        for raw in visits:
            vid = str(raw.get("id") or "").strip()[:80]
            url = str(raw.get("url") or "").strip()
            at = parse_time(raw.get("visited_at"))
            ref = canonical(cfg, url) if url else None
            if not vid or not ref or at is None:
                skipped += 1
                continue
            left = parse_time(raw.get("left_at"))
            dwell = max(0, min(MAX_DWELL_S, int(raw.get("dwell_s") or 0)))
            title = str(raw.get("title") or "").strip()[:500]
            existing = db.get(WebVisit, vid)
            if existing is not None:
                page = db.get(WebPage, existing.page_id)
                delta = max(0, dwell - existing.dwell_s)
                existing.dwell_s = max(existing.dwell_s, dwell)
                if left and (existing.left_at is None or left > existing.left_at):
                    existing.left_at = left
                if page is not None:
                    page.dwell_total_s += delta
                    if title:
                        page.title = title
                updated += 1
                continue
            page = _ensure_page(db, ref, url, title, at)
            db.add(
                WebVisit(
                    id=vid,
                    page_id=page.id,
                    visited_at=at,
                    left_at=left,
                    dwell_s=dwell,
                    referrer=(str(raw.get("referrer") or "")[:2000] or None),
                    transition=(str(raw.get("transition") or "")[:40] or None),
                    device=(str(raw.get("device") or "")[:120] or None),
                )
            )
            page.visit_count += 1
            page.dwell_total_s += dwell
            page.url = url
            if title:
                page.title = title
            if page.first_seen is None or at < page.first_seen:
                page.first_seen = at
            if page.last_seen is None or at > page.last_seen:
                page.last_seen = at
            stored += 1
    maybe_prune(cfg)
    return {"stored": stored, "updated": updated, "skipped": skipped}


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def ingest_text(
    cfg: Any, *, url: str, title: str = "", html: str = "", text: str = ""
) -> dict[str, Any]:
    """Keep the readable text of a page the user stayed on. Returns
    ``{"page_id", "changed", "chars"}``; ``changed`` means it should be indexed."""
    _require_enabled(cfg)
    ref = canonical(cfg, url)
    if not ref:
        raise TrailError("this page is not recorded (not http(s) or on the denylist)", 403)
    body = ""
    if html.strip():
        from pawn_server.core.reader import extract_article  # noqa: PLC0415

        article = extract_article(html, url, title=title, fallback_text=text)
        body = article.markdown
        title = title or article.title
    elif text.strip():
        body = re.sub(r"[ \t]+", " ", text).strip()
    body = body[: max(0, int(trail_config(cfg).max_text_chars))].strip()
    if not body:
        raise TrailError("no readable text on the page")
    digest = _text_hash(body)
    with _get_session(cfg.db_dsn) as db:
        page = _ensure_page(db, ref, url, title, _now())
        if title and not page.title:
            page.title = title.strip()[:500]
        if page.text_hash == digest and page.excerpt:
            return {"page_id": page.id, "changed": False, "chars": page.text_chars}
        page.excerpt = body
        page.text_hash = digest
        page.text_chars = len(body)
        page.indexed_at = None
        return {"page_id": page.id, "changed": True, "chars": len(body)}


def index_page(cfg: Any, page_id: str) -> int:
    """Chunk + embed the page's text into knowledge_chunks. Never raises."""
    if not trail_config(cfg).index:
        return 0
    with _get_session(cfg.db_dsn) as db:
        page = db.get(WebPage, page_id)
        if page is None or not page.excerpt:
            return 0
        doc = f"# {page.title or page.domain}\n{page.url_canonical}\n\n{page.excerpt}"
    try:
        from pawn_core import knowledge_index  # noqa: PLC0415

        n = knowledge_index.index_text(
            cfg, source_kind=SOURCE_KIND, source_ref=source_ref(page_id), text=doc
        )
    except Exception as exc:  # noqa: BLE001 — no embedder / no pgvector: lexical search still works
        logger.info("web_trail: indexing %s failed: %s", page_id, exc)
        return 0
    with _get_session(cfg.db_dsn) as db:
        page = db.get(WebPage, page_id)
        if page is not None:
            page.indexed_at = _now()
    return n


# ── reading ────────────────────────────────────────────────────────────────────


def _in_range(stmt: Any, date_from: Optional[datetime], date_to: Optional[datetime]) -> Any:
    if date_from is None and date_to is None:
        return stmt
    conds = [WebVisit.page_id == WebPage.id]
    if date_from is not None:
        conds.append(WebVisit.visited_at >= date_from)
    if date_to is not None:
        conds.append(WebVisit.visited_at < date_to)
    return stmt.where(select(WebVisit.id).where(and_(*conds)).exists())


def _domain_filter(stmt: Any, domain: str) -> Any:
    d = (domain or "").strip().lower()
    if d.startswith("www."):
        d = d[4:]
    if not d:
        return stmt
    return stmt.where(or_(WebPage.domain == d, WebPage.domain.like(f"%.{d}")))


def _snippet(text: str, terms: list[str], width: int = 220) -> str:
    body = re.sub(r"\s+", " ", text or "").strip()
    if not body:
        return ""
    low = body.lower()
    pos = min((p for p in (low.find(t) for t in terms) if p >= 0), default=-1)
    if pos < 0:
        return body[:width] + ("…" if len(body) > width else "")
    start = max(0, pos - width // 3)
    piece = body[start : start + width]
    return ("…" if start else "") + piece + ("…" if start + width < len(body) else "")


def search(
    cfg: Any,
    q: str,
    *,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    domain: str = "",
    limit: int = 20,
    semantic: bool = True,
) -> list[dict[str, Any]]:
    """Pages matching *q*: every word in title / URL / text, merged with the
    nearest text chunks by meaning. Best first, one row per page."""
    terms = [t.lower() for t in re.findall(r"\w[\w.-]*", q or "") if len(t) > 1][:8]
    limit = max(1, min(100, int(limit)))
    scores: dict[str, float] = {}
    snippets: dict[str, str] = {}
    with _get_session(cfg.db_dsn) as db:
        stmt = select(WebPage)
        stmt = _in_range(stmt, date_from, date_to)
        stmt = _domain_filter(stmt, domain)
        if terms:
            for t in terms:
                like = f"%{t}%"
                stmt = stmt.where(
                    or_(
                        func.lower(WebPage.title).like(like),
                        func.lower(WebPage.url_canonical).like(like),
                        func.lower(func.coalesce(WebPage.excerpt, "")).like(like),
                    )
                )
        stmt = stmt.order_by(WebPage.last_seen.desc()).limit(limit * 3)
        lexical = list(db.scalars(stmt))
        for rank, page in enumerate(lexical):
            title_hit = all(t in (page.title or "").lower() for t in terms) if terms else True
            scores[page.id] = (1.0 if title_hit else 0.8) - rank * 0.001
            snippets[page.id] = _snippet(page.excerpt or "", terms)

        if semantic and terms and trail_config(cfg).index:
            for hit in _semantic(cfg, q, limit * 3):
                pid = hit["source_ref"].removeprefix("web:")
                score = max(0.0, 1.0 - float(hit["distance"]))
                if score > scores.get(pid, 0.0) or pid not in snippets:
                    snippets[pid] = _snippet(hit["text"], terms) or snippets.get(pid, "")
                scores[pid] = max(scores.get(pid, 0.0), score)

        ids = sorted(scores, key=lambda k: -scores[k])
        pages = {p.id: p for p in db.scalars(select(WebPage).where(WebPage.id.in_(ids)))}
        # Semantic hits obey the same filters as lexical ones.
        if date_from or date_to or domain:
            allowed = set(
                db.scalars(
                    _domain_filter(
                        _in_range(select(WebPage.id).where(WebPage.id.in_(ids)), date_from, date_to),
                        domain,
                    )
                )
            )
            ids = [i for i in ids if i in allowed]
        out = [
            page_view(pages[i], snippet=snippets.get(i, ""), score=scores[i])
            for i in ids
            if i in pages
        ]
    return out[:limit]


def _semantic(cfg: Any, q: str, limit: int) -> list[dict[str, Any]]:
    try:
        from pawn_core import knowledge_index  # noqa: PLC0415

        return knowledge_index.search_chunks(
            cfg, q, limit=limit, kind=SOURCE_KIND, max_distance=MAX_DISTANCE
        )
    except Exception as exc:  # noqa: BLE001 — no embedder / no pgvector
        logger.debug("web_trail: semantic search unavailable: %s", exc)
        return []


def list_visits(
    cfg: Any,
    *,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    domain: str = "",
    q: str = "",
    limit: int = 300,
) -> list[dict[str, Any]]:
    """Visits newest first (the Trail timeline), with their page."""
    limit = max(1, min(2000, int(limit)))
    with _get_session(cfg.db_dsn) as db:
        stmt = select(WebVisit, WebPage).join(WebPage, WebPage.id == WebVisit.page_id)
        if date_from is not None:
            stmt = stmt.where(WebVisit.visited_at >= date_from)
        if date_to is not None:
            stmt = stmt.where(WebVisit.visited_at < date_to)
        stmt = _domain_filter(stmt, domain)
        for t in [t.lower() for t in (q or "").split() if t][:8]:
            like = f"%{t}%"
            stmt = stmt.where(
                or_(func.lower(WebPage.title).like(like), func.lower(WebPage.url_canonical).like(like))
            )
        rows = db.execute(stmt.order_by(WebVisit.visited_at.desc()).limit(limit)).all()
        return [visit_view(v, p) for v, p in rows]


def page_trail(cfg: Any, url: str) -> Optional[dict[str, Any]]:
    """The Trail line of the rail's "This page" (None when never visited)."""
    ref = canonical(cfg, url)
    if not ref:
        return None
    try:
        with _get_session(cfg.db_dsn) as db:
            page = _get_page(db, ref)
            return page_view(page) if page is not None else None
    except Exception:  # noqa: BLE001 — table missing on an old DB
        return None


def get_page(cfg: Any, page_id: str = "", *, url: str = "", visits: int = 20) -> dict[str, Any]:
    """One page with its recent visits and text (for ``web_page_show``)."""
    with _get_session(cfg.db_dsn) as db:
        page = None
        if page_id:
            page = db.get(WebPage, page_id)
        elif url:
            ref = canonical(cfg, url)
            page = _get_page(db, ref) if ref else None
        if page is None:
            raise TrailError("page not found in the browsing history", 404)
        rows = db.scalars(
            select(WebVisit)
            .where(WebVisit.page_id == page.id)
            .order_by(WebVisit.visited_at.desc())
            .limit(max(1, visits))
        )
        out = page_view(page)
        out["text"] = page.excerpt or ""
        out["visits"] = [
            {
                "visited_at": _iso(v.visited_at),
                "dwell_s": v.dwell_s,
                "referrer": v.referrer,
                "device": v.device,
            }
            for v in rows
        ]
        return out


# ── forgetting ─────────────────────────────────────────────────────────────────


def _drop_pages(cfg: Any, db: Any, ids: list[str]) -> None:
    if not ids:
        return
    db.execute(delete(WebVisit).where(WebVisit.page_id.in_(ids)))
    db.execute(delete(WebPage).where(WebPage.id.in_(ids)))
    try:
        from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

        for pid in ids:
            delete_source(cfg.db_dsn, source_ref(pid))
    except Exception as exc:  # noqa: BLE001 — no knowledge table (tests, old DB)
        logger.debug("web_trail: could not drop chunks: %s", exc)


def delete_page(cfg: Any, page_id: str) -> None:
    with _get_session(cfg.db_dsn) as db:
        if db.get(WebPage, page_id) is None:
            raise TrailError("page not found", 404)
        _drop_pages(cfg, db, [page_id])


def forget(
    cfg: Any,
    *,
    domain: str = "",
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> dict[str, int]:
    """Delete visits on *domain* and/or in [date_from, date_to); pages left
    with no visits go too, with their text and chunks. Needs at least one filter."""
    if not domain.strip() and date_from is None and date_to is None:
        raise TrailError("say what to forget: a domain, a time range or both")
    with _get_session(cfg.db_dsn) as db:
        page_q = _domain_filter(select(WebPage.id), domain)
        stmt = select(WebVisit.id, WebVisit.page_id).where(WebVisit.page_id.in_(page_q))
        if date_from is not None:
            stmt = stmt.where(WebVisit.visited_at >= date_from)
        if date_to is not None:
            stmt = stmt.where(WebVisit.visited_at < date_to)
        rows = db.execute(stmt).all()
        visit_ids = [r[0] for r in rows]
        touched = {r[1] for r in rows}
        for i in range(0, len(visit_ids), 500):
            db.execute(delete(WebVisit).where(WebVisit.id.in_(visit_ids[i : i + 500])))
        # A domain-only forget also drops pages recorded without visits (text only).
        if domain.strip() and date_from is None and date_to is None:
            touched |= set(db.scalars(page_q))
        empty = _orphans(db, touched)
        _recount(db, touched - set(empty))
        _drop_pages(cfg, db, empty)
        return {"visits": len(visit_ids), "pages": len(empty)}


def _orphans(db: Any, page_ids: set[str]) -> list[str]:
    if not page_ids:
        return []
    with_visits = set(
        db.scalars(select(WebVisit.page_id).where(WebVisit.page_id.in_(page_ids)).distinct())
    )
    return [p for p in page_ids if p not in with_visits]


def _recount(db: Any, page_ids: set[str]) -> None:
    for pid in page_ids:
        page = db.get(WebPage, pid)
        if page is None:
            continue
        count, dwell, first, last = db.execute(
            select(
                func.count(WebVisit.id),
                func.coalesce(func.sum(WebVisit.dwell_s), 0),
                func.min(WebVisit.visited_at),
                func.max(WebVisit.visited_at),
            ).where(WebVisit.page_id == pid)
        ).one()
        page.visit_count = int(count)
        page.dwell_total_s = int(dwell)
        page.first_seen = first
        page.last_seen = last


def prune(cfg: Any) -> dict[str, int]:
    """Apply ``web_trail.retention_days``."""
    days = int(trail_config(cfg).retention_days or 0)
    if days <= 0:
        return {"visits": 0, "pages": 0}
    return forget(cfg, date_to=_now() - timedelta(days=days))


def maybe_prune(cfg: Any) -> None:
    global _last_prune
    if time.monotonic() - _last_prune < _PRUNE_EVERY_S:
        return
    _last_prune = time.monotonic()
    try:
        prune(cfg)
    except Exception as exc:  # noqa: BLE001
        logger.warning("web_trail: prune failed: %s", exc)
