"""Shifts on the web, and saved articles as evidence (docs/plans/BOARDS_V2.md, phase 4).

Two new kinds of evidence card:

- ``read:{id}``, a **web** card: one page a shift read on the board's top gap,
  with its URL, a quote and the date (``portal_board_reads``). The shift's
  research turn also writes its brief under ``Pawn/Reads/`` (the card links to
  it).
- ``lib:{id}``, an **article** card: a saved Library article. A shift brings in
  articles the Library night job tied to the question or its claims, and
  articles whose title or summary share most of the question's (or a gap's)
  words.

:func:`investigate_web` runs one sallm turn with the ``browse`` skill, as a
research job does (``research.py``), but asks for findings as JSON. Only
pages the browser actually opened count (the device command log, like a
research note's "Pages opened"), and only on hosts the board's Sources allow
(:mod:`board_sources`). Every page opened is kept as a read row, cited or not,
and logged as ``page_read`` / ``page_refused``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from sqlalchemy import select

from pawn_server.core import board_ledger as ledger
from pawn_server.core import board_sources as sources

logger = logging.getLogger(__name__)

SIDES = ("for", "against", "resolves", "context")
_WORD_RE = re.compile(r"[a-zA-ZÀ-ɏ0-9]{4,}")
_STOP = {
    "what",
    "will",
    "would",
    "should",
    "could",
    "does",
    "have",
    "with",
    "that",
    "this",
    "they",
    "their",
    "there",
    "from",
    "about",
    "before",
    "after",
    "into",
    "than",
    "which",
    "when",
    "where",
    "been",
    "were",
    "more",
    "most",
    "first",
    "need",
    "must",
}
_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _models() -> Any:
    from pawn_server.core import portal_models  # noqa: PLC0415

    return portal_models


# ── read rows ────────────────────────────────────────────────────────────────


def read_out(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "board": row.board,
        "shift_id": row.shift_id,
        "url": row.url,
        "host": row.host,
        "title": row.title or row.host,
        "quote": row.quote,
        "why": row.why,
        "status": row.status,
        "note_key": row.note_key,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def add_read(
    dsn: str,
    board: str,
    *,
    url: str,
    title: str = "",
    quote: Optional[str] = None,
    why: Optional[str] = None,
    status: str = "cited",
    note_key: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    m = _models()
    with ledger._session(dsn) as db:
        row = m.PortalBoardRead(
            id=uuid.uuid4().hex[:12],
            board=board,
            shift_id=shift_id,
            url=url[:2000],
            host=sources.host_of(url),
            title=(title or "").strip()[:300],
            quote=(quote or "").strip()[:1200] or None,
            why=(why or "").strip()[:300] or None,
            status=status,
            note_key=note_key,
            created_at=_now(),
        )
        db.add(row)
        db.flush()
        return read_out(row)


def reads_by_id(dsn: str, ids: list[str]) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    m = _models()
    R = m.PortalBoardRead
    with ledger._session(dsn) as db:
        rows = db.scalars(select(R).where(R.id.in_(list(dict.fromkeys(ids))))).all()
        return {r.id: read_out(r) for r in rows}


def list_reads(
    dsn: str, board: str, *, shift_id: Optional[str] = None, limit: int = 200
) -> list[dict[str, Any]]:
    m = _models()
    R = m.PortalBoardRead
    with ledger._session(dsn) as db:
        q = select(R).where(R.board == board)
        if shift_id:
            q = q.where(R.shift_id == shift_id)
        rows = db.scalars(q.order_by(R.created_at.desc()).limit(limit)).all()
        return [read_out(r) for r in rows]


def delete_board(dsn: str, board: str, *, db: Any = None) -> None:
    from sqlalchemy import delete  # noqa: PLC0415

    m = _models()
    with ledger._use(dsn, db) as s:
        s.execute(delete(m.PortalBoardRead).where(m.PortalBoardRead.board == board))


# ── cards ────────────────────────────────────────────────────────────────────


def read_node(r: dict[str, Any]) -> dict[str, Any]:
    """A page a shift read, as a card."""
    return {
        "id": f"read:{r['id']}",
        "kind": "web",
        "title": r["title"] or r["host"],
        "body": r.get("why"),
        "quote": r.get("quote"),
        "status": "live",
        "origin": "web",
        "proposed": False,
        "meta": {
            "url": r["url"],
            "host": r["host"],
            "note_key": r.get("note_key"),
            "at": r.get("created_at"),
            "source_kind": "web",
            "shift_id": r.get("shift_id"),
        },
        "actions": ["pin", "remove"],
    }


def library_rows(dsn: str, ids: list[str]) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    from pawn_agent.utils.db import LibraryItem, _get_session  # noqa: PLC0415

    with _get_session(dsn) as db:
        rows = db.query(LibraryItem).filter(LibraryItem.id.in_(list(dict.fromkeys(ids)))).all()
        return {r.id: _lib_dict(r) for r in rows}


def _lib_dict(r: Any) -> dict[str, Any]:
    return {
        "id": r.id,
        "url": r.url,
        "title": r.title or r.url,
        "site": r.site,
        "summary": r.summary,
        "key_points": list(r.key_points or []),
        "note_path": r.note_path,
        "saved_at": r.saved_at.isoformat() if getattr(r, "saved_at", None) else None,
        "published": r.published,
        "status": r.status,
        "subjects": list((r.origin or {}).get("subjects") or []),
    }


def lib_node(item: dict[str, Any]) -> dict[str, Any]:
    """A saved Library article, as a card."""
    points = [str(p) for p in item.get("key_points") or []][:3]
    return {
        "id": f"lib:{item['id']}",
        "kind": "article",
        "title": item["title"],
        "body": item.get("summary") or ("\n".join(f"- {p}" for p in points) or None),
        "quote": points[0] if points else None,
        "status": "live",
        "origin": "library",
        "proposed": False,
        "meta": {
            "url": item.get("url"),
            "host": item.get("site") or sources.host_of(item.get("url") or ""),
            "note_key": item.get("note_path"),
            "library_id": item["id"],
            "at": item.get("published") or item.get("saved_at"),
            "source_kind": "library",
        },
        "actions": ["pin", "remove"],
    }


def annotation_node(dsn: str, annotation_id: str) -> Optional[dict[str, Any]]:
    """``ann:{id}``: a passage the user marked and what they wrote beside it."""
    from pawn_server.core.annotation_flow import load  # noqa: PLC0415

    note = load(dsn, annotation_id)
    if note is None:
        return None
    return {
        "id": f"ann:{note['id']}",
        "kind": "article",
        "title": note["title"] or note["url"],
        "body": note["body_md"] or None,
        "quote": note["quote"] or None,
        "status": "live",
        "origin": "annotation",
        "proposed": False,
        "meta": {
            "url": note["url"],
            "host": sources.host_of(note["url"]),
            "annotation_id": note["id"],
            "at": note["created_at"],
            "source_kind": "annotation",
        },
        "actions": ["pin", "remove"],
    }


# ── library candidates ───────────────────────────────────────────────────────


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "")} - _STOP


def library_candidates(
    cfg: Any,
    *,
    subject_ids: list[str],
    texts: list[str],
    known: set[str],
    cap: int,
) -> list[tuple[str, str]]:
    """``[(library_id, why)]``: articles tied to the question or its claims by the
    Library night job, then articles that share most of a question's words."""
    if cap <= 0:
        return []
    from pawn_agent.utils.db import LibraryItem, _get_session  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        rows = (
            db.query(LibraryItem)
            .filter(LibraryItem.status != "archived")
            .order_by(LibraryItem.saved_at.desc())
            .limit(800)
            .all()
        )
        items = [_lib_dict(r) for r in rows if getattr(r, "kind", "article") != "audio"]
    out: list[tuple[str, str]] = []
    want = set(subject_ids)
    for it in items:
        if it["id"] in known or len(out) >= cap:
            continue
        for s in it["subjects"]:
            if s.get("subject_id") in want and s.get("relation") in (
                "supports",
                "contradicts",
                "informs",
            ):
                note = str(s.get("note") or "").strip()
                out.append((it["id"], f"your Library ties it to “{s.get('title')}”: {note}"[:300]))
                break
    targets = [(t, _words(t)) for t in texts if t]
    targets = [(t, w) for t, w in targets if len(w) >= 2]
    chosen = {i for i, _ in out}
    for it in items:
        if len(out) >= cap:
            break
        if it["id"] in known or it["id"] in chosen:
            continue
        have = _words(
            f"{it['title']} {it.get('summary') or ''} {' '.join(map(str, it['key_points']))}"
        )
        best = None
        for text, w in targets:
            share = len(w & have) / len(w)
            if share >= 0.5 and len(w & have) >= 2 and (best is None or share > best[0]):
                best = (share, text)
        if best:
            out.append((it["id"], f"saved article on: {best[1][:160]}"))
            chosen.add(it["id"])
    return out


# ── the web turn ─────────────────────────────────────────────────────────────

_WEB_PROMPT = """\
Active skill: browse.
Board shift: read the web to settle one open question on a manager's
investigation board. Work alone: nobody will answer while this runs.

The board asks: {question}
Claims (candidate answers):
{claims}
The gap to close now: {gap}
{other_gaps}
Today: {today}
Sites: {rules}

Steps:
1) Pick the best starting pages (official sources, the project's own site,
   reputable references) and open them with browser_open. Use
   browser_open --interactive and browser_act only to search a site.
2) Read at most {max_pages} pages. Skip ads, logins and unrelated pages.
   Close tabs when done.
3) Answer with a short brief in Markdown (## Summary, ## Key points with [n]
   citations, ## Sources as [n] title — URL), then a ```json block:
   {{"findings": [{{"url": "...", "title": "...", "quote": "exact words from the page",
     "claim": "C1" or null, "side": "for|against|resolves|context",
     "why": "one line: how it bears on the claim or the gap"}}]}}
Cite only pages you actually opened; never invent quotes, numbers or URLs.
An empty findings list is a fine answer when the pages settle nothing.
"""

TurnRunner = Callable[[Any, str, str, Optional[str]], Awaitable[str]]


async def _agent_turn(cfg: Any, prompt: str, session_id: str, model: Optional[str]) -> str:
    from pawn_agent.core.agent_runner import run_agent_turn  # noqa: PLC0415

    try:
        from pawn_server.core.api_server import get_sallm_registry  # noqa: PLC0415

        registry = get_sallm_registry()
    except Exception:  # noqa: BLE001 — outside the server
        from pawn_agent.core.sallm_registry import SallmSessionRegistry  # noqa: PLC0415

        registry = SallmSessionRegistry()
    result = await run_agent_turn(
        cfg=cfg,
        registry=registry,
        prompt=prompt,
        session_id=session_id,
        model=model or None,
        source="board_shift",
        command="research",
    )
    return result.response or ""


# Swapped in tests; the server uses the sallm turn and the device command log.
run_turn: TurnRunner = _agent_turn


def pages_opened(dsn: str, since: datetime, until: datetime) -> list[str]:
    from pawn_server.core.research import pages_opened as opened  # noqa: PLC0415

    return opened(dsn, since, until)


def parse_findings(text: str) -> tuple[str, list[dict[str, Any]]]:
    """The brief without its JSON block, and the findings in it."""
    matches = list(_JSON_RE.finditer(text or ""))
    if not matches:
        return (text or "").strip(), []
    last = matches[-1]
    try:
        data = json.loads(last.group(1))
    except json.JSONDecodeError:
        return (text or "").strip(), []
    brief = ((text or "")[: last.start()] + (text or "")[last.end() :]).strip()
    found = data.get("findings") if isinstance(data, dict) else None
    return brief, [f for f in found or [] if isinstance(f, dict)]


def _same_page(a: str, b: str) -> bool:
    def norm(u: str) -> str:
        u = u.strip().split("#")[0].rstrip("/")
        return re.sub(r"^https?://(www\.)?", "", u.lower())

    return norm(a) == norm(b)


async def investigate_web(
    cfg: Any,
    board: dict[str, Any],
    *,
    question: str,
    claims: list[str],
    gaps: list[str],
    max_pages: int,
    shift_id: str,
    store: Any = None,
) -> dict[str, Any]:
    """Read the web on the top gap. Returns ``{cards: [(ref, why, claim, side)],
    pages, refused, note_key}``; the caller puts the cards in the tray."""
    from pawn_server.core import research  # noqa: PLC0415
    from pawn_server.core.board_shift import _bc  # noqa: PLC0415

    dsn = cfg.db_dsn
    name = board["name"]
    rules = sources.effective(cfg, board)
    gap = gaps[0] if gaps else f"What evidence would answer: {question}"
    prompt = _WEB_PROMPT.format(
        question=question,
        claims="\n".join(f"C{i}. {c[:200]}" for i, c in enumerate(claims, 1)) or "(none yet)",
        gap=gap,
        other_gaps=("Other gaps: " + "; ".join(gaps[1:3])) if len(gaps) > 1 else "",
        today=f"{datetime.now().astimezone():%Y-%m-%d}",
        rules=sources.describe(rules),
        max_pages=max_pages,
    )
    model = _bc(cfg).shift.web_model or getattr(cfg.browse, "research_model", None) or None
    started = _now()
    text = await run_turn(cfg, prompt, f"board-shift:{shift_id}", model)
    finished = _now()
    opened = await asyncio.to_thread(pages_opened, dsn, started, finished)
    brief, findings = parse_findings(text)
    note_key = None
    if store is not None and (brief or opened):
        try:
            from pawn_agent.core.sallm_session import strip_tool_trail  # noqa: PLC0415

            key = research.note_path_for(cfg, gap, None, started)
            note = research.render_note(
                question=f"{gap} (board: {board['title']})",
                url=None,
                body=strip_tool_trail(brief),
                pages=opened,
                job_id=f"board-shift:{shift_id}",
                created=started,
                model=model,
            )
            note_key = await asyncio.to_thread(research._free_key, store, key)
            await asyncio.to_thread(store.write, note_key, note)
        except Exception as exc:  # the brief is a bonus; the cards matter
            logger.warning("shift brief not written for %s: %s", name, exc)
            note_key = None
    cards: list[tuple[str, str, Optional[str], Optional[str]]] = []
    cited: set[str] = set()
    refused: list[str] = []
    for f in findings:
        url = str(f.get("url") or "").strip()
        page = next((p for p in opened if _same_page(p, url)), None)
        if page is None:
            continue  # not opened: never a card
        if not sources.allowed(rules, page):
            continue
        if page in cited:
            continue
        cited.add(page)
        side = str(f.get("side") or "").lower()
        why = str(f.get("why") or "").strip() or f"read looking into: {gap}"
        r = add_read(
            dsn,
            name,
            url=page,
            title=str(f.get("title") or ""),
            quote=str(f.get("quote") or ""),
            why=why,
            note_key=note_key,
            shift_id=shift_id,
        )
        cards.append(
            (
                f"read:{r['id']}",
                why[:300],
                str(f.get("claim") or "").strip().upper() or None,
                side if side in SIDES else None,
            )
        )
    for page in opened:
        if page in cited:
            continue
        ok = sources.allowed(rules, page)
        if not ok:
            refused.append(page)
        add_read(
            dsn,
            name,
            url=page,
            status="read" if ok else "refused",
            why=None if ok else "the board's Sources do not allow this site",
            note_key=note_key,
            shift_id=shift_id,
        )
        ledger.log(
            dsn,
            name,
            "page_read" if ok else "page_refused",
            actor="pawn",
            target_ref=None,
            why=(f"read looking into: {gap}" if ok else "not used: Sources")[:300],
            url=page[:2000],
            shift_id=shift_id,
        )
    for ref, why, _, _ in cards:
        r = reads_by_id(dsn, [ref[5:]]).get(ref[5:]) or {}
        ledger.log(
            dsn,
            name,
            "page_read",
            actor="pawn",
            target_ref=ref,
            why=why,
            url=r.get("url"),
            shift_id=shift_id,
        )
    return {"cards": cards, "pages": opened, "refused": refused, "note_key": note_key}
