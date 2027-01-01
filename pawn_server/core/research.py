"""Research jobs: read the web on a question and write a cited brief.

A ``research`` job (``/v1/jobs`` ``kind: research`` or ``/research`` in chat)
runs one sallm turn with the ``browse`` skill. The agent reads pages with the
browser tools and answers with the brief in Markdown; this module writes it
to ``{agent_root}/Reads/{date} {title}.md`` with frontmatter and a list of
the pages the browser opened while the job ran (from the device command log,
so it does not depend on the model's own citations). See docs/BROWSE.md.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import select

from pawn_agent.core.agent_runner import run_agent_turn
from pawn_agent.core.sallm_registry import SallmSessionRegistry
from pawn_agent.utils.db import DeviceCommand, _get_session
from pawn_core.onion import with_scheme
from pawn_core.vault import VaultNotFound, normalize_vault_key
from pawn_core.vault_config import vault_store_from_config

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+")


def new_research_job_id() -> str:
    return str(uuid4())


def split_request(text: str) -> tuple[str, Optional[str]]:
    """``/research`` text → ``(question, start_url)``.

    A leading URL becomes the start page; the rest is the question.
    """
    text = (text or "").strip()
    first, _, rest = text.partition(" ")
    if _URL_RE.fullmatch(first) or re.fullmatch(r"[\w-]+(\.[\w-]+)+(/\S*)?", first):
        url = with_scheme(first)
        return (rest.strip() or "Read this page and brief me on what it says."), url
    return text, None


def _title(question: str, url: Optional[str]) -> str:
    base = question
    if url and question.startswith("Read this page"):
        base = re.sub(r"^https?://", "", url).split("/")[0]
    base = re.sub(r"[\\/:*?\"<>|#^\[\]]+", " ", base)
    base = re.sub(r"\s+", " ", base).strip(" .,")
    if len(base) > 80:
        base = base[:80].rsplit(" ", 1)[0].rstrip(" ,;")
    return base or "Research"


def note_path_for(cfg: Any, question: str, url: Optional[str], now: datetime) -> str:
    root = normalize_vault_key(cfg.vault.agent_root).rstrip("/") or "Pawn"
    return f"{root}/Reads/{now:%Y-%m-%d} {_title(question, url)}.md"


def build_research_prompt(question: str, url: Optional[str], *, max_pages: int, today: str) -> str:
    lines = [
        "Active skill: browse.",
        "Research job: read the web and write a brief for the user. Work alone: "
        "nobody will answer questions while this runs.",
        "",
        f"Question: {question}",
    ]
    if url:
        lines.append(f"Start page: {url}")
    lines += [
        f"Today: {today}",
        "",
        "Steps:",
        "1) "
        + (
            f"browser_open --url {url}"
            if url
            else "Pick the best starting pages (official sources, the project's own "
            "site, reputable references) and open them with browser_open"
        )
        + ". Use browser_open --interactive and browser_act only to search a "
        "site or page through results.",
        f"2) Read at most {max_pages} pages. Follow links that answer the question; "
        "skip ads, logins and unrelated pages. Close tabs when done.",
        "3) Then answer with the brief itself in Markdown, and nothing else:",
        "   ## Summary — 3 to 6 sentences that answer the question.",
        "   ## Key points — bullets, each ending with its source number like [1].",
        "   ## Open questions — what the pages did not settle (or 'None').",
        "   ## Sources — numbered list: [n] page title — URL.",
        "Cite only pages you actually opened. If pages failed or needed a login, "
        "say so in Open questions. Never invent facts, numbers or URLs.",
    ]
    return "\n".join(lines)


def pages_opened(dsn: str, since: datetime, until: datetime) -> list[str]:
    """Pages the browser landed on in the window (oldest first, deduplicated).

    Every successful browse command reports the tab's URL afterwards, so opens,
    clicks that navigated, ``goto`` and ``back`` all count.
    """
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(DeviceCommand)
            .where(
                DeviceCommand.tool.in_(("browse_read", "browse_act")),
                DeviceCommand.created_at >= since,
                DeviceCommand.created_at <= until,
                DeviceCommand.status == "ok",
            )
            .order_by(DeviceCommand.created_at)
        ).all()
        urls: list[str] = []
        for row in rows:
            args = row.args or {}
            result = row.result or {}
            url = str(
                result.get("url") or (args.get("url") if args.get("op") == "open" else "") or ""
            )
            if url.startswith(("http://", "https://")) and url not in urls:
                urls.append(url)
        return urls


def render_note(
    *,
    question: str,
    url: Optional[str],
    body: str,
    pages: list[str],
    job_id: str,
    created: datetime,
    model: Optional[str],
) -> str:
    def quoted(value: str) -> str:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    meta = [
        "---",
        "pawn: read",
        f"question: {quoted(question)}",
        *([f"start_url: {quoted(url)}"] if url else []),
        f"created: {created:%Y-%m-%dT%H:%M:%SZ}",
        f"job: {job_id}",
        *([f"model: {quoted(model)}"] if model else []),
        "tags: [pawn/read]",
        "---",
        "",
        f"# {_title(question, url)}",
        "",
        f"> {question}",
        "",
        body.strip() or "_The research turn returned no text._",
        "",
    ]
    if pages:
        meta += ["## Pages opened", "", "Pages Pawn's browser opened while this ran:", ""]
        meta += [f"- {p}" for p in pages]
        meta.append("")
    return "\n".join(meta)


async def run_research(
    cfg: Any,
    *,
    question: str,
    url: Optional[str],
    note_path: str,
    job_id: str,
    registry: SallmSessionRegistry,
    model: Optional[str] = None,
    store: Any = None,
) -> str:
    """Run the research turn and write the note. Returns the written note key."""
    if store is None:
        store = vault_store_from_config(cfg)
    started = datetime.now(timezone.utc).replace(tzinfo=None)
    local_today = f"{datetime.now().astimezone():%Y-%m-%d}"
    prompt = build_research_prompt(
        question,
        url,
        max_pages=int(cfg.browse.research_max_pages),
        today=local_today,
    )
    chosen = model or cfg.browse.research_model or None
    result = await run_agent_turn(
        cfg=cfg,
        registry=registry,
        prompt=prompt,
        session_id=f"research:{job_id}",
        model=chosen,
        source="research",
        command="research",
    )
    from pawn_agent.core.sallm_session import strip_tool_trail  # noqa: PLC0415

    body = strip_tool_trail(result.response or "")
    finished = datetime.now(timezone.utc).replace(tzinfo=None)
    pages = await asyncio.to_thread(pages_opened, cfg.db_dsn, started, finished)
    note = render_note(
        question=question,
        url=url,
        body=body,
        pages=pages,
        job_id=job_id,
        created=started,
        model=chosen,
    )
    key = await asyncio.to_thread(_free_key, store, note_path)
    await asyncio.to_thread(store.write, key, note)
    return key


def _free_key(store: Any, key: str) -> str:
    """*key*, or ``… (2).md`` etc. when a note is already there."""
    stem = key.removesuffix(".md")
    for n in range(1, 50):
        candidate = key if n == 1 else f"{stem} ({n}).md"
        try:
            store.read(candidate)
        except VaultNotFound:
            return candidate
    return f"{stem} {uuid4().hex[:6]}.md"
