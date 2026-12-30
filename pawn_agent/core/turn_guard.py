"""What happened in the conversation so far, read back from sallm's transcript.

CliTools run as subprocesses and see only their arguments. The two tools that
write what the agent carries into every chat (``about_me``, ``self_write``)
need more: whether this turn read outside content (a page could try to plant
text that follows the user everywhere), and what the user really typed.

sallm stores each tool step before the next one runs, so ``state.db`` has both.
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any

#: Tools whose output is written by somebody other than the user or Pawn.
UNTRUSTED_TOOLS = frozenset(
    {
        "browser_open", "browser_read", "browser_act", "recipe_run", "browse_run",
        "web_history_search", "web_page_show", "library_read", "library_search",
        "annotations_search",
        "copilot_ask", "page_agent_ask", "workflow_run", "workflow_open", "slot_read",
        "slot_click", "slot_write", "pulse_feed", "pulse_show", "outlook_calendar", "phone_events",
    }
)  # fmt: skip

_RUN_RE = re.compile(r"```run[^\n]*\n(.*?)(?:```|\Z)", re.S)
_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
_CONTEXT_RE = re.compile(r"\n+---\nContext from (?:the board and )?the user's ", re.S)

#: A longer message is mostly pasted text: nothing personal is read from it.
OWN_WORDS_MAX = 1500


def own_words(message: str) -> str:
    """What the user typed: without attached context, code fences and quoted lines.

    Empty when the message is long enough to be a paste.
    """
    text = _CONTEXT_RE.split(message or "", maxsplit=1)[0]
    text = _FENCE_RE.sub(" ", text)
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith((">", "|"))]
    text = "\n".join(lines).strip()
    return text if len(text) <= OWN_WORDS_MAX else ""


def normalize(text: str) -> str:
    """Lower case, straight quotes, single spaces: for comparing wording."""
    text = (text or "").lower().replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def said(quote: str, words: str) -> bool:
    """True when *quote* is an exact stretch of what the user typed."""
    q = normalize(quote).strip(" .,;:!?\"'")
    return len(q) >= 6 and q in normalize(words)


def _rows(cfg: Any, conversation: str, limit: int) -> list[tuple[str, str, str]]:
    from pawn_agent.core.sallm_factory import resolve_state_dir  # noqa: PLC0415

    path = resolve_state_dir(cfg) / "state.db"
    if not conversation or not path.is_file():
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute(
            "select role, kind, content from message where session_id = ? "
            "order by seq desc, id desc limit ?",
            (conversation, limit),
        ).fetchall()
    finally:
        con.close()
    return [(str(r), str(k), str(c or "")) for r, k, c in rows]


def turn_tools(cfg: Any, conversation: str) -> set[str]:
    """Tools that already ran in the current turn of *conversation*."""
    names: set[str] = set()
    for role, kind, content in _rows(cfg, conversation, 400):
        if role == "user" and kind == "chat":
            break
        if role != "assistant" or kind != "tool":
            continue
        for body in _RUN_RE.findall(content):
            names.update(ln.split()[0] for ln in body.splitlines() if ln.strip())
    return names


def untrusted_in_turn(cfg: Any, conversation: str) -> set[str]:
    return turn_tools(cfg, conversation) & UNTRUSTED_TOOLS


def parent_run_id() -> str:
    """The agent run this tool process belongs to (``lineage_env``), or ""."""
    return (os.environ.get("PAWN_PARENT_RUN_ID") or "").strip()


def _run_source(cfg: Any, run_id: str) -> str:
    from sqlalchemy import select  # noqa: PLC0415
    from sqlalchemy.orm import Session  # noqa: PLC0415

    from pawn_agent.utils.db import AgentRun, get_engine  # noqa: PLC0415

    with Session(get_engine(cfg.db_dsn)) as db:
        return str(db.scalar(select(AgentRun.source).where(AgentRun.id == run_id)) or "")


def refuse_memory_write(cfg: Any, conversation: str) -> str:
    """Why this turn may not change what every chat starts with, or "" when it may.

    Only a turn the user is part of may, and only while nothing written by
    somebody else was read in it.
    """
    from pawn_agent.core.persona import INTERACTIVE_SOURCES  # noqa: PLC0415

    run_id = parent_run_id()
    if run_id and _run_source(cfg, run_id) not in INTERACTIVE_SOURCES:
        return "not in a background run: this is only written while talking with the user"
    outside = untrusted_in_turn(cfg, conversation)
    if outside:
        return (
            f"not in a turn that read outside content ({', '.join(sorted(outside))}). "
            "Do it in a later turn if it still matters"
        )
    return ""


def user_words(cfg: Any, conversation: str, messages: int = 4) -> str:
    """The user's own words in the last few messages of *conversation*."""
    out: list[str] = []
    for role, kind, content in _rows(cfg, conversation, 400):
        if role == "user" and kind == "chat":
            out.append(own_words(content))
            if len(out) >= messages:
                break
    return "\n".join(out)
