"""First draft of ``About me.md`` from what Pawn already holds (``pawn-agent me seed``).

Reads the user's People note, ``Goals.md`` and the facts in chat memory, in
batches, and writes a draft next to the other proposals. Nothing enters a
prompt until the user has read it and ran ``pawn-agent me apply``.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any, Callable, Optional

from pawn_agent.core import about_me

logger = logging.getLogger(__name__)

BATCH_CHARS = 14_000
MAX_BATCHES = 24
_USER_RE = re.compile(r"\b(?:the )?user(?:'s)?\b", re.I)

_SYSTEM = "You write a short profile of one person. Reply with one JSON object only."
_RULES = """\
Rules:
- Only lasting things about {name} themselves: who they are, family and friends, home, work, tastes,
  habits, how they want to be answered. Leave out tasks, meetings, other people's affairs, tools,
  files, and anything that is only a guess.
- One short English sentence per fact, without a subject ("Leads the data team at X").
- Real dates instead of ages and "last week". Never passwords, keys or document numbers.
- "section" is one of: {sections}.
Reply: {{"facts": [{{"section": "...", "text": "..."}}]}}, or {{"facts": []}}."""

_MAP = """\
Notes about {name}, collected from meetings and chats. They may be wrong or out of date.

{material}

Pick at most 8 facts worth knowing in every conversation with {name}.
""" + _RULES

_REDUCE = """\
Candidate facts about {name}, from several passes over the same notes:

{material}

Merge them into one profile of at most 25 facts. Join the ones that say the same thing, drop what
is trivial, and when two disagree keep the newer or leave both out.
""" + _RULES


def draft_key(cfg: Any) -> str:
    return about_me.note_key(cfg).rsplit("/", 1)[0] + "/Reviews/about-me-draft.md"


def _user_name(cfg: Any) -> str:
    me = getattr(getattr(cfg, "coworker", None), "me", None) or []
    return next((n.strip() for n in me if isinstance(n, str) and n.strip()), "")


def _people_lines(cfg: Any, name: str, store: Any) -> list[str]:
    from pawn_agent.core.people.notes import read_person_note  # noqa: PLC0415

    if not name:
        return []
    note = read_person_note(cfg, name.lower(), store=store) or read_person_note(
        cfg, name, store=store
    )
    if note is None:
        return []
    out = [note.summary] if note.summary else []
    out += note.facts
    return out + [ln for ln in note.notes.splitlines() if ln.strip()]


def _goal_lines(cfg: Any, store: Any) -> list[str]:
    from pawn_core.vault import VaultError  # noqa: PLC0415

    try:
        text = store.read(getattr(cfg.coworker, "goals_path", None) or "Goals.md")
    except VaultError:
        return []
    return [f"Goal: {ln.strip()}" for ln in text.splitlines() if ln.startswith(("### ", "## "))]


def _chat_lines(cfg: Any) -> list[str]:
    from pawn_agent.core.sallm_factory import resolve_state_dir  # noqa: PLC0415

    path = resolve_state_dir(cfg) / "state.db"
    if not path.is_file():
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute(
            "select text, date(created_at, 'unixepoch') from derivedmemory order by created_at"
        ).fetchall()
    finally:
        con.close()
    return [f"{day}: {text}" for text, day in rows if _USER_RE.search(text or "")]


def batches(lines: list[str]) -> list[str]:
    """Unique lines packed into prompts of at most :data:`BATCH_CHARS`."""
    seen: set[str] = set()
    out: list[str] = []
    part: list[str] = []
    size = 0
    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()[:400]
        if not line or line.lower() in seen:
            continue
        seen.add(line.lower())
        if part and size + len(line) > BATCH_CHARS:
            out.append("\n".join(part))
            part, size = [], 0
        part.append(f"- {line}")
        size += len(line) + 3
    if part:
        out.append("\n".join(part))
    return out


def _facts(raw: str) -> list[dict[str, str]]:
    from pawn_agent.core.coworker.jsonutil import parse_json_value  # noqa: PLC0415

    data = parse_json_value(raw)
    items = data.get("facts") if isinstance(data, dict) else data
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and str(item.get("text") or "").strip():
            section = str(item.get("section") or "")
            out.append(
                {
                    "section": section if section in about_me.SECTIONS else about_me.SECTIONS[0],
                    "text": str(item["text"]).strip()[: about_me.MAX_FACT_CHARS],
                }
            )
    return out


async def seed(
    cfg: Any, *, store: Any = None, on_step: Optional[Callable[[str], None]] = None
) -> tuple[str, str]:
    """Write the draft; returns ``(vault key, text)``."""
    from pawn_agent.core.llm_sub import run as llm_run  # noqa: PLC0415

    say = on_step or (lambda _s: None)
    vault = about_me._store(cfg, store)
    name = _user_name(cfg) or "the user"
    lines = [
        *_goal_lines(cfg, vault),
        *_people_lines(cfg, _user_name(cfg), vault),
        *_chat_lines(cfg),
    ]
    parts = batches(lines)
    if not parts:
        raise about_me.AboutMeError("nothing to draft from: no People note, goals or chat facts")
    if len(parts) > MAX_BATCHES:
        # The newest notes are at the end of each source; keep an even spread.
        step = len(parts) / MAX_BATCHES
        parts = [parts[int(i * step)] for i in range(MAX_BATCHES)]
    common = {"name": name, "sections": ", ".join(about_me.SECTIONS)}
    found: list[dict[str, str]] = []
    for i, part in enumerate(parts, 1):
        say(f"reading {i}/{len(parts)}")
        raw = await llm_run(cfg, _MAP.format(material=part, **common), system_prompt=_SYSTEM)
        found += _facts(raw)
    if len(parts) > 1 and found:
        say("merging")
        material = "\n".join(f"- [{f['section']}] {f['text']}" for f in found)[:40_000]
        raw = await llm_run(cfg, _REDUCE.format(material=material, **common), system_prompt=_SYSTEM)
        found = _facts(raw) or found
    if not found:
        raise about_me.AboutMeError("the model found nothing worth keeping")
    text = about_me._TEMPLATE
    for section in about_me.SECTIONS:
        for fact in found:
            if fact["section"] == section:
                text = about_me.add_line(text, section, about_me._one_line(fact["text"]))
    key = draft_key(cfg)
    vault.write(key, text)
    return key, text


def apply_draft(cfg: Any, *, store: Any = None) -> int:
    """Move the (possibly edited) draft into the live note; returns how many facts it added."""
    from pawn_core.vault import VaultNotFound  # noqa: PLC0415

    vault = about_me._store(cfg, store)
    try:
        text = vault.read(draft_key(cfg))
    except VaultNotFound:
        raise about_me.AboutMeError("no draft: run `pawn-agent me seed` first") from None
    ops = [{"op": "add", "section": s, "text": f} for s, f in about_me.facts(text)]
    done = about_me.apply_ops(cfg, ops, source="seed", explicit=True, store=vault)
    vault.delete(draft_key(cfg))
    return len(done)
