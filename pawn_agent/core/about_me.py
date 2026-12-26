"""What the agent knows about the user: ``{agent_root}/About me.md``.

The note is the only source of truth and the user edits it freely; changes here
are line edits that leave everything else alone. The first part of it (up to
``agent.about_me.prompt_chars``) is in every prompt except locked voice
(:mod:`pawn_agent.core.persona`).

:func:`learn` runs after an interactive turn. It reads only the user's own
words (:func:`turn_guard.own_words`), and every fact must carry an exact quote
from them. Each change is a row in ``agent_memory_log``, shown in the chat with
Undo. A fact the user undid, or deleted from the note, is never learned again.

See docs/PERSONA.md.
"""

from __future__ import annotations

import logging
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from pawn_agent.core.turn_guard import normalize, own_words, said

logger = logging.getLogger(__name__)

SECTIONS = (
    "Who I am",
    "How I like answers",
    "Work",
    "People close to me",
    "Interests",
    "Right now",
)
MAX_OPS = 5
MAX_FACT_CHARS = 220
SAME = 0.8  # word overlap above which two facts say the same thing
REJECTED_LIKE = 0.6  # and above which a new fact is one the user already refused

_TEMPLATE = """---
pawn: about_me
---
# About me

<!-- Pawn reads this in every chat. Edit or delete anything; what you delete is not learned again. -->
"""

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")

# Cheap first check (English, Italian): does the message say anything personal?
_PERSONAL_RE = re.compile(
    r"\b(i'm|i am|i was|i've|i'll|i'd|i (?:have|had|like|love|hate|prefer|work|live|own|play|study|"
    r"speak|turn|need|don't|do not|never|always|usually|can't|really|moved|started|quit)|"
    r"my|mine|we're|we are|our|call me|remember|"
    r"sono|ho|mio|mia|miei|mie|io|preferisco|odio|amo|adoro|detesto|vivo|abito|lavoro|compio|"
    r"studio|suono|chiamami|ricorda|ricordati|mi (?:piace|piacciono|chiamo|serve|interessa|occupo|"
    r"trovo|sono)|non mi|nostr[oaie])\b",
    re.I,
)

_lock = threading.Lock()


class AboutMeError(ValueError):
    pass


# ── the note ─────────────────────────────────────────────────────────────────


def note_key(cfg: Any) -> str:
    from pawn_core.vault import normalize_vault_key  # noqa: PLC0415

    root = getattr(getattr(cfg, "vault", None), "agent_root", "") or "Pawn"
    return f"{normalize_vault_key(root).rstrip('/') or 'Pawn'}/About me.md"


def _settings(cfg: Any) -> Any:
    return getattr(getattr(cfg, "agent", None), "about_me", None)


def _store(cfg: Any, store: Any) -> Any:
    if store is not None:
        return store
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def read_note(cfg: Any, *, store: Any = None) -> str:
    """The note's text, or an empty string when there is none yet."""
    from pawn_core.vault import VaultNotFound  # noqa: PLC0415

    try:
        text: str = _store(cfg, store).read(note_key(cfg))
        return text
    except VaultNotFound:
        return ""


def _body(text: str) -> str:
    from pawn_core.vault import parse_frontmatter  # noqa: PLC0415

    _meta, body = parse_frontmatter(text or "")
    return _COMMENT_RE.sub("", body or "")


def facts(text: str) -> list[tuple[str, str]]:
    """``(section, fact)`` for every bullet, in note order."""
    out: list[tuple[str, str]] = []
    section = ""
    for line in _body(text).splitlines():
        head = _HEADING_RE.match(line)
        if head:
            section = head.group(1)
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            out.append((section, bullet.group(1)))
    return out


def prompt_text(cfg: Any, *, store: Any = None) -> str:
    """The part of the note that goes into the prompt, cut at a line end."""
    conf = _settings(cfg)
    if conf is not None and getattr(conf, "enabled", True) is False:
        return ""
    limit = getattr(conf, "prompt_chars", 2400)
    limit = limit if isinstance(limit, int) else 2400
    kept: list[str] = []
    used = 0
    for line in _body(read_note(cfg, store=store)).splitlines():
        line = line.rstrip()
        if not line or line.startswith("# "):
            continue
        line = f"{line[3:].strip()}:" if line.startswith("## ") else line
        if used + len(line) + 1 > limit:
            break
        kept.append(line)
        used += len(line) + 1
    # A heading left without a line under it says nothing.
    out = [ln for i, ln in enumerate(kept) if not _is_bare_heading(kept, i)]
    return "\n".join(out)


def _is_bare_heading(lines: list[str], i: int) -> bool:
    line = lines[i]
    if not line.endswith(":") or line.lstrip().startswith(("-", "*")):
        return False
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    return not nxt or nxt.rstrip(":") in SECTIONS


def _one_line(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").replace("<!--", "").replace("-->", "")).strip()
    return text.lstrip("-*# ").strip()


def add_line(text: str, section: str, fact: str) -> str:
    """*text* with a bullet at the end of *section* (created in order when missing)."""
    lines = (text or _TEMPLATE).rstrip("\n").splitlines()
    heads = {m.group(1): i for i, ln in enumerate(lines) if (m := _HEADING_RE.match(ln))}
    bullet = f"- {fact}"
    if section in heads:
        at = heads[section]
        end = next(
            (i for i in range(at + 1, len(lines)) if _HEADING_RE.match(lines[i])), len(lines)
        )
        while end > at + 1 and not lines[end - 1].strip():
            end -= 1
        lines.insert(end, bullet)
        if end == at + 1:
            lines.insert(end, "")
    else:
        order = SECTIONS.index(section) if section in SECTIONS else len(SECTIONS)
        later = [
            i for name, i in heads.items() if name in SECTIONS and SECTIONS.index(name) > order
        ]
        block = [f"## {section}", "", bullet]
        if later:
            at = min(later)
            lines[at:at] = [*block, ""]
        else:
            lines += ["", *block]
    return "\n".join(lines) + "\n"


def swap_line(text: str, old: str, new: Optional[str]) -> str:
    """Replace the bullet saying *old* (remove it when *new* is None)."""
    out: list[str] = []
    done = False
    for line in text.splitlines():
        bullet = _BULLET_RE.match(line)
        if not done and bullet and normalize(bullet.group(1)) == normalize(old):
            done = True
            if new is not None:
                out.append(f"- {new}")
            continue
        out.append(line)
    if not done:
        raise AboutMeError(f"not in the note: {old}")
    return "\n".join(out) + "\n"


# ── the log ──────────────────────────────────────────────────────────────────


def _db(cfg: Any) -> Any:
    from sqlalchemy.orm import Session  # noqa: PLC0415

    from pawn_agent.utils.db import get_engine  # noqa: PLC0415

    return Session(get_engine(cfg.db_dsn), expire_on_commit=False)


def _log_rows(cfg: Any) -> list[Any]:
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import AgentMemoryLog  # noqa: PLC0415

    with _db(cfg) as db:
        return list(db.scalars(select(AgentMemoryLog).order_by(AgentMemoryLog.created_at)))


def rejected(rows: Iterable[Any], present: Iterable[str]) -> list[str]:
    """Facts the user took back: undone in the chat, or deleted from the note."""
    here = {normalize(t) for t in present}
    out: list[str] = []
    dropped_by_agent: set[str] = set()
    for row in rows:
        if row.undone_at is None and row.old_text:
            dropped_by_agent.add(normalize(row.old_text))
    for row in rows:
        if row.op == "remove":
            continue
        gone = normalize(row.text) not in here and normalize(row.text) not in dropped_by_agent
        if row.undone_at is not None or gone:
            out.append(row.text)
    return out


_STOP = frozenset(
    "a an and are as at be by for from has have he her his in is it its of on or she that the "
    "their they this to user was with".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", normalize(text)) if w not in _STOP}


def overlap(a: str, b: str) -> float:
    """Shared words over all words (0-1)."""
    x, y = _words(a), _words(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def _ref(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "op": row.op,
        "section": row.section,
        "text": row.text,
        "old_text": row.old_text,
        "undone": row.undone_at is not None,
        "run_id": row.run_id,
    }


def for_conversation(cfg: Any, conversation: str, since: datetime) -> list[dict[str, Any]]:
    """Changes made in *conversation* since then, oldest first (the chat's chips)."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_agent.utils.db import AgentMemoryLog  # noqa: PLC0415

    with _db(cfg) as db:
        rows = db.scalars(
            select(AgentMemoryLog)
            .where(AgentMemoryLog.conversation == conversation, AgentMemoryLog.created_at >= since)
            .order_by(AgentMemoryLog.created_at)
        )
        return [_ref(r) for r in rows]


# ── changing it ──────────────────────────────────────────────────────────────


def apply_ops(
    cfg: Any,
    ops: Iterable[dict[str, Any]],
    *,
    source: str,
    conversation: Optional[str] = None,
    run_id: Optional[str] = None,
    explicit: bool = False,
    store: Any = None,
) -> list[dict[str, Any]]:
    """Write add / replace / remove operations and log them; returns what changed.

    ``explicit`` is the user asking for it (``/remember``): it may bring back a
    fact they had refused before.
    """
    from pawn_agent.core import persona  # noqa: PLC0415
    from pawn_agent.utils.db import AgentMemoryLog  # noqa: PLC0415
    from pawn_core.vault import VaultConflict, owner_writes  # noqa: PLC0415

    ops = list(ops)
    vault = _store(cfg, store)
    key = note_key(cfg)
    with _lock:
        rows = _log_rows(cfg)  # first: without the log nothing may be learned
        for attempt in range(3):
            stat = vault.stat(key)
            text = vault.read(key) if stat is not None else _TEMPLATE
            present = [f for _s, f in facts(text)]
            refused = [] if explicit else rejected(rows, present)
            new_rows: list[Any] = []
            for op in ops:
                kind = str(op.get("op") or "add")
                fact = _one_line(str(op.get("text") or ""))[:MAX_FACT_CHARS]
                old = str(op.get("old") or "")
                section = str(op.get("section") or "")
                if kind in {"add", "replace"}:
                    others = [p for p in present if normalize(p) != normalize(old)]
                    if not fact or any(overlap(fact, p) >= SAME for p in others):
                        continue
                    if any(overlap(fact, r) >= REJECTED_LIKE for r in refused):
                        logger.info("about me: not learning a refused fact again")
                        continue
                try:
                    if kind == "replace":
                        section = next(
                            (s for s, f in facts(text) if normalize(f) == normalize(old)), section
                        )
                        text = swap_line(text, old, fact)
                    elif kind == "remove":
                        section = next(
                            (s for s, f in facts(text) if normalize(f) == normalize(old)), section
                        )
                        text = swap_line(text, old, None)
                    else:
                        section = section if section in SECTIONS else SECTIONS[0]
                        text = add_line(text, section, fact)
                except AboutMeError as exc:
                    logger.info("about me: %s", exc)
                    continue
                present = [f for _s, f in facts(text)]
                new_rows.append(
                    AgentMemoryLog(
                        id=uuid.uuid4().hex[:12],
                        op=kind,
                        section=section,
                        text="" if kind == "remove" else fact,
                        old_text=old or None,
                        quote=(str(op.get("quote") or "")[:500] or None),
                        source=source,
                        conversation=conversation,
                        run_id=run_id,
                        created_at=datetime.now(timezone.utc),
                    )
                )
            if not new_rows:
                return []
            try:
                with _db(cfg) as db:
                    db.add_all(new_rows)
                    db.flush()  # a log that cannot be written stops the note write
                    with owner_writes():
                        if stat is not None:
                            vault.write_if_unchanged(key, text, stat.etag)
                        else:
                            vault.write(key, text)
                    db.commit()
            except VaultConflict:
                if attempt == 2:
                    raise
                continue
            persona.invalidate()
            return [_ref(r) for r in new_rows]
    return []


def undo(cfg: Any, change_id: str, *, store: Any = None) -> dict[str, Any]:
    """Take one change back; the fact will not be learned again."""
    from pawn_agent.core import persona  # noqa: PLC0415
    from pawn_agent.utils.db import AgentMemoryLog  # noqa: PLC0415
    from pawn_core.vault import owner_writes  # noqa: PLC0415

    vault = _store(cfg, store)
    with _lock, _db(cfg) as db:
        row = db.get(AgentMemoryLog, change_id)
        if row is None:
            raise KeyError(change_id)
        if row.undone_at is None:
            row.undone_at = datetime.now(timezone.utc)
            db.flush()
            text = read_note(cfg, store=vault)
            try:
                if row.op == "add":
                    text = swap_line(text, row.text, None)
                elif row.op == "replace":
                    text = swap_line(text, row.text, row.old_text or None)
                else:
                    text = add_line(text, row.section or SECTIONS[0], row.old_text or "")
                with owner_writes():
                    vault.write(note_key(cfg), text)
            except AboutMeError:
                pass  # already gone from the note: remembering the refusal is enough
            db.commit()
        ref = _ref(row)
    persona.invalidate()
    return ref


def remember(cfg: Any, text: str, *, source: str, section: str = "", store: Any = None) -> str:
    """``/remember [Section:] …``: save the user's sentence as they wrote it."""
    head, colon, rest = text.partition(":")
    named = next((s for s in SECTIONS if s.lower() == head.strip().lower()), "")
    if colon and named and rest.strip():
        section, text = named, rest
    fact = _one_line(text)
    done = apply_ops(
        cfg,
        [{"op": "add", "section": section or SECTIONS[0], "text": fact, "quote": text}],
        source=source,
        explicit=True,
        store=store,
    )
    return (
        f"Saved to [[{note_key(cfg)[:-3]}]]: {done[0]['text']}" if done else "I already knew that."
    )


def show(cfg: Any, *, store: Any = None) -> str:
    """``/me``: the note as a chat answer."""
    body = _body(read_note(cfg, store=store)).strip().removeprefix("# About me").strip()
    if not body:
        return (
            "I know nothing about you yet. Tell me in any chat, use /remember <fact>, or run "
            "`pawn-agent me seed` for a first draft."
        )
    link = note_key(cfg)[:-3]
    return f"{body}\n\nThis is [[{link}]]: edit it as you like. What you delete stays deleted."


def forget(
    cfg: Any,
    text: str,
    *,
    source: str,
    conversation: Optional[str] = None,
    run_id: Optional[str] = None,
    store: Any = None,
) -> list[dict[str, Any]]:
    """Remove the bullet closest to *text*; raises when none is close enough."""
    present = [f for _s, f in facts(read_note(cfg, store=store))]
    want = normalize(text)
    best = max(
        present,
        key=lambda f: (want in normalize(f), overlap(want, f)),
        default="",
    )
    if not best or not (want in normalize(best) or overlap(want, best) >= 0.4):
        raise AboutMeError(f"nothing in the note matches {text!r}")
    return apply_ops(
        cfg,
        [{"op": "remove", "old": best}],
        source=source,
        conversation=conversation,
        run_id=run_id,
        store=store,
    )


# ── learning ─────────────────────────────────────────────────────────────────

_SYSTEM = (
    "You keep a short profile of one person, from what they say in chat. Reply with one JSON "
    "object only. Most messages contain nothing worth keeping."
)

_PROMPT = """\
Today is {today}.

Profile so far (numbered):
{profile}

They took these back; never add them again:
{refused}

Their new message:
<message>
{message}
</message>

Did they say something lasting about THEMSELVES? Reply:
{{"ops": [{{"op": "add", "section": "...", "text": "...", "quote": "..."}},
          {{"op": "replace", "line": 3, "text": "...", "quote": "..."}}]}}
or {{"ops": []}}.

Rules:
- Keep: who they are, family and friends, home, work, tastes, habits, how they want to be answered.
- Skip: requests, questions, tasks, plans for today, moods, opinions about a document, anything
  about how a tool or file behaves, anything they did not say about themselves.
- "quote" is copied word for word from their message and proves the fact. No quote, no fact.
- "text" is one short English sentence without a subject ("Born in March 1983", "Prefers short
  answers"). Turn ages and relative dates into real dates.
- Use "replace" when a line is now wrong or can be made more exact.
- "section" is one of: {sections}. "Right now" is for things that will change; add the month.
- Never keep passwords, keys, card or document numbers.
- At most {max_ops} operations.
"""


_AGE_RE = re.compile(r"\b\d{1,3}[ -]years?[ -]old\b|\baged? \d{1,3}\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")


def _dated(text: str) -> str:
    """An age is only true for a while: say when it was."""
    if not _AGE_RE.search(text) or _YEAR_RE.search(text):
        return text
    return f"{text.rstrip(' .')} in {datetime.now(timezone.utc):%B %Y}"


def looks_personal(message: str) -> bool:
    return bool(_PERSONAL_RE.search(own_words(message)))


def _checked(raw: Any, words: str, lines: list[str]) -> list[dict[str, Any]]:
    """Keep only well-formed operations whose quote the user really typed."""
    items = raw.get("ops") if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not said(str(item.get("quote") or ""), words):
            continue
        op = {**item, "op": str(item.get("op") or "add").lower()}
        op["text"] = _dated(str(item.get("text") or ""))
        if op["op"] == "replace":
            try:
                n = int(item.get("line") or 0)
            except (TypeError, ValueError):
                continue
            if not 1 <= n <= len(lines):
                continue
            op["old"] = lines[n - 1]
        elif op["op"] != "add":
            continue
        out.append(op)
    return out[:MAX_OPS]


async def learn(
    cfg: Any,
    message: str,
    *,
    source: str,
    conversation: Optional[str] = None,
    run_id: Optional[str] = None,
    model: Optional[str] = None,
    store: Any = None,
) -> list[dict[str, Any]]:
    """Learn from one user message; returns the changes made. Never raises.

    ``model`` is the turn's own model, so a local server
    does not swap models for this call.
    """
    import asyncio  # noqa: PLC0415
    import copy  # noqa: PLC0415

    conf = _settings(cfg)
    if conf is None or getattr(conf, "enabled", None) is not True:
        return []
    if getattr(conf, "learn", None) is not True or not looks_personal(message):
        return []
    try:
        from pawn_agent.core.coworker.jsonutil import parse_json_value  # noqa: PLC0415
        from pawn_agent.core.llm_sub import run as llm_run  # noqa: PLC0415
        from pawn_agent.utils.model_utils import _apply_model_override  # noqa: PLC0415

        words = own_words(message)
        text = await asyncio.to_thread(read_note, cfg, store=store)
        lines = [f for _s, f in facts(text)]
        rows = await asyncio.to_thread(_log_rows, cfg)
        refused = rejected(rows, lines)[-30:]
        llm_cfg = cfg
        if model:
            llm_cfg = copy.copy(cfg)
            _apply_model_override(llm_cfg, model)
        raw = await llm_run(
            llm_cfg,
            _PROMPT.format(
                today=datetime.now(timezone.utc).strftime("%A %d %B %Y"),
                profile="\n".join(f"{i}. {ln}" for i, ln in enumerate(lines, 1)) or "(empty)",
                refused="\n".join(f"- {r}" for r in refused) or "(none)",
                message=words,
                sections=", ".join(SECTIONS),
                max_ops=MAX_OPS,
            ),
            system_prompt=_SYSTEM,
            think=False,
        )
        ops = _checked(parse_json_value(raw), words, lines)
        if not ops:
            return []
        return await asyncio.to_thread(
            apply_ops,
            cfg,
            ops,
            source=source,
            conversation=conversation,
            run_id=run_id,
            store=store,
        )
    except Exception as exc:  # noqa: BLE001 — learning must never cost the user an answer
        logger.warning("about me: nothing learned from %s: %s", conversation or source, exc)
        return []


_tasks: set[Any] = set()


def learn_later(cfg: Any, message: str, **kwargs: Any) -> None:
    """:func:`learn` in the background, for clients that cannot show the result."""
    import asyncio  # noqa: PLC0415

    if not looks_personal(message):
        return
    task = asyncio.create_task(learn(cfg, message, **kwargs))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
