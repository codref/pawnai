"""Chat slash commands for ideas, goals, and inbox triage.

``/idea``, ``/goal``, ``/park``, ``/goals``, and ``/inbox`` run here and do
not start a model turn. A normal prompt never writes Goals.md; that file
changes only from ``/goal``, ``/park``, and ``/goal apply``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional

from pawn_agent.utils.config import AgentConfig
from pawn_core.goals import GoalInsertError, insert_goal_thread
from pawn_core.vault import VaultError

logger = logging.getLogger(__name__)

SLASH_HELP = (
    "Supported slash commands: /idea <line>, /event <title> [when], "
    "/research <question or URL>, "
    "/goal <line>, /goal apply, /park <line>, /goals, /inbox, /me, /remember <fact>, "
    "/model [id|reset], /stats, /reset, /exit, /quit. "
    "Triage an inbox item with todo, file, task, delete, ignore, or later plus its id."
)

_IDEA_USAGE = "Usage: /idea <one line>\nExample: /idea implement multi-model in pawnai"
_DROP_USAGE = (
    "Usage: /drop <text>   (alias /note)\n"
    "Example: /drop Ask Anna about the quote. Prefix !task to also extract tasks.\n"
    "Saves one note under Pawn/Drops/ and adds it to the portal Drops timeline."
)
_EVENT_USAGE = (
    "Usage: /event <title> [when]\n"
    "Example: /event Product weekly 2026-10-28T10:00\n"
    "Writes a planner event note under Pawn/Events/."
)
_GOAL_USAGE = (
    "Usage: /goal <one line>\n"
    "Writes an Active thread in Goals.md. /goal apply writes the latest proposal."
)
_REMEMBER_USAGE = (
    "Usage: /remember <one fact about you>\n"
    "Example: /remember I am allergic to nuts\n"
    "/me shows everything Pawn knows about you."
)
_PARK_USAGE = "Usage: /park <one line>\nAdds a Parked thread in Goals.md."
_RESEARCH_USAGE = (
    "Usage: /research <question>  or  /research <URL> [what to look for]\n"
    "Example: /research new CVEs for nginx 1.26 this month\n"
    "Pawn reads the web in the background and writes a cited brief under Pawn/Reads/."
)

_PARK_DO = "Link related notes and develop the idea. Do not notify."


@dataclass(frozen=True)
class ChatResolution:
    """What a chat surface should do with one user message."""

    mode: str  # "reply" shows text; "prompt" runs the agent with text
    text: str
    rewritten: bool = False
    skill: str = ""  # with mode "prompt": pin this turn to a user skill


@dataclass(frozen=True)
class _Directive:
    """Internal classification. ``kind`` is prompt, usage, direct, or triage."""

    kind: str
    text: str = ""
    command: str = ""
    arg: str = ""
    extra: str = ""


def _command_arg(text: str, command: str) -> Optional[str]:
    """Return the text after ``/command`` when the first word matches."""
    head, _, tail = text.partition(" ")
    if head.lower() != command:
        return None
    return tail.strip()


def classify_chat_text(text: str, *, triage: bool = False) -> _Directive:
    """Classify one chat message. Call :func:`resolve_chat_message` to run it."""
    raw = (text or "").strip()
    if not raw:
        return _Directive("prompt", "")

    idea = _command_arg(raw, "/idea")
    if idea is not None:
        if not idea:
            return _Directive("usage", _IDEA_USAGE)
        return _Directive("direct", command="idea", arg=idea)

    for name in ("/drop", "/note"):
        drop = _command_arg(raw, name)
        if drop is not None:
            if not drop:
                return _Directive("usage", _DROP_USAGE)
            return _Directive("direct", command="drop", arg=drop)

    event = _command_arg(raw, "/event")
    if event is not None:
        if not event:
            return _Directive("usage", _EVENT_USAGE)
        return _Directive("direct", command="event", arg=event)

    goal = _command_arg(raw, "/goal")
    if goal is not None:
        if not goal:
            return _Directive("usage", _GOAL_USAGE)
        if goal.lower() == "apply":
            return _Directive("direct", command="goal_apply")
        return _Directive("direct", command="goal", arg=goal)

    research = _command_arg(raw, "/research")
    if research is not None:
        if not research:
            return _Directive("usage", _RESEARCH_USAGE)
        return _Directive("direct", command="research", arg=research)

    park = _command_arg(raw, "/park")
    if park is not None:
        if not park:
            return _Directive("usage", _PARK_USAGE)
        return _Directive("direct", command="park", arg=park)

    fact = _command_arg(raw, "/remember")
    if fact is not None:
        if not fact:
            return _Directive("usage", _REMEMBER_USAGE)
        return _Directive("direct", command="remember", arg=fact)

    if raw.lower() == "/me":
        return _Directive("direct", command="me")
    if raw.lower() == "/goals":
        return _Directive("direct", command="goals")
    if raw.lower() == "/inbox":
        return _Directive("direct", command="inbox")

    if triage:
        from pawn_agent.core.emergence.provocations import parse_verdict  # noqa: PLC0415

        verdict = parse_verdict(raw)
        if verdict is not None:
            return _Directive("direct", command="provocation", arg=verdict[1], extra=verdict[0])

        from pawn_agent.core.coworker.actions import parse_coworker_command  # noqa: PLC0415

        parsed = parse_coworker_command(raw)
        if parsed is not None:
            action, item_id, arg = parsed
            return _Directive("triage", command=action, arg=item_id, extra=arg or "")

    return _Directive("prompt", raw)


def _store(cfg: AgentConfig, store: Any) -> Any:
    if store is not None:
        return store
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def _write_goals(store: Any, key: str, body: str) -> None:
    store.write(key, body, skip_guards=True)


def _add_thread(cfg: AgentConfig, store: Any, line: str, *, status: str) -> str:
    from pawn_agent.tools.goals_impl import read_note  # noqa: PLC0415

    key = cfg.coworker.goals_path
    current = read_note(store, key)
    if status == "active":
        updated = insert_goal_thread(
            current,
            name=line,
            status="active",
            why=line,
        )
        where = "Active"
    else:
        updated = insert_goal_thread(
            current,
            name=line,
            status="parked",
            do=_PARK_DO,
        )
        where = "Parked"
    _write_goals(store, key, updated)
    title = " ".join(line.split())
    if status == "active":
        return (
            f"Added '{title}' under {where} in {key}. "
            "Fill movement and interrupt when this thread should drive interrupts."
        )
    return f"Parked '{title}' in {key}."


def _apply_proposal(cfg: AgentConfig, store: Any) -> str:
    from pawn_agent.core.coworker.review import extract_goals_block  # noqa: PLC0415
    from pawn_agent.tools.goals_impl import proposal_key, read_note  # noqa: PLC0415
    from pawn_core.goals import parse_goals  # noqa: PLC0415

    key = proposal_key(cfg)
    note = read_note(store, key)
    if not note:
        return f"No goal proposal at {key}."
    proposed = extract_goals_block(note)
    if not proposed.strip():
        return f"{key} has no ```goals block."
    parsed = parse_goals(proposed)
    if not parsed.valid:
        return "The proposal is not a goals note, so Goals.md was left unchanged."
    dest = cfg.coworker.goals_path
    _write_goals(store, dest, proposed if proposed.endswith("\n") else proposed + "\n")
    return f"Wrote {dest} from {key}."


def _list_goals(cfg: AgentConfig, store: Any) -> str:
    from pawn_agent.tools.goals_impl import format_goals, read_note  # noqa: PLC0415

    return format_goals(read_note(store, cfg.coworker.goals_path))


def _list_inbox(cfg: AgentConfig) -> str:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    limit = 50
    try:
        from pawn_agent.core.coworker.admission import ACTION_LANES  # noqa: PLC0415

        lanes = list(ACTION_LANES)
        total = itemdb.count_items(cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), lanes=lanes)
        rows = itemdb.list_items(
            cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), lanes=lanes, limit=limit
        )
    except Exception as exc:
        logger.warning("inbox list failed: %s", exc)
        return f"Error: could not read the inbox ({exc})"
    if not rows:
        return "Nothing open."
    lines = ["Open items:"]
    for item in rows:
        short_id = item.get("short_id") or item.get("id") or ""
        kind = item.get("kind") or "item"
        text = " ".join(str(item.get("text") or "").split())
        thread = item.get("thread") or ""
        suffix = f" ({thread})" if thread else ""
        lines.append(f"- {short_id} {kind} — {text}{suffix}")
    if total > len(rows):
        lines.append(f"… and {total - len(rows)} more.")
    return "\n".join(lines)


def _capture_idea(cfg: AgentConfig, store: Any, line: str) -> str:
    from pawn_agent.tools.ideas_impl import capture_idea  # noqa: PLC0415

    return capture_idea(cfg, line=line, store=store)


def _capture_drop(cfg: AgentConfig, store: Any, text: str) -> str:
    from pawn_agent.tools.drops_impl import ingest_drop  # noqa: PLC0415

    try:
        receipt = ingest_drop(cfg, text, source="chat", store=store)
    except ValueError:
        return _DROP_USAGE
    if receipt["duplicate"]:
        return f"Already dropped at {receipt['note_key']}."
    return f"Dropped {receipt['note_key']}"


def _capture_event(cfg: AgentConfig, store: Any, line: str) -> str:
    from pawn_server.core.planner import (  # noqa: PLC0415
        parse_event_slash_arg,
        upsert_event,
    )

    title, start = parse_event_slash_arg(line)
    if not title:
        return _EVENT_USAGE
    ev = upsert_event(
        cfg,
        title=title,
        start=start,
        source="manual",
        store=store,
    )
    when = ev.get("start") or ""
    suffix = f" @ {when}" if when else ""
    return f"Event {ev.get('path')}{suffix}."


async def _start_research(cfg: AgentConfig, text: str, registry: Any) -> str:
    """Start a background research job; it writes its brief under Reads/."""
    if registry is None:
        return "Error: /research runs in pawn-server (portal, Matrix or the API), not here."
    from pawn_server.core.jobs import create_research_job  # noqa: PLC0415
    from pawn_server.core.research import split_request  # noqa: PLC0415

    question, url = split_request(text)
    try:
        row = await create_research_job(cfg, registry=registry, question=question, url=url)
    except Exception as exc:
        logger.exception("research job failed to start")
        return f"Error: {exc}"
    note = str((row.payload or {}).get("note_path") or "").removesuffix(".md")
    return (
        f"Research started (job {row.id}). Pawn will read the web and write the brief "
        f"to [[{note}]] when it is done."
    )


def _run_direct(cfg: AgentConfig, directive: _Directive, *, store: Any) -> str:
    if directive.command == "provocation":
        from pawn_agent.core.emergence.provocations import apply_verdict  # noqa: PLC0415

        return apply_verdict(cfg, directive.arg, directive.extra)
    if directive.command == "idea":
        return _capture_idea(cfg, store, directive.arg)
    if directive.command == "drop":
        return _capture_drop(cfg, store, directive.arg)
    if directive.command == "event":
        return _capture_event(cfg, store, directive.arg)
    if directive.command == "goal":
        return _add_thread(cfg, store, directive.arg, status="active")
    if directive.command == "park":
        return _add_thread(cfg, store, directive.arg, status="parked")
    if directive.command == "goal_apply":
        return _apply_proposal(cfg, store)
    if directive.command == "goals":
        return _list_goals(cfg, store)
    if directive.command == "inbox":
        return _list_inbox(cfg)
    if directive.command in {"me", "remember"}:
        from pawn_agent.core import about_me  # noqa: PLC0415

        if directive.command == "me":
            return about_me.show(cfg, store=store)
        return about_me.remember(cfg, directive.arg, source="slash", store=store)
    return "Error: unknown command."


def _skills_listing(ov: Any) -> str:
    active = ov.active()
    if not active:
        return (
            "No user skills yet. Add one in the portal (Settings → Skills) or write "
            "a note under Pawn/Skills/ and approve it there."
        )
    lines = ["Your skills:"]
    for entry in active:
        lines.append(f"- {' '.join(entry.defn.commands)}: {entry.defn.title}. {entry.defn.description}")
    waiting = [e for e in ov.entries if e.status in {"needs_approval", "changed"}]
    if waiting:
        lines.append(
            "Waiting for approval: " + ", ".join(e.defn.slug for e in waiting) + " (Settings → Skills)."
        )
    return "\n".join(lines)


_NOT_LIVE = {
    "needs_approval": "waits for your approval",
    "changed": "changed since you approved it and waits for your approval again",
    "disabled": "is turned off",
}


def _skill_not_live(entry: Any, word: str) -> str:
    """Why ``/word`` did not run: its skill exists but is not live."""
    title = entry.defn.title or entry.defn.slug
    if entry.status == "invalid":
        why = "has errors: " + "; ".join(entry.defn.errors)
    else:
        why = _NOT_LIVE.get(entry.status, f"is {entry.status}")
    return (
        f"{word} did not run: the skill {title} {why}. "
        "Open it in Settings → Skills (portal), then send your message again."
    )


async def resolve_skill_command(
    cfg: AgentConfig, text: str, *, store: Any = None
) -> Optional[ChatResolution]:
    """``/skills`` or ``/<user skill> [request]``; None when *text* names neither."""
    import asyncio  # noqa: PLC0415

    from pawn_agent.core import user_skills  # noqa: PLC0415

    head, _, rest = text.strip().partition(" ")
    word = head.lower()
    if word not in {"/skills"} and not word.startswith("/"):
        return None
    try:
        ov = await asyncio.to_thread(user_skills.overlay, cfg, store=store)
    except Exception:  # noqa: BLE001
        logger.exception("user skills lookup failed")
        return None
    if word == "/skills":
        return ChatResolution("reply", _skills_listing(ov))
    entry = ov.by_command(word)
    if entry is None:
        idle = ov.by_any_command(word)
        if idle is not None:
            return ChatResolution("reply", _skill_not_live(idle, word))
        return None
    request = rest.strip() or (
        f"Start the {entry.defn.title} skill. Ask me briefly for what you need."
    )
    return ChatResolution("prompt", request, rewritten=True, skill=entry.defn.slug)


def slash_help(cfg: Optional[AgentConfig] = None) -> str:
    """SLASH_HELP plus the user's skill commands (from the cached overlay)."""
    from pawn_agent.core import user_skills  # noqa: PLC0415

    words = [w for e in user_skills.current().active() for w in e.defn.commands[-1:]]
    if not words:
        return SLASH_HELP + " /skills lists your skills."
    return SLASH_HELP + " Your skills: " + ", ".join(words) + " (/skills for details)."


async def resolve_chat_message(
    cfg: AgentConfig,
    text: str,
    *,
    registry: Any = None,
    store: Any = None,
) -> ChatResolution:
    """Turn a user message into a reply or an agent prompt.

    Direct idea, goal, and inbox commands run here. None of them start a
    model turn.
    """
    from pawn_agent.core.vision import try_vision_command  # noqa: PLC0415
    from pawn_agent.utils.model_catalog import try_model_command  # noqa: PLC0415

    vision_reply = try_vision_command(cfg, text)
    if vision_reply is not None:
        return ChatResolution("reply", vision_reply)

    if (text or "").strip().lower().startswith("/model"):
        from pawn_agent.utils.model_discovery import refresh  # noqa: PLC0415

        await asyncio.to_thread(refresh, cfg)
    model_reply = try_model_command(cfg, text)
    if model_reply is not None:
        return ChatResolution("reply", model_reply)

    triage = bool(getattr(getattr(cfg, "coworker", None), "enabled", False))
    classified = classify_chat_text(text, triage=triage)
    if classified.kind == "prompt":
        if classified.text.startswith("/"):
            skill_resolution = await resolve_skill_command(cfg, classified.text, store=store)
            if skill_resolution is not None:
                return skill_resolution
        return ChatResolution("prompt", classified.text)
    if classified.kind == "usage":
        return ChatResolution("reply", classified.text)
    if classified.kind == "triage":
        from pawn_agent.core.coworker.actions import apply_action  # noqa: PLC0415

        try:
            receipt = await apply_action(
                cfg,
                classified.arg,
                classified.command,
                classified.extra or None,
                registry=registry,
                store=store,
                surface="chat",
            )
        except Exception as exc:
            logger.exception("triage command failed")
            return ChatResolution("reply", f"Error: {exc}")
        return ChatResolution("reply", receipt)

    if classified.command == "research":
        return ChatResolution("reply", await _start_research(cfg, classified.arg, registry))

    try:
        vault = _store(cfg, store)
        reply = _run_direct(cfg, classified, store=vault)
    except GoalInsertError as exc:
        return ChatResolution("reply", str(exc))
    except VaultError as exc:
        return ChatResolution("reply", f"Error: {exc}")
    except Exception as exc:
        logger.exception("slash command failed")
        return ChatResolution("reply", f"Error: {exc}")
    return ChatResolution("reply", reply)
