"""Shared turn runner for API, queue, and scheduled agent runs.

Owns: ``agent_runs`` row lifecycle around one registry turn.
Does not own: queue ack/nack or schedule-fire status (callers handle that).
"""

from __future__ import annotations

import asyncio
import copy
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pawn_agent.utils.db import create_agent_run, update_agent_run
from pawn_agent.utils.model_utils import _apply_model_override

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentRunResult:
    """Result metadata for one persisted agent execution."""

    run_id: str
    response: str
    # Catalog id the turn ran on (what ``agent_runs.model`` records).
    model: Optional[str] = None


async def run_agent_turn(
    *,
    cfg: Any,
    registry: Any,
    prompt: Optional[str],
    session_id: Optional[str],
    model: Optional[str] = None,
    reasoning: Optional[str] = None,
    route: Optional[str] = None,
    message_id: Optional[str] = None,
    source: str,
    command: str = "run",
    schedule_id: Optional[str] = None,
    scheduled_fire_id: Optional[str] = None,
    on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
    images: Optional[list[Any]] = None,
    force_caption: bool = False,
    parent_run_id: Optional[str] = None,
    depth: int = 0,
    event_id: Optional[str] = None,
    voice: Any = None,
    pin_skill: Optional[str] = None,
    audience: Optional[str] = None,
) -> AgentRunResult:
    """Persist and execute one sallm agent turn.

    ``session_id`` is the conversation key. For queue/scheduler sources it is
    typically also the diarization session name tools should prefer. For
    ``source=vault`` / ``command=vault_run`` it is ``note:<vault-path>``.

    ``on_progress`` is an optional sync callback ``(kind, attrs)`` invoked from
    the ask() worker thread (e.g. Matrix status edits).

    ``pin_skill`` forces the turn onto one skill (a user skill's slash command).

    ``audience`` overrides who the turn is for (:mod:`pawn_agent.core.persona`);
    by default *source* and *voice* decide.
    """
    effective_cfg = cfg
    chosen = (model or "").strip()
    if not chosen:
        from pawn_agent.utils.model_catalog import get_background_model  # noqa: PLC0415

        chosen = get_background_model(cfg) or ""
    if chosen:
        effective_cfg = copy.copy(cfg)
        _apply_model_override(effective_cfg, chosen)
    if (reasoning or "").strip() or (route or "").strip():
        from pawn_agent.utils.model_catalog import apply_turn_options  # noqa: PLC0415

        if effective_cfg is cfg:
            effective_cfg = copy.copy(cfg)
        apply_turn_options(effective_cfg, reasoning=reasoning, route=route)

    raw_recorded = getattr(effective_cfg, "chat_model_id", None) or chosen or ""
    recorded = raw_recorded if isinstance(raw_recorded, str) else ""
    run_id = create_agent_run(
        cfg.db_dsn,
        message_id=message_id,
        source=source,
        schedule_id=schedule_id,
        scheduled_fire_id=scheduled_fire_id,
        command=command,
        prompt=prompt,
        session_id=session_id,
        model=recorded,
        parent_run_id=parent_run_id,
        depth=depth,
        event_id=event_id,
    )
    update_agent_run(cfg.db_dsn, run_id, "running")

    from pawn_agent.core.coworker.lineage import lineage_env  # noqa: PLC0415

    try:
        if not prompt:
            raise ValueError(f"'prompt' is required for the '{command}' command")
        if not session_id:
            if source == "vault" or command == "vault_run":
                raise ValueError(
                    "'session_id' is required for vault_run — "
                    "use conversation key note:<vault-path>"
                )
            raise ValueError(
                "'session_id' is required for the 'run' command - "
                "it must be the diarization session name used by agent tools"
            )

        from pawn_agent.core.vision import ImageRejected, vision_refusal  # noqa: PLC0415
        from pawn_agent.utils.model_catalog import model_is_vision  # noqa: PLC0415

        if images and not model_is_vision(effective_cfg, recorded or chosen):
            reply = vision_refusal(source)
            update_agent_run(cfg.db_dsn, run_id, "completed", response=reply)
            return AgentRunResult(run_id=run_id, response=reply, model=recorded or chosen or None)

        vault_paths: list[str] = []
        from pawn_agent.core import persona  # noqa: PLC0415

        audience = audience or persona.audience_for(source, voice)
        turn_notes = await _turn_notes(cfg, session_id)
        from pawn_agent.core import run_writes  # noqa: PLC0415
        from pawn_agent.core.usage import ensure_installed, usage_scope  # noqa: PLC0415

        ensure_installed(cfg)
        run_writes.install(cfg)

        with (
            lineage_env(
                run_id, depth=depth, event_id=event_id or run_id, model=recorded or chosen
            ),
            usage_scope(
                source=source,
                purpose="agent_turn",
                run_id=run_id,
                conversation=session_id,
                model=recorded or chosen or None,
            ),
            run_writes.run_writes_scope(run_id, session_id),
        ):
            try:
                reply = await registry.handle_turn(
                    session_id,
                    prompt,
                    effective_cfg,
                    cfg.db_dsn,
                    on_progress=on_progress,
                    vault_paths_out=vault_paths,
                    images=images,
                    force_caption=force_caption,
                    voice=voice,
                    pin_skill=pin_skill,
                    audience=audience,
                    turn_notes=turn_notes,
                )
            except ImageRejected as exc:
                reply = str(exc)
                update_agent_run(cfg.db_dsn, run_id, "completed", response=reply)
                return AgentRunResult(run_id=run_id, response=reply, model=recorded or chosen or None)
        update_agent_run(cfg.db_dsn, run_id, "completed", response=reply)
        # The journal sees every tool's writes; the stdout parse is the fallback.
        journaled = await asyncio.to_thread(run_writes.keys_for_run, cfg.db_dsn, run_id)
        vault_paths.extend(k for k in journaled if k not in vault_paths)
        if vault_paths:
            _publish_vault_writes(vault_paths, source=source, run_id=run_id)
        # Optional Phase-4 hook: propose People/ facts from interactive chat.
        if prompt and audience == persona.INTERACTIVE:
            await _maybe_propose_people_from_chat(cfg, prompt, session_id or run_id)
        return AgentRunResult(run_id=run_id, response=reply, model=recorded or chosen or None)
    except Exception as exc:
        update_agent_run(cfg.db_dsn, run_id, "failed", error=str(exc))
        from pawn_agent.core.quality.record import record_failure  # noqa: PLC0415

        await asyncio.to_thread(
            record_failure,
            cfg,
            exc,
            run_id=run_id,
            conversation=session_id,
            source=source,
            model=recorded or chosen,
            prompt=prompt,
        )
        raise


async def _turn_notes(cfg: Any, session_id: str) -> str:
    """Host text for this turn only: the time, and this conversation's pulses and their news.

    It is not part of the user's message, so it stays out of chat memory.

    Pulses belong to the chat that proposed them (docs/BROWSE.md); this is how
    the agent there learns about alerts, repairs and the user's approvals
    between turns. Never fails the turn.
    """
    from pawn_agent.core.persona import now_note  # noqa: PLC0415

    now = now_note(cfg)
    try:
        from pawn_server.core.pulses import conversation_brief  # noqa: PLC0415

        brief = await asyncio.to_thread(conversation_brief, cfg.db_dsn, session_id)
    except Exception as exc:  # noqa: BLE001 — no pulse tables yet, or a DB hiccup
        logger.debug("pulse brief skipped for %s: %s", session_id, exc)
        return now
    return f"{now}\n\n## Pulses from this chat\n{brief}" if brief else now


def _publish_vault_writes(paths: list[str], *, source: str, run_id: str) -> None:
    """Tell connected Obsidian clients to resync. Never fails the turn."""
    try:
        from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

        publish_vault_event(paths, source=source, run_id=run_id)
    except Exception:
        logger.exception("vault resync publish failed run_id=%s", run_id)


async def _maybe_propose_people_from_chat(cfg: Any, prompt: str, source_ref: str) -> None:
    """Propose People/ facts when ``refresh_after_chat`` is on.

    Failures are logged only — never fails the user-facing turn. Always
    proposes (never auto-writes) so chat remains a low-risk signal.
    """
    people = getattr(getattr(cfg, "coworker", None), "people", None)
    if people is None or not getattr(people, "refresh_after_chat", False):
        return
    try:
        from pawn_agent.core.people.refresh import (  # noqa: PLC0415
            propose_people_from_chat,
        )

        await propose_people_from_chat(cfg, prompt, source_ref=source_ref)
    except Exception:
        logger.exception("people chat propose failed source_ref=%s", source_ref)
