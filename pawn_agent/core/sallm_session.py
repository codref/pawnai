"""One durable sallm conversation bound to a conversation key.

Owns: wrapping sync ``Agent.ask`` / ``Agent.clear`` for async callers.
Does not own: pooling multiple conversations (see sallm_registry.py).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from sallm import Agent

from pawn_agent.core.sallm_factory import build_sallm_agent, rebuild_agent_for_config
from pawn_agent.core.sallm_tools import start_note
from pawn_agent.core.vault_paths import vault_paths_from_steps
from pawn_agent.utils.config import AgentConfig

if TYPE_CHECKING:
    from pawn_agent.core.voice_profile import VoiceProfile

logger = logging.getLogger(__name__)

# Command replies kept in chat memory are cut here (``/inbox`` can be long).
_EXCHANGE_REPLY_MAX = 4000


def _agent_fingerprint(cfg: AgentConfig, voice: "Optional[VoiceProfile]" = None) -> tuple:
    """Fields that require a new sallm Agent when they change."""
    selection = cfg.model_selection
    return (
        selection.litellm_model,
        selection.api_base,
        selection.api_key,
        selection.user_agent,
        selection.reasoning,
        selection.route,
        selection.profile,
        cfg.sallm.model_dump(),
        voice.fingerprint() if voice is not None else None,
    )


def _apply_background_to_session(cfg: AgentConfig, session: "SallmChatSession") -> None:
    """Rebuild the REPL agent after ``/model`` changes the background default."""
    import copy  # noqa: PLC0415

    from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
        apply_model_selection,
        get_background_model,
    )

    chosen = get_background_model(cfg)
    if not chosen:
        return
    effective = copy.copy(cfg)
    apply_model_selection(effective, chosen)
    session.apply_config(effective)


def format_session_stats(snap: dict[str, Any]) -> str:
    """Render a stats snapshot as short Markdown for chat / Matrix."""
    lines = [
        "### Session stats",
        f"- **conversation**: `{snap.get('conversation_id', '?')}`",
        f"- **model**: `{snap.get('model', '?')}`",
        f"- **skill**: `{snap.get('active_skill', '?')}`",
    ]
    goal = (snap.get("goal") or "").strip()
    if goal:
        lines.append(f"- **goal**: {goal}")
    stack = snap.get("stack") or []
    if len(stack) > 1:
        stack_s = " → ".join(f.get("skill", "?") if isinstance(f, dict) else str(f) for f in stack)
        lines.append(f"- **skill stack**: {stack_s}")
    lines.append(f"- **messages**: {snap.get('message_count', 0)}")
    lines.append(f"- **memory chunks**: {snap.get('chunk_count', 0)}")
    pending = snap.get("pending_extracts", 0)
    if pending:
        lines.append(f"- **pending extracts**: {pending}")
    soft = snap.get("soft_max_steps")
    steps_s = f"{snap.get('max_steps', '?')}" + (f" (wrap-up nudge at {soft})" if soft else "")
    lines.append(f"- **max_steps**: {steps_s}")

    last = snap.get("last_metrics") or {}
    if last:
        lines.extend(
            [
                "",
                "### Last turn",
                f"- **tokens**: in {last.get('prompt_tokens', 0)} / "
                f"out {last.get('completion_tokens', 0)} / "
                f"total {last.get('total_tokens', 0)}",
                f"- **context msgs**: {last.get('context_messages', 0)} "
                f"(prompt view {last.get('prompt_messages', 0)})",
                f"- **elapsed**: {last.get('elapsed_ms', 0)} ms",
            ]
        )
        if last.get("reasoning_tokens"):
            lines.append(f"- **reasoning tokens**: {last.get('reasoning_tokens')}")
    else:
        lines.extend(["", "_No turn metrics yet — send a message first._"])
    return "\n".join(lines)


class SallmChatSession:
    """Async façade around one sallm.Agent instance.

    ``Agent.ask`` is synchronous (LiteLLM + subprocess tools). We offload it
    with ``asyncio.to_thread`` so FastAPI / queue handlers stay responsive.
    """

    def __init__(
        self,
        agent: Agent,
        cfg: AgentConfig,
        voice: "Optional[VoiceProfile]" = None,
    ) -> None:
        self._agent = agent
        self._cfg = cfg
        self._voice = voice
        self.conversation_id = agent.session_id
        self.last_metrics: dict[str, Any] = {}
        self.last_vault_paths: list[str] = []

    @classmethod
    def create(
        cls,
        cfg: AgentConfig,
        *,
        conversation_id: str,
        trace: Any = None,
        voice: "Optional[VoiceProfile]" = None,
    ) -> "SallmChatSession":
        """Build a session (sync). Safe to call from a worker thread."""
        agent = build_sallm_agent(
            cfg,
            conversation_id=conversation_id,
            trace=trace,
            voice=voice,
        )
        return cls(agent, cfg, voice)

    def apply_config(self, cfg: AgentConfig, voice: "Optional[VoiceProfile]" = None) -> None:
        """Replace the underlying Agent when model/settings/voice access change.

        Rebuilding keeps the same session id + state paths, so durable chat
        history survives (e.g. a voice conversation going chat → full).
        """
        if _agent_fingerprint(cfg, voice) == _agent_fingerprint(self._cfg, self._voice):
            self._cfg = cfg
            return
        self._agent = rebuild_agent_for_config(self._agent, cfg, voice)
        self._cfg = cfg
        self._voice = voice

    def collect_stats(self) -> dict[str, Any]:
        """Snapshot sallm session state + last-turn metrics (sync, cheap)."""
        agent = self._agent
        repo = getattr(agent, "repo", None)
        sid = self.conversation_id
        message_count = 0
        chunk_count = 0
        pending = 0
        active_skill = "converse"
        if repo is not None:
            message_count = len(repo.list_messages(sid))
            chunk_count = len(repo.list_chunks(sid))
            pending = repo.count_pending_extracts(sid)
            active_skill = repo.active_skill(sid)
        stack = [
            {"skill": f.skill, "depth": f.depth, "note": f.note}
            for f in (getattr(agent, "stack", None) or [])
        ]
        return {
            "conversation_id": sid,
            "model": getattr(self._cfg, "chat_model_id", None)
            or getattr(self._cfg, "litellm_model", "?"),
            "active_skill": active_skill,
            "goal": getattr(agent, "goal", "") or "",
            "stack": stack,
            "message_count": message_count,
            "chunk_count": chunk_count,
            "pending_extracts": pending,
            "max_steps": getattr(agent, "max_steps", None)
            or getattr(self._cfg.sallm, "max_steps", "?"),
            "soft_max_steps": getattr(agent, "soft_max_steps", None)
            or getattr(self._cfg.sallm, "soft_max_steps", None),
            "last_metrics": dict(self.last_metrics) if self.last_metrics else {},
        }

    def refresh_skills(self) -> bool:
        """Swap in a new skill registry when user skills changed (sync, cheap).

        Returns True when the registry was rebuilt. A skill that left the
        registry is popped off this conversation's stack so sallm never looks
        up a missing skill.
        """
        from pawn_agent.core import user_skills  # noqa: PLC0415
        from pawn_agent.core.sallm_skills import build_pawn_skills  # noqa: PLC0415

        try:
            ov = user_skills.overlay(self._cfg)
        except Exception:  # noqa: BLE001
            logger.exception("user skills overlay failed")
            return False
        agent = self._agent
        if not hasattr(agent, "skills"):  # test doubles and custom agents
            return False
        if getattr(agent.skills, "overlay_version", None) == ov.version:
            return False
        agent.skills = self._voice.skills() if self._voice is not None else build_pawn_skills()
        repo = getattr(agent, "repo", None)
        if repo is not None:
            names = set(agent.skills.names())
            for _ in range(32):
                active = repo.active_skill(self.conversation_id)
                if active in names or active == "converse":
                    break
                if repo.pop_skill(self.conversation_id) is None:
                    repo.replace_skill(self.conversation_id, "converse")
                    break
        return True

    def refresh_identity(self, audience: Optional[str] = None) -> None:
        """Set who the agent is and what it knows about the user for this turn (sync).

        Without an *audience* the voice profile decides: a locked voice turn gets
        the core only, anything else counts as a background run. Never raises.
        """
        from pawn_agent.core import persona  # noqa: PLC0415

        agent = self._agent
        if not hasattr(agent, "identity"):  # test doubles and custom agents
            return
        who = audience or persona.audience_for(None, self._voice)
        try:
            if who != persona.LOCKED:
                persona.refresh(self._cfg)
            agent.identity = persona.block(self._cfg, who)
        except Exception:  # noqa: BLE001
            logger.exception("identity refresh failed")
            # Never leave another audience's text in place.
            agent.identity = None

    def drain_extracts(self) -> int:
        """Extract facts from the last turn (sync, one LLM call); 0 when none wait."""
        drain = getattr(self._agent, "drain_extracts", None)
        return int(drain() or 0) if callable(drain) else 0

    def format_stats(self) -> str:
        return format_session_stats(self.collect_stats())

    def _ask_sync(
        self,
        text: str,
        on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
        images: Optional[list[Any]] = None,
        force_caption: bool = False,
        pin_skill: Optional[str] = None,
        turn_notes: Optional[str] = None,
    ) -> Any:
        """Run ``Agent.ask`` on the calling thread; optionally bridge Tracer events."""

        def _ask() -> Any:
            kwargs: dict[str, Any] = {"images": images or None, "force_caption": force_caption}
            if pin_skill:
                kwargs["pin_skill"] = pin_skill
            if turn_notes:
                kwargs["turn_notes"] = turn_notes
            return self._agent.ask(text, **kwargs)

        if on_progress is None:
            return _ask()

        def progress_emit(event: dict[str, Any]) -> None:
            kind = str(event.get("kind") or "")
            attrs = event.get("attrs") if isinstance(event.get("attrs"), dict) else {}
            try:
                on_progress(kind, attrs)
            except Exception:
                logger.exception("on_progress callback failed kind=%s", kind)

        def announce(call: Any) -> bool:
            # Only tells the user; anything but True would refuse the call.
            try:
                note = start_note(call.name, call.args)
                if note:
                    on_progress("tool_start", {"text": note})
            except Exception:
                logger.exception("on_progress callback failed kind=tool_start")
            return True

        if getattr(self._agent, "before_tool", None) is None:
            self._agent.before_tool = announce
            try:
                return self._ask_traced(_ask, progress_emit)
            finally:
                self._agent.before_tool = None
        return self._ask_traced(_ask, progress_emit)

    def _ask_traced(
        self, ask: Callable[[], Any], progress_emit: Callable[[dict[str, Any]], None]
    ) -> Any:
        """Run *ask* with Tracer events also going to *progress_emit*."""
        from sallm.trace import Tracer, multi_sink  # noqa: PLC0415

        old_trace = self._agent.trace
        if old_trace is not None and callable(getattr(old_trace, "emit", None)):
            previous_emit = old_trace.emit
            old_trace.emit = multi_sink(progress_emit, previous_emit)
            try:
                return ask()
            finally:
                old_trace.emit = previous_emit
        else:
            self._agent.trace = Tracer(
                progress_emit,
                session_id=self.conversation_id,
            )
            try:
                return ask()
            finally:
                self._agent.trace = old_trace

    async def handle_user_input(
        self,
        text: str,
        *,
        on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
        images: Optional[Sequence[Any]] = None,
        force_caption: bool = False,
        pin_skill: Optional[str] = None,
        audience: Optional[str] = None,
        turn_notes: Optional[str] = None,
    ) -> str:
        """Run one user turn; return the assistant answer string.

        ``audience`` decides what the prompt says about the user
        (:mod:`pawn_agent.core.persona`). ``turn_notes`` is text for this turn
        only: the model sees it, the history and memory do not.

        ``pin_skill`` forces this turn onto one skill (a user skill's slash
        command); the controller's own choice is overridden.

        When tools ran, prefix a short dim trail so the CLI shows whether a
        `` ```run `` block actually executed (vs the model printing argv as prose).

        ``on_progress(kind, attrs)`` is invoked synchronously from the ask()
        worker thread when a temporary Tracer sink is installed — keep it fast
        and thread-safe (schedule Matrix I/O onto the event loop).

        ``images`` are :class:`TurnImage` values. Context images this session
        has already captioned are omitted unless ``force_caption`` is set.
        """
        from pawn_agent.core.vision import (  # noqa: PLC0415
            cleanup_staged,
            select_turn_images,
            stage_images,
        )

        known: set[str] = set()
        if images and not force_caption:
            known = await asyncio.to_thread(self._agent.captioned_digests)
        selected = select_turn_images(list(images or []), known=known, force=force_caption)
        mentions, staged = stage_images(selected)
        await asyncio.to_thread(self.refresh_skills)
        await asyncio.to_thread(self.refresh_identity, audience)
        try:
            # Offload: ask() blocks on LLM + CliTool subprocesses.
            result = await asyncio.to_thread(
                self._ask_sync, text, on_progress, mentions, force_caption, pin_skill, turn_notes
            )
        finally:
            cleanup_staged(staged)
        if not isinstance(result, dict):
            self.last_vault_paths = []
            return str(result or "")

        self.last_vault_paths = vault_paths_from_steps(result.get("steps"))
        from pawn_agent.core.usage import record_tool_calls  # noqa: PLC0415

        record_tool_calls(result, skill=pin_skill)
        from pawn_agent.core.quality.record import record_turn  # noqa: PLC0415

        await asyncio.to_thread(
            record_turn,
            self._cfg,
            result,
            prompt=text,
            tools=list(getattr(self._agent, "tools", None) or ()),
            skill=pin_skill,
            info={"max_steps": getattr(self._agent, "max_steps", None)},
        )
        metrics = result.get("metrics")
        if isinstance(metrics, dict):
            self.last_metrics = dict(metrics)

        answer = str(result.get("answer") or "")
        if result.get("stopped") == "max_steps" and self._voice is None:
            answer = (answer.rstrip() + "\n\n" + step_limit_notice(self._agent)).strip()
        tool_lines: list[str] = []
        for step in result.get("steps") or []:
            if not isinstance(step, dict) or step.get("kind") != "action":
                continue
            for tc in step.get("tool_calls") or []:
                name = tc.get("action") or "?"
                obs = str(tc.get("observation") or "").replace("\n", " ")
                if len(obs) > 120:
                    obs = obs[:117] + "..."
                tool_lines.append(f"[tool] {name} → {obs}")
        if tool_lines:
            return "\n".join(tool_lines) + "\n\n" + answer
        return answer

    def record_exchange(self, user_text: str, reply: str) -> None:
        """Add an exchange answered without the model to this chat's memory (sync)."""
        from sallm.messages import assistant, user  # noqa: PLC0415

        reply = trim_reply(reply)
        agent = self._agent
        if agent.repo is not None:
            append_exchange(agent.repo, self.conversation_id, user_text, reply)
        agent.messages.extend([user(user_text), assistant(reply)])

    async def reset(self) -> None:
        """Wipe durable memory for this conversation id (SQLite + vectors)."""
        self.last_metrics = {}
        self.last_vault_paths = []
        await asyncio.to_thread(self._agent.clear)


def trim_reply(reply: str) -> str:
    """Trim a long command reply so it does not crowd the context."""
    if len(reply) <= _EXCHANGE_REPLY_MAX:
        return reply
    return reply[:_EXCHANGE_REPLY_MAX].rstrip() + "\n… (shortened)"


def append_exchange(repo: Any, conversation_id: str, user_text: str, reply: str) -> None:
    """Store one user/assistant pair in sallm's SQLite transcript (sync)."""
    repo.ensure_session(conversation_id)
    repo.append_message(conversation_id, role="user", content=user_text)
    repo.append_message(conversation_id, role="assistant", content=reply)


def step_limit_notice(agent: Any) -> str:
    """Line appended to an answer cut off by the hard step limit."""
    limit = getattr(agent, "max_steps", "?")
    return (
        f"_Stopped at the step limit ({limit} tool steps). Say “continue” to "
        "pick up from here, or raise `agent.sallm.max_steps` in Settings._"
    )


def strip_tool_trail(raw: str) -> str:
    """Drop the ``[tool] …`` trail that :meth:`SallmChatSession.ask` prefixes.

    UIs that show tool progress separately (Matrix, the Obsidian plugin, job
    results) only want the answer body.
    """
    text = (raw or "").strip()
    if not text.startswith("[tool]"):
        return text
    parts = text.split("\n\n", 1)
    if len(parts) == 2 and parts[1].strip():
        return parts[1].strip()
    kept = [ln for ln in text.splitlines() if not ln.startswith("[tool]")]
    return "\n".join(kept).strip() or text


async def run_sallm_chat(
    cfg: AgentConfig,
    emit: Callable[[str], None] = print,
    on_thinking: Optional[Callable[[], None]] = None,
    *,
    conversation_id: str = "cli",
) -> None:
    """Interactive REPL for ``pawn-agent chat`` (sallm-backed)."""
    from prompt_toolkit import PromptSession  # noqa: PLC0415

    from pawn_agent.core.persona import INTERACTIVE, now_note  # noqa: PLC0415

    session = SallmChatSession.create(cfg, conversation_id=conversation_id)
    prompt_session: Any = PromptSession()
    while True:
        try:
            raw = await prompt_session.prompt_async("You: ")
        except (EOFError, KeyboardInterrupt):
            return
        text = raw.strip()
        if not text:
            continue
        if text.lower() in {"/exit", "/quit"}:
            return
        if text.lower() == "/reset":
            await session.reset()
            emit("Session cleared.")
            continue
        if text.lower() == "/stats":
            emit(await asyncio.to_thread(session.format_stats))
            continue
        from pawn_agent.core.coworker.slash import (  # noqa: PLC0415
            resolve_chat_message,
            slash_help,
        )

        try:
            resolved = await resolve_chat_message(cfg, text)
        except Exception as exc:
            logger.exception("slash command failed")
            emit(f"Error: {exc}")
            continue
        if resolved.mode == "reply":
            if text.split()[0].lower() == "/model":
                _apply_background_to_session(cfg, session)
            await asyncio.to_thread(session.record_exchange, text, resolved.text)
            emit(resolved.text)
            continue
        if text.startswith("/") and not resolved.rewritten:
            emit(slash_help(cfg))
            continue
        if on_thinking is not None:
            on_thinking()
        try:
            reply = await session.handle_user_input(
                resolved.text,
                pin_skill=resolved.skill or None,
                audience=INTERACTIVE,
                turn_notes=now_note(cfg),
            )
        except Exception as exc:
            logger.exception("sallm chat turn failed")
            emit(f"Error: {exc}")
            continue
        emit(reply)
        await _after_cli_turn(cfg, session, text, emit)


async def _after_cli_turn(
    cfg: AgentConfig, session: SallmChatSession, text: str, emit: Callable[[str], None]
) -> None:
    """Learn and extract facts once the answer is printed."""
    from pawn_agent.core import about_me  # noqa: PLC0415

    learned = await about_me.learn(cfg, text, source="cli", conversation=session.conversation_id)
    if learned:
        emit("Learned: " + "; ".join(x["text"] for x in learned) + " (/me shows the note)")
    try:
        await asyncio.to_thread(session.drain_extracts)
    except Exception:
        logger.exception("fact extraction failed")
