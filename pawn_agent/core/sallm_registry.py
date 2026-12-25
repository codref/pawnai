"""In-process pool of sallm chat sessions for API / queue / scheduler.

Owns: conversation_id → SallmChatSession mapping, per-session locks, reset,
and idle eviction. Same façade shape as the old LangGraph registry so
``run_agent_turn`` and callers stay small.

Does not own: PostgreSQL langgraph_session_state (unused; sallm SQLite is
the source of truth for chat memory).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from pawn_agent.core.sallm_factory import build_optional_tracer, resolve_state_dir
from pawn_agent.core.sallm_session import SallmChatSession, append_exchange, trim_reply

logger = logging.getLogger(__name__)


def _store_exchange(cfg: Any, session_id: str, user_text: str, reply: str) -> None:
    from sallm.state.repository import SessionRepository  # noqa: PLC0415

    repo = SessionRepository(resolve_state_dir(cfg) / "state.db")
    try:
        append_exchange(repo, session_id, user_text, trim_reply(reply))
    finally:
        repo.close()


class SallmSessionRegistry:
    """Map ``session_id`` (conversation key) → :class:`SallmChatSession`.

    Concurrency:
    - ``_registry_lock`` serialises creation.
    - Per-session ``asyncio.Lock`` prevents overlapping turns that would
      interleave durable SQLite writes for the same conversation.
    - Different sessions run concurrently.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SallmChatSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._registry_lock = asyncio.Lock()
        # Work that follows an answer: noted exchanges, fact extraction.
        self._notes: set[asyncio.Task[None]] = set()

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._locks:
            self._locks[session_id] = asyncio.Lock()
        return self._locks[session_id]

    async def _build_session(
        self, session_id: str, cfg: Any, voice: Any = None
    ) -> SallmChatSession:
        trace = build_optional_tracer(session_id=session_id, cfg=cfg)
        # create() is sync (opens SQLite/Lance); keep the event loop free.
        return await asyncio.to_thread(
            SallmChatSession.create,
            cfg,
            conversation_id=session_id,
            trace=trace,
            voice=voice,
        )

    async def get_or_create(
        self, session_id: str, cfg: Any, db_dsn: str = "", *, voice: Any = None
    ) -> SallmChatSession:
        """Return a cached session, creating it if needed.

        ``db_dsn`` is accepted for call-site compatibility with the old
        registry signature; durable chat state lives in sallm files, not PG.
        """
        del db_dsn  # unused — kept for API compatibility
        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.apply_config(cfg, voice)
            return session
        async with self._registry_lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = await self._build_session(session_id, cfg, voice)
            else:
                self._sessions[session_id].apply_config(cfg, voice)
        return self._sessions[session_id]

    async def handle_turn(
        self,
        session_id: str,
        text: str,
        cfg: Any,
        db_dsn: str = "",
        *,
        on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
        vault_paths_out: Optional[list[str]] = None,
        images: Optional[list[Any]] = None,
        force_caption: bool = False,
        voice: Any = None,
        pin_skill: Optional[str] = None,
        audience: Optional[str] = None,
        turn_notes: Optional[str] = None,
        **_kwargs: Any,
    ) -> str:
        """Process one user turn under the per-session lock.

        Extra kwargs (e.g. legacy ``graph_recorder``) are ignored so callers
        can be updated gradually. ``on_progress`` is forwarded to the session
        for mid-turn Tracer bridging (Matrix status edits).

        ``vault_paths_out``, when given, is filled inside the session lock with
        vault keys this turn wrote (see ``SallmChatSession.last_vault_paths``).
        """
        async with self._session_lock(session_id):
            # Inside the lock: a voice access change rebuilds the Agent and
            # must not swap it out under a turn that is still running.
            session = await self.get_or_create(session_id, cfg, db_dsn, voice=voice)
            extra: dict[str, Any] = {}
            if audience:
                extra["audience"] = audience
            if turn_notes:
                extra["turn_notes"] = turn_notes
            reply = await session.handle_user_input(
                text,
                on_progress=on_progress,
                images=images,
                force_caption=force_caption,
                pin_skill=pin_skill,
                **extra,
            )
            if vault_paths_out is not None:
                vault_paths_out.extend(getattr(session, "last_vault_paths", None) or [])
            self._extract_later(session_id, session)
            return reply

    def _extract_later(self, session_id: str, session: Any) -> None:
        """Pull facts out of the turn once the answer is on its way.

        Under the session lock, so it never interleaves with the next turn. When
        the process stops first, the job stays queued in SQLite for that turn.
        """
        if not callable(getattr(session, "drain_extracts", None)):
            return

        async def _run() -> None:
            try:
                async with self._session_lock(session_id):
                    if self._sessions.get(session_id) is session:
                        await asyncio.to_thread(session.drain_extracts)
            except Exception:
                logger.exception("fact extraction failed for %s", session_id)

        task = asyncio.create_task(_run())
        self._notes.add(task)
        task.add_done_callback(self._notes.discard)

    def note_exchange(self, session_id: str, user_text: str, reply: str, cfg: Any) -> None:
        """Remember an exchange answered without the model (triage, slash commands).

        Without this the agent has never seen it, so a follow-up such as
        "retry" makes no sense to it. Runs in the background: the write waits
        for a turn in progress, the user's receipt does not. Never raises.
        """
        task = asyncio.create_task(self._note_exchange(session_id, user_text, reply, cfg))
        self._notes.add(task)
        task.add_done_callback(self._notes.discard)

    async def _note_exchange(self, session_id: str, user_text: str, reply: str, cfg: Any) -> None:
        try:
            async with self._session_lock(session_id):
                session = self._sessions.get(session_id)
                if session is not None:
                    await asyncio.to_thread(session.record_exchange, user_text, reply)
                else:
                    # No need to build an Agent; it loads the transcript later.
                    await asyncio.to_thread(_store_exchange, cfg, session_id, user_text, reply)
        except Exception:
            logger.exception("could not record exchange for %s", session_id)

    async def reset(self, session_id: str, db_dsn: str = "") -> None:
        """Clear durable memory and drop the in-memory session."""
        del db_dsn
        async with self._registry_lock:
            existing = self._sessions.pop(session_id, None)
            self._locks.pop(session_id, None)
        if existing is not None:
            await existing.reset()

    async def stats(self, session_id: str, cfg: Any, db_dsn: str = "") -> str:
        """Format context-aware stats for *session_id* (creates session if needed)."""
        session = await self.get_or_create(session_id, cfg, db_dsn)
        async with self._session_lock(session_id):
            return await asyncio.to_thread(session.format_stats)

    def evict_all(self) -> int:
        """Drop in-memory sessions (idle timeout). Durable files remain.

        Next access rebuilds an Agent pointed at the same state_path/session_id.
        """
        count = len(self._sessions)
        self._sessions.clear()
        self._locks.clear()
        if count:
            logger.info("Sallm registry: evicted %d session(s)", count)
        return count
