"""Build a durable sallm.Agent from AgentConfig.

Owns: model-id mapping, state_dir layout, optional Tempo/Prometheus tracer,
and wiring of pawn CliTools + skills.

Does not own: per-conversation pooling (see sallm_registry.py) or the
async turn façade (see sallm_session.py).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from sallm import Agent, EmbeddingProfile, RetrievalConfig
from sallm.prom import SessionMetrics
from sallm.trace import Tracer, jsonl_sink, multi_sink, otlp_http_sink

from pawn_agent.core.sallm_skills import build_pawn_skills
from pawn_agent.core.sallm_tools import bind_conversation, build_pawn_clitools
from pawn_agent.profiles import load_profile_from_config
from pawn_agent.utils.config import AgentConfig
from pawn_agent.utils.model_catalog import (
    completion_headers,
    routed_litellm_model,
    think_override,
)

if TYPE_CHECKING:
    from pawn_agent.core.voice_profile import VoiceProfile

logger = logging.getLogger(__name__)


def resolve_state_dir(cfg: AgentConfig) -> Path:
    """Return the absolute directory that holds ``state.db`` and ``vectors/``."""
    raw = Path(cfg.sallm.state_dir).expanduser()
    if not raw.is_absolute():
        raw = (Path.cwd() / raw).resolve()
    return raw


def build_optional_tracer(
    *,
    session_id: str,
    cfg: AgentConfig,
    jsonl_path: Optional[Path] = None,
) -> Optional[Tracer]:
    """Build a sallm Tracer when OTLP, metrics, or JSONL tracing is enabled."""
    otlp = (cfg.sallm.otlp_endpoint or "").strip() or None
    metrics_port = int(cfg.sallm.metrics_port or 0)
    sinks = []
    if jsonl_path is not None:
        sinks.append(jsonl_sink(str(jsonl_path)))
    if otlp:
        sinks.append(otlp_http_sink(otlp))
    if not sinks and not metrics_port:
        return None

    emit = sinks[0] if len(sinks) == 1 else (multi_sink(*sinks) if sinks else (lambda _e: None))
    tracer = Tracer(emit, session_id=session_id)
    if metrics_port:
        metrics = SessionMetrics(tracer.session_id)
        metrics.start_server(port=metrics_port)
        tracer.metrics = metrics
    return tracer


VAULT_LINKS_RULE = (
    "VAULT LINKS: whenever you mention a vault note or file you read, created or "
    "changed, write it as a wikilink with its full vault path, e.g. "
    "[[Pawn/Analyses/2026-12-13 Weekly sync]] (drop .md; keep other extensions), "
    "so the user can open it with one click. Never give a bare path or just a file name."
)


def _system_extra(voice: Any) -> Optional[str]:
    """Extra system text: the profile's own, plus the vault-link rule for screen turns."""
    from pawn_agent.core.voice_profile import VoiceProfile  # noqa: PLC0415

    if voice is None:
        return VAULT_LINKS_RULE
    extra: Optional[str] = voice.system_extra()
    if isinstance(voice, VoiceProfile):
        return extra
    return f"{extra}\n\n{VAULT_LINKS_RULE}" if extra else VAULT_LINKS_RULE


def build_sallm_agent(
    cfg: AgentConfig,
    *,
    conversation_id: str,
    trace: Optional[Tracer] = None,
    voice: "Optional[VoiceProfile]" = None,
) -> Agent:
    """Construct one durable Agent for *conversation_id*.

    Layout under ``state_dir``::

        state.db          # SQLite: messages, skill stack, chunks, facts
        vectors/          # LanceDB index (rebuildable from SQLite)

    Resume = same ``state_dir`` + same ``conversation_id``.
    """
    from pawn_agent.core import persona  # noqa: PLC0415

    state_dir = resolve_state_dir(cfg)
    state_dir.mkdir(parents=True, exist_ok=True)

    selection = cfg.model_selection
    embedding = EmbeddingProfile(
        model=cfg.sallm.embedding_model,
        api_base=cfg.sallm.embedding_api_base,
    )

    compiled = load_profile_from_config(selection.profile)
    native = getattr(selection, "native_tools", None)
    if compiled is not None and native is not None:
        # Catalog ``native_tools`` wins over the profile's ``budgets.native_run_tool``.
        compiled.budgets = {**compiled.budgets, "native_run_tool": bool(native)}

    logger.debug(
        "Building sallm Agent conversation_id=%r model=%s api_base=%s state_dir=%s profile=%s",
        conversation_id,
        selection.litellm_model,
        selection.api_base,
        state_dir,
        selection.profile,
    )

    headers = completion_headers(selection, conversation_id)
    model = routed_litellm_model(selection)

    return Agent(
        model=model,
        api_base=selection.api_base,
        api_key=selection.api_key,
        extra_headers=headers or None,
        think=think_override(selection),
        tools=bind_conversation(
            voice.tools() if voice is not None else build_pawn_clitools(), conversation_id
        ),
        skills=voice.skills() if voice is not None else build_pawn_skills(),
        system=_system_extra(voice),
        # The core only; SallmChatSession sets the turn's audience before asking.
        identity=persona.block(cfg, persona.LOCKED),
        # Facts are extracted after the answer is delivered (registry).
        extract_mode="queue",
        state_path=state_dir / "state.db",
        vector_path=state_dir / "vectors",
        session_id=conversation_id,
        embedding_profile=embedding,
        retrieval=RetrievalConfig(
            memory_gate=True,
            search_mode="dense",
            use_instruct=True,
            use_rewrite=True,
            use_hyde=False,
        ),
        max_steps=int(cfg.sallm.max_steps),
        soft_max_steps=int(cfg.sallm.soft_max_steps or 0) or None,
        compiled_profile=compiled,
        trace=trace,
    )


def rebuild_agent_for_config(
    agent: Agent,
    cfg: AgentConfig,
    voice: "Optional[VoiceProfile]" = None,
) -> Agent:
    """Rebuild an Agent after a per-turn model override (same session id/paths).

    Used when queue/API passes ``model=`` for one run without changing the
    durable conversation identity.
    """
    return build_sallm_agent(
        cfg,
        conversation_id=agent.session_id,
        trace=agent.trace,
        voice=voice,
    )
