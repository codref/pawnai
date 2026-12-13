"""Single-turn OpenAI-compatible completion on the active model selection.

Used by structured analysis and coworker extract/score. The conversational
agent is sallm; this helper is a one-shot LiteLLM call on the same catalog
selection (background default unless the caller already overrode ``cfg``).
"""

from __future__ import annotations

import asyncio
from typing import Optional

from pawn_agent.utils.config import AgentConfig
from pawn_agent.utils.model_catalog import completion_headers


async def run(
    cfg: AgentConfig,
    prompt: str,
    system_prompt: Optional[str] = None,
    *,
    think: Optional[bool] = None,
) -> str:
    """Run a single-turn completion and return the response string.

    ``think=False`` asks the provider to skip reasoning (Ollama and
    OpenAI-compatible hosts, via sallm); ``None`` keeps the model default.
    """
    from sallm.llm import complete  # noqa: PLC0415
    from sallm.messages import system, user  # noqa: PLC0415

    selection = cfg.model_selection
    messages = []
    if system_prompt:
        messages.append(system(system_prompt))
    messages.append(user(prompt))

    from pawn_agent.core.usage import (  # noqa: PLC0415
        caller_purpose,
        current_scope,
        ensure_installed,
        usage_scope,
    )

    ensure_installed(cfg)
    # The call runs in a worker thread, so name the purpose after our caller now.
    purpose = current_scope().get("purpose") or caller_purpose()

    def _call() -> str:
        extra: dict = {}
        if selection.api_key:
            extra["api_key"] = selection.api_key
        headers = completion_headers(selection, "pawn")
        if headers:
            extra["extra_headers"] = headers
        if think is not None:
            extra["think"] = think
        with usage_scope(purpose=purpose, model=selection.catalog_id):
            result = complete(
                model=selection.litellm_model,
                messages=messages,
                api_base=selection.api_base,
                **extra,
            )
        return str(result.get("content") or "")

    return await asyncio.to_thread(_call)
