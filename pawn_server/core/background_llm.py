"""One-shot completions on the background model (``agent.default``).

With ``agent.side_tasks_use_chat_model`` on, a call made for a chat turn runs on
that turn's model instead (``model_catalog.side_task_model``).

Used by small side tasks (portal chat auto-naming, image captions for the
file index) that should not run a full agent turn. The model selection is
applied to a shallow copy of the config so the process-wide selection is
left alone.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Optional

_JSON_RE = re.compile(r"\{.*\}", re.S)


def background_selection(cfg: Any, *, vision: bool = False) -> Optional[Any]:
    """Return a ``ModelSelection`` for a side task, or None.

    With *vision*, returns None unless the model is flagged ``vision: true``.
    """
    from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
        active_selection,
        apply_model_selection,
        model_is_vision,
        side_task_model,
    )

    if not hasattr(cfg, "agent"):
        return None
    background = side_task_model(cfg, vision=vision)
    if vision and not model_is_vision(cfg, background):
        return None
    local = copy.copy(cfg)
    if background:
        return apply_model_selection(local, background)
    return active_selection(local)


def reply_text(result: dict[str, Any], max_tokens: Optional[int] = None) -> str:
    """The reply of one completion; raises when it was cut off at *max_tokens*."""
    if max_tokens and result.get("finish_reason") in ("length", "max_tokens"):
        raise RuntimeError(f"the model hit the {max_tokens}-token output limit before finishing")
    return str(result.get("content") or "")


def complete_text(
    cfg: Any,
    messages: list[dict],
    *,
    session: str,
    vision: bool = False,
    think: Optional[bool] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """Run one completion on the background model; returns '' when unavailable.

    *think* False turns reasoning off (None leaves the provider's default);
    *max_tokens* caps the output, and a reply cut off there raises."""
    from sallm.llm import complete  # noqa: PLC0415

    from pawn_agent.utils.model_catalog import completion_headers  # noqa: PLC0415

    selection = background_selection(cfg, vision=vision)
    if selection is None:
        return ""
    extra: dict[str, Any] = {}
    if selection.api_key:
        extra["api_key"] = selection.api_key
    headers = completion_headers(selection, session)
    if headers:
        extra["extra_headers"] = headers
    if think is not None:
        extra["think"] = think
    if max_tokens:
        extra["max_tokens"] = max_tokens
    from pawn_agent.core.usage import ensure_installed, usage_scope  # noqa: PLC0415

    ensure_installed(cfg)
    with usage_scope(purpose=session, model=selection.catalog_id):
        result = complete(
            model=selection.litellm_model,
            messages=messages,
            api_base=selection.api_base,
            **extra,
        )
    return reply_text(result, max_tokens)


def describe_image(cfg: Any, path: Path, prompt: str, *, session: str) -> str:
    """Caption one image file with the background vision model ('' if none)."""
    from sallm.attachments import image_part  # noqa: PLC0415

    parts: list[dict] = [{"type": "text", "text": prompt}, image_part(path)]
    return complete_text(cfg, [{"role": "user", "content": parts}], session=session, vision=True)


def parse_json_object(raw: str) -> dict[str, Any]:
    """First ``{...}`` in *raw* as a dict (tolerates fences and chatter)."""
    match = _JSON_RE.search(raw or "")
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
