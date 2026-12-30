"""Shared bootstrap for pawn CliTool entrypoints.

CliTools run as subprocesses. They must:
- load AgentConfig via the same discovery as the parent process
- print human-readable stdout (the model reads this)
- exit non-zero only on hard failure

Async ``*_impl`` helpers are driven with ``asyncio.run`` here because
sallm's tool runner is synchronous.
"""

from __future__ import annotations

import sys
from typing import Optional

from pawn_agent.utils.config import AgentConfig, load_config


def load_agent_config(config_path: Optional[str] = None) -> AgentConfig:
    """Load config; prefer explicit --config, else cwd yaml / env defaults."""
    cfg = load_config(config_path)
    _close_profile()
    _apply_parent_model(cfg)
    _install_usage(cfg)
    _install_run_writes(cfg)
    return cfg


def _close_profile() -> None:
    """Only the ``about_me`` tool writes the user's profile, not the note tools."""
    from pawn_core.vault import protect_key  # noqa: PLC0415

    protect_key("About me.md")


def _apply_parent_model(cfg: AgentConfig) -> None:
    """Run on the calling turn's model (``PAWN_PARENT_MODEL``) rather than the yaml default.

    A tool that calls an LLM itself would otherwise make a local model server unload the
    turn's model to load another one, and back, for every call.
    """
    import os  # noqa: PLC0415

    model = (os.environ.get("PAWN_PARENT_MODEL") or "").strip()
    if not model:
        return
    try:
        from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
            apply_model_selection,
            catalog_model_or_none,
            set_turn_model,
        )

        if catalog_model_or_none(cfg, model):
            apply_model_selection(cfg, model)
            set_turn_model(model)
    except Exception:  # noqa: BLE001 - keep the default model
        pass


def _install_usage(cfg: AgentConfig) -> None:
    """Record this tool's LLM calls against the parent turn (``PAWN_PARENT_RUN_ID``)."""
    import os  # noqa: PLC0415

    try:
        from pawn_agent.core.usage import install  # noqa: PLC0415

        tool = os.path.splitext(os.path.basename(sys.argv[0] or ""))[0] or None
        if tool in {"__main__", "-c", "-m"}:
            tool = None
        install(cfg, source="tool", purpose=tool, env_fallback=True)
    except Exception:  # noqa: BLE001 - usage recording is best effort
        pass


def _install_run_writes(cfg: AgentConfig) -> None:
    """Journal this tool's vault writes against the parent turn (``PAWN_PARENT_RUN_ID``)."""
    try:
        from pawn_agent.core.run_writes import install  # noqa: PLC0415

        install(cfg, env_fallback=True)
    except Exception:  # noqa: BLE001 - journaling is best effort
        pass


def print_out(text: str) -> None:
    """Write tool output to stdout (observation text for the ReAct loop)."""
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    sys.stdout.flush()


def fail(message: str, code: int = 1) -> int:
    """Print an error observation and return a non-zero exit code."""
    print_out(message if message.startswith("Error") else f"Error: {message}")
    return code
