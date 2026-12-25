"""``pawn-agent me``: what Pawn knows about you (docs/PERSONA.md)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown

app = typer.Typer(help="What Pawn knows about you.", no_args_is_help=True)
console = Console()

_CONFIG = typer.Option(None, "--config", "-c", help="Path to pawnai.yaml")


def _cfg(path: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(path)


def _fail(exc: Exception) -> None:
    console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(1)


@app.command()
def show(config: Optional[str] = _CONFIG) -> None:
    """Print the live note."""
    from pawn_agent.core import about_me  # noqa: PLC0415

    try:
        console.print(Markdown(about_me.show(_cfg(config))))
    except Exception as exc:
        _fail(exc)


@app.command()
def seed(
    config: Optional[str] = _CONFIG,
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Catalog id to draft with"),
) -> None:
    """Draft the note from your People note, Goals and chat memory. Changes nothing live."""
    from pawn_agent.core import about_me_seed  # noqa: PLC0415
    from pawn_agent.utils.model_utils import _apply_model_override  # noqa: PLC0415

    cfg = _cfg(config)
    if model:
        _apply_model_override(cfg, model)
    try:
        key, text = asyncio.run(
            about_me_seed.seed(cfg, on_step=lambda s: console.print(f"[dim]{s}[/dim]"))
        )
    except Exception as exc:
        _fail(exc)
        return
    console.print(Markdown(text.split("---\n", 2)[-1]))
    console.print(
        f"\nDraft: {key}. Read it, delete or fix lines there, then run: pawn-agent me apply"
    )


@app.command()
def apply(config: Optional[str] = _CONFIG) -> None:
    """Put the draft you have read into About me."""
    from pawn_agent.core import about_me_seed  # noqa: PLC0415

    try:
        added = about_me_seed.apply_draft(_cfg(config))
    except Exception as exc:
        _fail(exc)
        return
    console.print(f"{added} facts are now in About me.")
