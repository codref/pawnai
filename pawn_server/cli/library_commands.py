"""``pawn-server library``: maintenance of the library (docs/LIBRARY.md)."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console

console = Console()

library_app = typer.Typer(help="Library maintenance.", no_args_is_help=True)


@library_app.callback()
def _group() -> None:
    """Keeps ``covers`` a subcommand while it is the only one."""


@library_app.command("covers")
def covers(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to YAML config."),
) -> None:
    """Fetch cover art for audio items that have none (needs ffmpeg)."""
    from pawn_agent.utils.config import load_config  # noqa: PLC0415
    from pawn_server.core import library  # noqa: PLC0415

    out = library.backfill_covers(load_config(config))
    console.print(f"{out['added']} cover(s) added, {out['without']} item(s) without artwork")
