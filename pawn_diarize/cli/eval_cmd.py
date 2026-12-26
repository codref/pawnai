"""``pawn-diarize eval``: measure transcripts against corrected excerpts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.table import Table

from .utils import console

eval_app = typer.Typer(
    help="Measure transcript quality against excerpts you corrected.", no_args_is_help=True
)

# Excerpts hold what people said: the folder is gitignored.
DEFAULT_DIR = Path(".pawn-eval")


def _dsn(db_dsn: Optional[str], config: Optional[str]) -> str:
    from ..core.config import AppConfig

    cfg = AppConfig(config_path=config) if config else AppConfig()
    return db_dsn or cfg.db_dsn


@eval_app.command("draft")
def draft_cmd(
    session_id: str = typer.Argument(..., help="Session id."),
    start: float = typer.Option(0.0, "--start", help="Where to begin, in minutes."),
    minutes: float = typer.Option(10.0, "--minutes", help="Length of the excerpt."),
    out: Optional[Path] = typer.Option(None, "--out", help="File to write."),
    force: bool = typer.Option(False, "--force", help="Overwrite the file."),
    db_dsn: Optional[str] = typer.Option(None, help="PostgreSQL DSN"),
    config: Optional[str] = typer.Option(None, "--config", help="pawnai.yaml path"),
) -> None:
    """Write an excerpt to correct by hand."""
    from ..core.evaluate import draft

    path = out or DEFAULT_DIR / f"{session_id.replace('/', '_')}@{start:g}.txt"
    if path.exists() and not force:
        console.print(f"[red]{path} exists (your corrections?). Pass --force to replace it.[/red]")
        raise typer.Exit(1)
    try:
        text = draft(_dsn(db_dsn, config), session_id, start=start * 60, minutes=minutes)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    console.print(f"Wrote {path}. Correct names and words, then: pawn-diarize eval score")


@eval_app.command("score")
def score_cmd(
    files: Optional[List[Path]] = typer.Argument(None, help="Corrected files (default: all)."),
    session: Optional[str] = typer.Option(
        None, "--session", help="Score this session instead, e.g. a copy (one file only)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
    db_dsn: Optional[str] = typer.Option(None, help="PostgreSQL DSN"),
    config: Optional[str] = typer.Option(None, "--config", help="pawnai.yaml path"),
) -> None:
    """Compare the stored transcripts with the corrected excerpts."""
    from ..core.evaluate import score_file

    paths = files or sorted(DEFAULT_DIR.glob("*.txt"))
    if not paths:
        console.print("Nothing to compare yet. Start with: pawn-diarize eval draft SESSION")
        raise typer.Exit(1)
    if session and len(paths) != 1:
        console.print("[red]--session needs exactly one file[/red]")
        raise typer.Exit(1)
    dsn = _dsn(db_dsn, config)
    scores = []
    for path in paths:
        try:
            scores.append(score_file(dsn, path, session_id=session))
        except (OSError, ValueError) as exc:
            console.print(f"[red]{path}: {exc}[/red]")
            raise typer.Exit(1)
    if as_json:
        typer.echo(json.dumps([s.as_dict() for s in scores], indent=2, ensure_ascii=False))
        return
    names = ("right_name", "right_voice", "misheard", "lost", "extra", "repeated")
    table = Table("session", "words", *(n.replace("_", " ") for n in names))
    for s in scores:
        table.add_row(s.session_id, str(s.words), *(f"{s.ratio(n):.1%}" for n in names))
    console.print(table)
