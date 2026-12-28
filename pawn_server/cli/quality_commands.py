"""``pawn-server quality``: what goes wrong in agent turns (docs/QUALITY.md)."""

from __future__ import annotations

from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()
quality_app = typer.Typer(help="Bad answers: issues, evidence, status.", no_args_is_help=True)
ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _db(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415
    from pawn_agent.utils.db import _get_session  # noqa: PLC0415

    return _get_session(load_config(config).db_dsn)


def _find(db: Any, ref: str) -> str:
    """An issue id from an id, its start, or a code such as F-3A9C."""
    from pawn_agent.core.quality import issues  # noqa: PLC0415

    start = ref.lower().removeprefix("f-")
    ids = [i["id"] for i in issues.list_issues(db) if i["id"].startswith(start)]
    if len(ids) != 1:
        console.print(
            f"[red]{'No issue' if not ids else 'More than one issue'} matches {ref}[/red]"
        )
        raise typer.Exit(1)
    return ids[0]


@quality_app.command("list")
def list_issues(
    all_: bool = typer.Option(False, "--all", help="Also fixed and dismissed ones."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """List open issues, the latest first."""
    from pawn_agent.core.quality import issues  # noqa: PLC0415

    with _db(config) as db:
        rows = issues.list_issues(db, None if all_ else issues.OPEN)
    table = Table("Code", "Status", "Seen", "Last", "Issue", "Models")
    for r in rows:
        last = (r["last_seen"] or "")[:16].replace("T", " ")
        table.add_row(
            r["code"], r["status"], f"{r['count']}x", last, r["title"], ", ".join(r["models"])
        )
    console.print(table)


@quality_app.command("brief")
def brief(
    issue: str = typer.Argument(..., help="Issue code (F-3A9C) or id."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Print an issue with its evidence as Markdown. It can contain private text."""
    from pawn_agent.core.quality import issues  # noqa: PLC0415

    with _db(config) as db:
        typer.echo(issues.brief(db, _find(db, issue)))


@quality_app.command("status")
def status(
    issue: str = typer.Argument(..., help="Issue code (F-3A9C) or id."),
    value: str = typer.Argument(..., help="open, fixed or dismissed."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Mark an issue as fixed or dismissed, or open it again."""
    from pawn_agent.core.quality import issues  # noqa: PLC0415

    try:
        with _db(config) as db:
            row = issues.set_status(db, _find(db, issue), value)
            console.print(f"F-{row.id[:4].upper()} is {row.status}.")
    except issues.QualityError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
