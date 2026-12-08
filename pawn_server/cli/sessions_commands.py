"""``pawn-server sessions``: rename sessions and manage the session trash."""

from __future__ import annotations

from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()

sessions_app = typer.Typer(
    help="Diarization sessions: rename, trash, restore, purge.",
    no_args_is_help=True,
)
trash_app = typer.Typer(help="The session trash (soft delete).", no_args_is_help=True)
sessions_app.add_typer(trash_app, name="trash")

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _cfg(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(config)


def _fail(exc: Exception) -> None:
    console.print(f"[red]{exc}[/red]")
    raise typer.Exit(1)


@sessions_app.command("rename")
def rename(
    session_id: str = typer.Argument(..., help="Session id."),
    title: str = typer.Argument("", help="New title; empty resets to the automatic one."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Set the display title of a session (the id does not change)."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    try:
        out = lc.set_title(_cfg(config).db_dsn, session_id, title or None)
    except lc.SessionLifecycleError as exc:
        _fail(exc)
    console.print(f"[green]{session_id}[/green] → {out['title'] or '(automatic title)'}")


@trash_app.command("list")
def trash_list(config: Optional[str] = ConfigOpt) -> None:
    """Sessions in the trash and when they will be purged."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    rows = lc.list_trash(_cfg(config))
    if not rows:
        console.print("[dim]The trash is empty.[/dim]")
        return
    table = Table("session", "title", "deleted", "purge after", "days left", "segments")
    for row in rows:
        table.add_row(
            row["session_id"],
            str(row["title"]),
            str(row["deleted_at"] or "")[:16],
            str(row["purge_after"] or "")[:16],
            str(row["days_left"] if row["days_left"] is not None else ""),
            str(row["segments"]),
        )
    console.print(table)


@trash_app.command("add")
def trash_add(
    session_ids: list[str] = typer.Argument(..., help="Session id(s) to move to the trash."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Move sessions to the trash."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    out = lc.trash_sessions(_cfg(config), session_ids)
    for sid in out["trashed"]:
        console.print(f"[yellow]trashed[/yellow] {sid}")
    for sid, err in out["errors"].items():
        console.print(f"[red]{sid}: {err}[/red]")


@trash_app.command("restore")
def trash_restore(
    session_id: str = typer.Argument(..., help="Session id."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Take a session out of the trash."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    try:
        lc.restore_session(_cfg(config), session_id)
    except lc.SessionLifecycleError as exc:
        _fail(exc)
    console.print(f"[green]restored[/green] {session_id}")


@trash_app.command("purge")
def trash_purge(
    session_id: Optional[str] = typer.Argument(None, help="Session id to delete for good."),
    confirm: str = typer.Option("", "--confirm", help="Must equal the session id."),
    expired: bool = typer.Option(False, "--expired", help="Purge sessions past their date."),
    keep_files: bool = typer.Option(
        False, "--keep-files", help="Delete DB rows only; keep the vault note and audio."
    ),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Delete one session for good (any session, trashed or not), or the expired trash."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    cfg = _cfg(config)
    if expired == bool(session_id):
        _fail(ValueError("Provide exactly one of SESSION_ID or --expired"))
    if expired:
        out = lc.purge_expired(cfg)
        console.print(
            f"purged {len(out['purged'])}, restored {len(out['restored'])}, "
            f"failed {len(out['failed'])}"
        )
        for sid, err in out["failed"].items():
            console.print(f"[red]{sid}: {err}[/red]")
        return
    assert session_id is not None
    if confirm.strip() != session_id.strip():
        _fail(ValueError("--confirm must equal the session id"))
    try:
        out = lc.purge_session(cfg, session_id, files=not keep_files)
    except lc.SessionLifecycleError as exc:
        _fail(exc)
    deleted = ", ".join(f"{k}={v}" for k, v in out["deleted"].items() if v)
    console.print(f"[green]purged[/green] {session_id}: {deleted or 'nothing left'}")
    for err in out["errors"]:
        console.print(f"[yellow]{err}[/yellow]")
