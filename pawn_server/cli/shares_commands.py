"""``pawn-server shares``: see and kill public share links (docs/SHARING.md).

Works without the portal, so links can be revoked when it is unreachable or no
longer trusted. Links are created only in the portal.
"""

from __future__ import annotations

from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()

shares_app = typer.Typer(help="Public share links: list and revoke.", no_args_is_help=True)

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _cfg(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(config)


@shares_app.command("list")
def shares_list(
    all: bool = typer.Option(False, "--all", help="Include revoked, expired and burnt."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """List share links."""
    from pawn_server.core import shares  # noqa: PLC0415

    cfg = _cfg(config)
    table = Table("id", "kind", "title", "state", "mode", "password", "expires", "opens")
    for s in shares.list_shares(cfg):
        if not all and s["state"] not in ("active", "locked"):
            continue
        table.add_row(
            s["id"],
            s["kind"],
            s["title"],
            s["state"],
            s["mode"],
            "yes" if s["has_password"] else "[red]no[/red]",
            s["expires_at"] or "never",
            str(s["opens"]),
        )
    console.print(table)


@shares_app.command("revoke")
def shares_revoke(share_id: str, config: Optional[str] = ConfigOpt) -> None:
    """Kill one link."""
    from pawn_server.core import shares  # noqa: PLC0415

    try:
        view = shares.revoke(_cfg(config), share_id)
    except shares.ShareError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"[green]Revoked[/green] {view['title']}")


@shares_app.command("revoke-all")
def shares_revoke_all(
    yes: bool = typer.Option(False, "--yes", help="Do not ask."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Kill every link."""
    from pawn_server.core import shares  # noqa: PLC0415

    cfg = _cfg(config)
    if not yes:
        typer.confirm("Revoke every share link?", abort=True)
    console.print(f"[green]Revoked {shares.revoke_all(cfg)} link(s).[/green]")
