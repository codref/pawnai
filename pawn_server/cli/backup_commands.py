"""``pawn-server backup``: full archives of Pawn's data (docs/BACKUP.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()

backup_app = typer.Typer(
    help="Back up and restore Pawn's data: database, vault and audio buckets, local state.",
    no_args_is_help=True,
)

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _cfg(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(config)


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "?"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _split(only: Optional[str]) -> Optional[list[str]]:
    return [s.strip() for s in only.split(",") if s.strip()] if only else None


def _sections_table(sections: dict[str, Any]) -> Table:
    table = Table(show_header=True, header_style="bold")
    table.add_column("Section")
    table.add_column("Items", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Detail")
    for name, sec in sections.items():
        items = sec.get("objects", sec.get("files", sec.get("tables", "")))
        if isinstance(items, list):
            items = len(items)
        detail = sec.get("method") or sec.get("bucket") or sec.get("path") or ""
        if sec.get("tool"):
            detail = sec["tool"]
        table.add_row(
            name, str(items), human_bytes(sec.get("bytes")) if "bytes" in sec else "", str(detail)
        )
    return table


@backup_app.command("run")
def backup_run(
    only: Optional[str] = typer.Option(
        None, "--only", help="Comma list: db,vault,audio,state,matrix_store,browser,secrets."
    ),
    include_secrets: bool = typer.Option(
        False, "--include-secrets", help="Also archive the loaded pawnai.yaml (contains tokens)."
    ),
    no_upload: bool = typer.Option(False, "--no-upload", help="Skip the copy to backup.s3."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List what would be archived, with sizes."
    ),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Write one archive now (and upload it when backup.s3.bucket is set)."""
    from pawn_server.core.backup import run as backup  # noqa: PLC0415

    cfg = _cfg(config)
    try:
        if dry_run:
            inv = backup.inventory(cfg, only=_split(only), include_secrets=include_secrets)
            console.print(_sections_table(inv["sections"]))
            console.print(
                f"Estimated size: [bold]{human_bytes(inv['bytes'])}[/bold] "
                f"(database size on disk; the dump is smaller) → {inv['dir']} "
                f"(free {human_bytes(inv.get('disk_free_bytes'))})"
            )
            for w in inv["warnings"]:
                console.print(f"[yellow]{w}[/yellow]")
            return
        status = console.status("starting…")
        status.start()
        try:
            result = backup.run_backup(
                cfg,
                "cli",
                only=_split(only),
                include_secrets=include_secrets,
                upload=not no_upload,
                on_progress=lambda phase, info: status.update(
                    f"{phase}… {human_bytes(info.get('bytes'))}"
                ),
            )
        finally:
            status.stop()
    except backup.BackupBusy as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(2)
    except backup.BackupError as exc:
        console.print(f"[red]Backup failed: {exc}[/red]")
        raise typer.Exit(1)
    console.print(_sections_table(result["sections"]))
    console.print(f"[green]Wrote[/green] {result['path']} ({human_bytes(result['size_bytes'])})")
    if result["remote_uri"]:
        console.print(f"Uploaded to {result['remote_uri']}")
    for w in result["warnings"]:
        console.print(f"[yellow]{w}[/yellow]")
    pruned = result.get("pruned") or {}
    if pruned.get("local") or pruned.get("remote"):
        console.print(f"[dim]Pruned: {pruned}[/dim]")


@backup_app.command("list")
def backup_list(config: Optional[str] = ConfigOpt) -> None:
    """Archives on disk and in backup.s3, and recent runs."""
    from pawn_server.core.backup import run as backup  # noqa: PLC0415

    cfg = _cfg(config)
    local = backup.list_local(cfg)
    table = Table(title=f"Local: {backup.backup_dir(cfg)}", header_style="bold")
    for col in ("Archive", "Size", "Trigger", "Sections", "Warnings"):
        table.add_column(col)
    for row in local:
        table.add_row(
            row["name"],
            human_bytes(row["size_bytes"]),
            str(row.get("trigger") or ""),
            ", ".join(sorted((row.get("sections") or {}).keys())),
            str(row.get("warnings") or row.get("error") or ""),
        )
    console.print(table if local else "[dim]No local archives.[/dim]")
    try:
        remote = backup.list_remote(cfg)
        if remote:
            rt = Table(title="Remote", header_style="bold")
            for col in ("Archive", "Size", "URI"):
                rt.add_column(col)
            for row in remote:
                rt.add_row(row["name"], human_bytes(row["size_bytes"]), row["uri"])
            console.print(rt)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]Remote listing failed: {exc}[/yellow]")
    runs = backup.list_runs(cfg, limit=10)
    if runs:
        t = Table(title="Recent runs", header_style="bold")
        for col in ("Started", "Trigger", "Status", "Size", "Error"):
            t.add_column(col)
        for r in runs:
            t.add_row(
                r["started_at"] or "",
                r["trigger"],
                r["status"],
                human_bytes(r["size_bytes"]) if r["size_bytes"] else "",
                (r["error"] or "")[:80],
            )
        console.print(t)


@backup_app.command("verify")
def backup_verify(archive: Path = typer.Argument(..., help="Archive path.")) -> None:
    """Re-hash every member against the manifest."""
    from pawn_server.core.backup.archive import verify_archive  # noqa: PLC0415

    with console.status("verifying…"):
        result = verify_archive(archive)
    if result["ok"]:
        console.print(
            f"[green]OK[/green] {result['members']} members, {human_bytes(result['bytes'])}, "
            f"created {result['manifest'].get('created_at')}"
        )
        return
    for err in result["errors"]:
        console.print(f"[red]{err}[/red]")
    raise typer.Exit(1)


@backup_app.command("restore")
def backup_restore(
    archive: Path = typer.Argument(..., help="Archive path."),
    confirm: bool = typer.Option(False, "--confirm", help="Required: really restore."),
    only: Optional[str] = typer.Option(
        None, "--only", help="Comma list: db,vault,audio,state,matrix_store,files."
    ),
    force: bool = typer.Option(
        False, "--force", help="Restore over a non-empty database / while serve answers."
    ),
    overwrite_objects: bool = typer.Option(
        False,
        "--overwrite-objects",
        help="Re-upload S3 objects that already exist with the same size.",
    ),
    to_vault_bucket: Optional[str] = typer.Option(
        None, "--to-vault-bucket", help="Restore vault objects here."
    ),
    to_audio_bucket: Optional[str] = typer.Option(
        None, "--to-audio-bucket", help="Restore audio objects here."
    ),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Restore an archive into the configured database, buckets and state dir."""
    from pawn_server.core.backup.restore import RestoreError, restore_archive  # noqa: PLC0415

    cfg = _cfg(config)
    status = console.status("verifying…")
    status.start()
    try:
        result = restore_archive(
            cfg,
            archive,
            confirm=confirm,
            only=_split(only),
            force=force,
            overwrite_objects=overwrite_objects,
            to_vault_bucket=to_vault_bucket,
            to_audio_bucket=to_audio_bucket,
            progress=lambda part, info: status.update(f"restoring {part}… {info or ''}"),
        )
    except RestoreError as exc:
        status.stop()
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    except Exception as exc:  # noqa: BLE001
        status.stop()
        console.print(f"[red]Restore failed: {exc}[/red]")
        raise typer.Exit(1)
    status.stop()
    for key, value in result.items():
        console.print(f"[bold]{key}[/bold]: {value}")
    console.print(
        "[green]Restore finished.[/green] Run `alembic upgrade head` before starting serve."
    )


@backup_app.command("prune")
def backup_prune(config: Optional[str] = ConfigOpt) -> None:
    """Apply keep_last / remote_keep_last now."""
    from pawn_server.core.backup import run as backup  # noqa: PLC0415

    removed = backup.prune(_cfg(config))
    console.print(
        f"Removed local: {removed['local'] or 'none'}; remote: {removed['remote'] or 'none'}"
    )
