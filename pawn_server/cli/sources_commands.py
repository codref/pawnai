"""``pawn-server sources``: resolve a link and save what it points to
(docs/plans/SOURCES.md)."""

from __future__ import annotations

import json
from typing import Any, Optional

import typer
from rich.console import Console

console = Console()

sources_app = typer.Typer(
    help="Sources: save a podcast episode (Spotify, Apple, RSS link) into the library.",
    no_args_is_help=True,
)

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _cfg(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(config)


def _minutes(seconds: Any) -> str:
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return ""
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min"


def describe(bundle: Any) -> str:
    """A bundle as a few readable lines (CLI and agent)."""
    m = bundle.meta
    if bundle.unavailable:
        return f"Can't save this: {bundle.unavailable}"
    if bundle.candidates and bundle.primary is None:
        head = (
            f"{m.get('show') or bundle.title}: pick an episode"
            if m.get("is_show")
            else f"Not sure which episode of {m.get('show') or 'the show'} this is. Candidates"
        )
        lines = [head + ":"]
        for i, c in enumerate(bundle.candidates, 1):
            when = (c.get("published") or "")[:10]
            lines.append(
                f"  {i}. {c['title']} ({when}) --guid {c['guid']!r} --feed {c['feed_url']}"
            )
        return "\n".join(lines)
    size = bundle.primary.size if bundle.primary else None
    tr = [a for a in bundle.companions if a.role == "transcript"]
    bits = [
        f"{bundle.title}",
        f"  Show: {m.get('show')}" + (f" · {m.get('publisher')}" if m.get("publisher") else ""),
        f"  Published: {(m.get('published') or '')[:10]} · {_minutes(m.get('duration_s'))}"
        + (f" · {size >> 20} MB" if size else ""),
        f"  Audio: {bundle.primary.url if bundle.primary else '-'}",
        f"  Chapters: {len(m.get('chapters') or [])} · Transcript: {'link found' if tr else 'none listed'}",
    ]
    if m.get("saved_item_id"):
        bits.append(f"  Already in the library: {m['saved_item_id']}")
    return "\n".join(bits)


@sources_app.command("resolve")
def resolve_cmd(
    url: str = typer.Argument(
        ..., help="Spotify / Apple Podcasts / Pocket Casts / Overcast / RSS link."
    ),
    guid: str = typer.Option("", "--guid", help="Pick a candidate episode (with --feed)."),
    feed: str = typer.Option("", "--feed", help="Feed of the candidate (with --guid)."),
    as_json: bool = typer.Option(False, "--json", help="Print the whole bundle."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Show what a link points to, without downloading anything."""
    from pawn_server.core import sources  # noqa: PLC0415

    try:
        bundle = sources.resolve(url, _cfg(config), fresh=True, guid=guid, feed_url=feed)
    except sources.SourceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    if as_json:
        console.print_json(json.dumps(bundle.to_dict(), default=str))
    else:
        console.print(describe(bundle), highlight=False)


@sources_app.command("save")
def save_cmd(
    url: str = typer.Argument(
        ..., help="Spotify / Apple Podcasts / Pocket Casts / Overcast / RSS link."
    ),
    guid: str = typer.Option("", "--guid", help="Pick a candidate episode (with --feed)."),
    feed: str = typer.Option("", "--feed", help="Feed of the candidate (with --guid)."),
    collection: str = typer.Option("", "--collection"),
    tags: str = typer.Option("", "--tags", help="Comma separated."),
    background: bool = typer.Option(
        False, "--background", help="Start a job and return (default: wait and show progress)."
    ),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Save the episode a link points to into the library."""
    from pawn_server.core import sources  # noqa: PLC0415
    from pawn_server.core.sources import job as source_job  # noqa: PLC0415

    cfg = _cfg(config)
    try:
        bundle = sources.resolve(url, cfg, guid=guid, feed_url=feed)
    except sources.SourceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(describe(bundle), highlight=False)
    if not bundle.ready:
        raise typer.Exit(1)
    if bundle.meta.get("saved_item_id"):
        return
    jid = source_job.create_row(
        cfg,
        url=url,
        title=bundle.title,
        guid=guid,
        feed_url=feed,
        collection=collection,
        tags=[t.strip() for t in tags.split(",") if t.strip()],
        origin={"kind": "cli"},
    )
    if background:
        source_job.spawn_detached(cfg, jid, config_path=config)
        console.print(f"Started job [bold]{jid}[/bold].")
        return
    with console.status("Saving…"):
        item = source_job.run(cfg, jid)
    if item is None:
        from pawn_agent.utils.db import get_vault_task  # noqa: PLC0415

        row = get_vault_task(cfg.db_dsn, jid)
        console.print(f"[red]{row.result_text if row else 'failed'}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Saved[/green] {item['title']} → {item['note_path']}")
