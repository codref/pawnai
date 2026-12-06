"""``pawn-server tts``: speech engines and cloned voices (docs/TTS.md)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()

tts_app = typer.Typer(
    help="Speech engines (Kokoro, XTTS-v2) and cloned voices: check, say, voices.",
    no_args_is_help=True,
)
voices_app = typer.Typer(help="Cloned voices for XTTS-v2.", no_args_is_help=True)
tts_app.add_typer(voices_app, name="voices")

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to YAML config.")


def _cfg(config: Optional[str]) -> Any:
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    return load_config(config)


def _kokoro(cfg: Any) -> Any:
    from pawn_core.tts import TTSEngine  # noqa: PLC0415

    return TTSEngine(device=cfg.tts_device, language_id=cfg.tts_language, voice=cfg.tts_voice)


def _play(path: Path) -> None:
    for argv in (
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", str(path)],
        ["paplay", str(path)],
        ["aplay", "-q", str(path)],
    ):
        if shutil.which(argv[0]):
            subprocess.run(argv, check=False)  # noqa: S603 — fixed argv
            return
    console.print("[yellow]No player found (ffplay, paplay, aplay).[/yellow]")


def _speak(cfg: Any, text: str, lang: str, voice: str, out: Optional[Path], play: bool) -> None:
    from pawn_server.core import narration  # noqa: PLC0415

    started = time.monotonic()
    status = console.status("starting…")
    status.start()
    try:
        wav, seconds, engine, code, label = narration.speak_text(
            cfg,
            text,
            lang=lang,
            voice=voice,
            kokoro=_kokoro(cfg),
            progress=lambda d, n: status.update(f"speaking {d}/{n}"),
            on_loaded=lambda _: status.update(
                f"model loaded in {time.monotonic() - started:.0f}s · speaking"
            ),
        )
    except narration.NarrationError as exc:
        status.stop()
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    status.stop()
    target = out or Path(f"pawn-tts-{int(time.time())}.wav")
    target.write_bytes(wav)
    console.print(
        f"[green]{target}[/green] · {seconds:.1f}s audio · {label} · "
        f"{narration.LANG_NAMES.get(code, code)} · {time.monotonic() - started:.0f}s total"
    )
    if play:
        _play(target)


@tts_app.command("check")
def tts_check(
    config: Optional[str] = ConfigOpt,
    load: bool = typer.Option(
        False, "--load", help="Also start XTTS once (downloads the model on first run)."
    ),
) -> None:
    """Show engines, XTTS install/licence/device, and the voices folder."""
    from pawn_core import tts_engines as te  # noqa: PLC0415
    from pawn_server.core import voices  # noqa: PLC0415

    cfg = _cfg(config)
    x = cfg.tts.xtts
    python = te.worker_python(cfg)
    table = Table(show_header=False, box=None)
    table.add_row("engines", ", ".join(te.available_engines(cfg)))
    table.add_row("kokoro", f"{cfg.tts_voice} · {cfg.tts_language} · {cfg.tts_device}")
    table.add_row("xtts.enabled", str(x.enabled))
    table.add_row("xtts.accept_license", str(x.accept_license))
    table.add_row("xtts python", python)
    table.add_row("coqui-tts installed", str(te.xtts_importable(python)))
    table.add_row("xtts device", x.device)
    table.add_row("xtts speaker", x.speaker)
    table.add_row("voices dir", str(te.voices_dir(cfg)))
    table.add_row("voices", ", ".join(v["name"] for v in voices.list_voices(cfg)) or "—")
    console.print(table)
    problems = []
    if not te.xtts_importable(python):
        problems.append("install coqui-tts: uv sync --extra xtts")
    if not x.accept_license:
        problems.append(
            "XTTS-v2 is under the Coqui Public Model License (non-commercial): "
            "set tts.xtts.accept_license: true once you accept it"
        )
    if not x.enabled:
        problems.append("set tts.xtts.enabled: true to offer XTTS for narrations")
    for p in problems:
        console.print(f"[yellow]• {p}[/yellow]")
    if load:
        worker = te.SubprocessTTS(
            "xtts",
            python=python,
            model=x.model,
            device=x.device,
            timeout_s=x.timeout_s,
            accept_license=x.accept_license,
        )
        started = time.monotonic()
        with console.status("loading XTTS (first run downloads ~2 GB)…"):
            try:
                result = worker.run(["Test."], lang="en", speaker=x.speaker)
            except te.TTSWorkerError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(1)
        console.print(
            f"[green]XTTS ok[/green] on {result.info.get('device')} in "
            f"{time.monotonic() - started:.0f}s · {len(result.info.get('speakers') or [])} "
            "built-in speakers (the process has exited; nothing stays loaded)"
        )


@tts_app.command("say")
def tts_say(
    text: str = typer.Argument(..., help="Text to speak (use - to read stdin)."),
    lang: str = typer.Option("", "--lang", "-l", help="Language code (it, en, de, …)."),
    voice: str = typer.Option(
        "", "--voice", "-v", help="engine:voice — xtts:davide, xtts:@Ana Florence, kokoro:if_sara."
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="WAV file to write."),
    play: bool = typer.Option(False, "--play", help="Play it when done."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Speak text with the same engine/voice rules as library Listen."""
    if text == "-":
        text = sys.stdin.read()
    _speak(_cfg(config), text, lang, voice, out, play)


@voices_app.command("list")
def voices_list(config: Optional[str] = ConfigOpt) -> None:
    """List cloned voices."""
    from pawn_server.core import voices  # noqa: PLC0415

    rows = voices.list_voices(_cfg(config))
    if not rows:
        console.print("No cloned voices yet. Add one with [bold]pawn-server tts voices add[/bold].")
        return
    table = Table("name", "seconds", "samples", "source", "note")
    for v in rows:
        src = (v.get("sources") or [{}])[-1]
        where = src.get("session_id") or Path(str(src.get("path") or "")).name
        table.add_row(
            f"xtts:{v['name']}",
            f"{v['seconds']:.0f}",
            str(len(v["samples"])),
            f"{src.get('kind', '?')} {where}".strip(),
            v.get("note", ""),
        )
    console.print(table)


@voices_app.command("show")
def voices_show(name: str, config: Optional[str] = ConfigOpt) -> None:
    """Show one voice's samples and where they came from."""
    import json  # noqa: PLC0415

    from pawn_server.core import voices  # noqa: PLC0415

    try:
        console.print_json(json.dumps(voices.get_voice(_cfg(config), name)))
    except voices.VoiceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


@voices_app.command("add")
def voices_add(
    name: str = typer.Argument(..., help="Voice name (a-z, 0-9, _ and -)."),
    src: Optional[Path] = typer.Option(None, "--from", "-f", help="Audio file to clone from."),
    start: float = typer.Option(0.0, "--start", help="Seconds into --from."),
    end: Optional[float] = typer.Option(None, "--end", help="End second in --from."),
    session: Optional[str] = typer.Option(None, "--session", "-s", help="Diarized session id."),
    speaker: Optional[str] = typer.Option(
        None, "--speaker", help="Speaker in --session: label (SPEAKER_00) or display name."
    ),
    max_seconds: float = typer.Option(20.0, "--max-seconds", help="Sample length from a session."),
    note: str = typer.Option("", "--note", help="Free note kept in voice.json."),
    append: bool = typer.Option(False, "--append", help="Add another sample to an existing voice."),
    replace: bool = typer.Option(False, "--replace", help="Replace an existing voice."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm you may clone this voice."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Clone a voice from an audio file (6–30 s of clean speech) or a session speaker."""
    from pawn_server.core import voices  # noqa: PLC0415

    if bool(src) == bool(session):
        console.print("[red]Give either --from FILE or --session ID --speaker NAME.[/red]")
        raise typer.Exit(2)
    if session and not speaker:
        console.print("[red]--session needs --speaker.[/red]")
        raise typer.Exit(2)
    if not yes and not typer.confirm(
        "Only clone your own voice or one you have permission to use. Continue?"
    ):
        raise typer.Exit(1)
    consent = f"confirmed {time.strftime('%Y-%m-%d')}"
    cfg = _cfg(config)
    try:
        with console.status("preparing the sample…"):
            if src:
                v = voices.add_from_file(
                    cfg, name, str(src), start=start, end=end, note=note, consent=consent,
                    append=append, replace=replace,
                )  # fmt: skip
            else:
                v = voices.add_from_session(
                    cfg, name, str(session), str(speaker), max_seconds=max_seconds, note=note,
                    consent=consent, append=append, replace=replace,
                )  # fmt: skip
    except voices.VoiceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    console.print(
        f"[green]xtts:{v['name']}[/green] · {v['seconds']:.0f}s in {len(v['samples'])} "
        f"sample(s) · {v['dir']}\n"
        f"Try it: [bold]pawn-server tts voices try {v['name']} \"Ciao, questa è una prova.\" "
        "--lang it --play[/bold]"
    )


@voices_app.command("try")
def voices_try(
    name: str,
    text: str = typer.Argument(..., help="Text to speak."),
    lang: str = typer.Option("en", "--lang", "-l", help="Language code."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="WAV file to write."),
    play: bool = typer.Option(False, "--play", help="Play it when done."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Speak a test line with a cloned voice (XTTS)."""
    _speak(_cfg(config), text, lang, f"xtts:{name}", out, play)


@voices_app.command("remove")
def voices_remove(
    name: str,
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask."),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Delete a cloned voice and its samples."""
    from pawn_server.core import voices  # noqa: PLC0415

    if not yes and not typer.confirm(f"Delete voice {name!r} and its samples?"):
        raise typer.Exit(1)
    try:
        voices.remove_voice(_cfg(config), name)
    except voices.VoiceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    console.print(f"Removed {name}.")
