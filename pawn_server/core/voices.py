"""Cloned voices for XTTS (docs/TTS.md#voices).

Files only, so the CLI works without the server: ``{tts.voices_dir}/{name}/``
(default ``{state_dir}/voices``) holds ``sample.wav`` (24 kHz mono,
loudness-normalised, 6–30 s), optional ``sample-2.wav``… and ``voice.json``
(source, note, consent). A sample comes from an audio file or from one speaker
of a diarized session.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pawn_core.tts_engines import voices_dir

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
MIN_SECONDS = 6.0
MAX_SECONDS = 30.0
#: Session segments shorter than this are too choppy to clone from.
MIN_SEGMENT_SECONDS = 2.0
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


class VoiceError(Exception):
    pass


def check_name(name: str) -> str:
    name = (name or "").strip().lower()
    if not _NAME_RE.match(name):
        raise VoiceError(
            "voice names are 1–40 chars: a-z, 0-9, _ and -, starting with a letter or digit"
        )
    return name


def _dir(cfg: Any, name: str) -> Path:
    return voices_dir(cfg) / check_name(name)


def _samples(path: Path) -> list[Path]:
    return sorted(path.glob("sample*.wav"))


def _seconds(path: Path) -> float:
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate or 1)


def get_voice(cfg: Any, name: str) -> dict[str, Any]:
    path = _dir(cfg, name)
    meta_path = path / "voice.json"
    if not meta_path.is_file():
        raise VoiceError(f"no voice named {name!r}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = _samples(path)
    return {
        **meta,
        "name": path.name,
        "dir": str(path),
        "samples": [str(p) for p in samples],
        "seconds": round(sum(_seconds(p) for p in samples), 1),
    }


def list_voices(cfg: Any) -> list[dict[str, Any]]:
    root = voices_dir(cfg)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if (child / "voice.json").is_file():
            try:
                out.append(get_voice(cfg, child.name))
            except (VoiceError, ValueError, OSError) as exc:
                logger.warning("voice %s unreadable: %s", child.name, exc)
    return out


def sample_paths(cfg: Any, name: str) -> list[str]:
    paths = get_voice(cfg, name)["samples"]
    if not paths:
        raise VoiceError(f"voice {name!r} has no samples")
    return paths


def remove_voice(cfg: Any, name: str) -> None:
    path = _dir(cfg, name)
    if not path.is_dir():
        raise VoiceError(f"no voice named {name!r}")
    shutil.rmtree(path)


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise VoiceError("ffmpeg is required to prepare voice samples")
    return exe


def _decode(src: str, dst: Path, start: float = 0.0, duration: Optional[float] = None) -> None:
    """``src`` (any format ffmpeg reads) → 24 kHz mono WAV, optionally a slice."""
    argv = [_ffmpeg(), "-y", "-loglevel", "error"]
    if start > 0:
        argv += ["-ss", f"{start:.3f}"]
    argv += ["-i", src]
    if duration is not None:
        argv += ["-t", f"{duration:.3f}"]
    argv += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(dst)]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)  # noqa: S603
    if proc.returncode != 0:
        raise VoiceError(f"ffmpeg could not read the audio: {proc.stderr.strip()[:200]}")


def _loudnorm(src: Path, dst: Path) -> None:
    argv = [
        _ffmpeg(), "-y", "-loglevel", "error", "-i", str(src),
        "-af", "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=11",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(dst),
    ]  # fmt: skip
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)  # noqa: S603
    if proc.returncode != 0:
        raise VoiceError(f"ffmpeg loudnorm failed: {proc.stderr.strip()[:200]}")


def _store(
    cfg: Any,
    name: str,
    wav: Path,
    *,
    source: dict[str, Any],
    note: str,
    consent: str,
    append: bool,
    replace: bool,
) -> dict[str, Any]:
    seconds = _seconds(wav)
    if seconds < MIN_SECONDS:
        raise VoiceError(f"the sample is {seconds:.1f}s; XTTS needs at least {MIN_SECONDS:.0f}s")
    path = _dir(cfg, name)
    exists = (path / "voice.json").is_file()
    if exists and not (append or replace):
        raise VoiceError(f"voice {name!r} exists; pass --append to add a sample or --replace")
    if exists and replace:
        shutil.rmtree(path)
        exists = False
    path.mkdir(parents=True, exist_ok=True)
    n = len(_samples(path))
    target = path / ("sample.wav" if n == 0 else f"sample-{n + 1}.wav")
    _loudnorm(wav, target)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta: dict[str, Any] = {}
    if exists:
        meta = json.loads((path / "voice.json").read_text(encoding="utf-8"))
    meta.setdefault("name", path.name)
    meta.setdefault("created_at", now)
    meta["updated_at"] = now
    meta.setdefault("sources", []).append(
        {**source, "file": target.name, "seconds": round(seconds, 1)}
    )
    if note:
        meta["note"] = note
    meta["consent"] = consent
    (path / "voice.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return get_voice(cfg, path.name)


def add_from_file(
    cfg: Any,
    name: str,
    src: str,
    *,
    start: float = 0.0,
    end: Optional[float] = None,
    note: str = "",
    consent: str = "",
    append: bool = False,
    replace: bool = False,
) -> dict[str, Any]:
    """Clone from an audio file (trimmed to ``start..end``, at most 30 s)."""
    check_name(name)
    if not Path(src).is_file():
        raise VoiceError(f"no such file: {src}")
    if end is not None and end <= start:
        raise VoiceError("--end must be after --start")
    duration = min(MAX_SECONDS, (end - start) if end is not None else MAX_SECONDS)
    with tempfile.TemporaryDirectory(prefix="pawn-voice-") as tmp:
        wav = Path(tmp) / "cut.wav"
        _decode(src, wav, start, duration)
        return _store(
            cfg,
            name,
            wav,
            source={"kind": "file", "path": str(Path(src).resolve()), "start": start, "end": end},
            note=note,
            consent=consent,
            append=append,
            replace=replace,
        )


# ── session samples ──────────────────────────────────────────────────────────


def pick_segments(
    segments: list[dict[str, Any]],
    speaker_labels: set[str],
    *,
    max_seconds: float = 20.0,
    min_segment: float = MIN_SEGMENT_SECONDS,
) -> list[dict[str, Any]]:
    """The target speaker's longest clean segments, about ``max_seconds`` in all.

    ``segments`` are ``{start, end, label}`` for every speaker; a segment that
    overlaps another speaker's is skipped. Returns chronological pieces, the
    last one cut so the total does not exceed ``max_seconds``."""
    mine = [s for s in segments if s["label"] in speaker_labels]
    others = [s for s in segments if s["label"] not in speaker_labels]

    def clean(seg: dict[str, Any]) -> bool:
        return not any(o["start"] < seg["end"] and o["end"] > seg["start"] for o in others)

    candidates = sorted(
        (s for s in mine if s["end"] - s["start"] >= min_segment and clean(s)),
        key=lambda s: s["end"] - s["start"],
        reverse=True,
    )
    chosen: list[dict[str, Any]] = []
    total = 0.0
    for seg in candidates:
        if total >= max_seconds:
            break
        take = min(seg["end"] - seg["start"], max_seconds - total)
        if take < min_segment:
            break
        chosen.append({**seg, "end": seg["start"] + take})
        total += take
    return sorted(chosen, key=lambda s: s["start"])


def _session_segments(cfg: Any, session_id: str, speaker: str) -> tuple[list[dict], set[str], str]:
    """All labelled segments of a session, the labels that are ``speaker``, and its name."""
    from sqlalchemy import select  # noqa: PLC0415
    from sqlalchemy.orm import Session as OrmSession  # noqa: PLC0415

    from pawn_core.database import (  # noqa: PLC0415
        SessionSpeakerMap,
        SpeakerName,
        TranscriptionSegment,
        get_engine,
    )

    engine = get_engine(cfg.db_dsn)
    want = speaker.strip().lower()
    with OrmSession(engine) as db:
        rows = db.execute(
            select(
                TranscriptionSegment.original_speaker_label,
                TranscriptionSegment.start_time,
                TranscriptionSegment.end_time,
                TranscriptionSegment.audio_file,
            ).where(TranscriptionSegment.session_id == session_id)
        ).all()
        if not rows:
            raise VoiceError(f"session {session_id!r} has no segments")
        names: dict[str, str] = {}
        for m in db.execute(
            select(SessionSpeakerMap).where(SessionSpeakerMap.session_id == session_id)
        ).scalars():
            if m.display_name:
                names[m.local_label] = m.display_name
        files = {r[3] for r in rows if r[3]}
        if files:
            for n in db.execute(
                select(SpeakerName).where(SpeakerName.audio_file.in_(files))
            ).scalars():
                names.setdefault(n.local_speaker_label, n.speaker_name)
    segments = [{"label": str(r[0] or ""), "start": float(r[1]), "end": float(r[2])} for r in rows]
    labels = {s["label"] for s in segments}
    match = {
        label for label in labels if label.lower() == want or names.get(label, "").lower() == want
    }
    if not match:
        known = sorted({names.get(lbl, lbl) for lbl in labels if lbl})
        raise VoiceError(f"no speaker {speaker!r} in {session_id}; speakers: {', '.join(known)}")
    shown = next((names[lbl] for lbl in match if lbl in names), next(iter(match)))
    return segments, match, shown


def _local_audio(cfg: Any, path: str, tmp: Path) -> str:
    if not path.startswith("s3://"):
        if not Path(path).is_file():
            raise VoiceError(f"audio file missing: {path}")
        return path
    from pawn_diarize.core.s3 import parse_s3_uri  # noqa: PLC0415
    from pawn_server.core.sessions_api import _audio_client  # noqa: PLC0415

    client = _audio_client(cfg)
    bucket, key = parse_s3_uri(path, client.bucket)
    local = tmp / Path(key).name
    if not local.exists():
        client.download_file(key, str(local), bucket)
    return str(local)


def add_from_session(
    cfg: Any,
    name: str,
    session_id: str,
    speaker: str,
    *,
    max_seconds: float = 20.0,
    note: str = "",
    consent: str = "",
    append: bool = False,
    replace: bool = False,
) -> dict[str, Any]:
    """Clone one speaker of a diarized session from their longest clean turns."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from pawn_server.core.sessions_api import _load_session_files  # noqa: PLC0415

    check_name(name)
    max_seconds = max(MIN_SECONDS, min(MAX_SECONDS, max_seconds))
    segments, labels, shown = _session_segments(cfg, session_id, speaker)
    pieces = pick_segments(segments, labels, max_seconds=max_seconds)
    if sum(p["end"] - p["start"] for p in pieces) < MIN_SECONDS:
        raise VoiceError(
            f"{shown} has under {MIN_SECONDS:.0f}s of clean speech (no overlap, turns ≥ "
            f"{MIN_SEGMENT_SECONDS:.0f}s) in {session_id}"
        )
    files = _load_session_files(cfg, session_id)
    if not files:
        raise VoiceError(f"session {session_id!r} has no audio files")
    gap = np.zeros(int(SAMPLE_RATE * 0.25), dtype="float32")
    with tempfile.TemporaryDirectory(prefix="pawn-voice-") as tmpdir:
        tmp = Path(tmpdir)
        audio: list[Any] = []
        for i, piece in enumerate(pieces):
            f = next(
                (x for x in files if x["offset"] <= piece["start"] < x["offset"] + x["duration"]),
                files[-1],
            )
            local = _local_audio(cfg, f["audio_file"], tmp)
            out = tmp / f"piece-{i}.wav"
            _decode(local, out, piece["start"] - f["offset"], piece["end"] - piece["start"])
            data, _ = sf.read(str(out), dtype="float32")
            if audio:
                audio.append(gap)
            audio.append(data.reshape(-1))
        joined = tmp / "joined.wav"
        sf.write(str(joined), np.concatenate(audio), SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return _store(
            cfg,
            name,
            joined,
            source={
                "kind": "session",
                "session_id": session_id,
                "speaker": shown,
                "segments": [[round(p["start"], 2), round(p["end"], 2)] for p in pieces],
            },
            note=note,
            consent=consent,
            append=append,
            replace=replace,
        )
