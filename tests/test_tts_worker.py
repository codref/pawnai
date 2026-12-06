"""Short-lived TTS worker protocol and voice store (docs/TTS.md)."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from pawn_agent.utils.config import TtsConfig
from pawn_core import tts_engines as te
from pawn_server.core import voices


def test_worker_speaks_chunks_with_progress() -> None:
    seen: list[tuple[int, int]] = []
    loaded: list[dict] = []
    result = te.SubprocessTTS("fake").run(
        ["One.", "Two two.", "Three."],
        lang="it",
        progress=lambda d, n: seen.append((d, n)),
        on_loaded=loaded.append,
    )
    assert len(result.wavs) == 3 and result.sample_rate == 24000
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert loaded and loaded[0]["speakers"] == ["Fake One", "Fake Two"]
    assert result.wavs[0][:4] == b"RIFF"


def test_worker_reports_errors_and_timeouts() -> None:
    with pytest.raises(te.TTSWorkerError, match="boom"):
        te.SubprocessTTS("fake", extra={"fail": "boom"}).run(["x"], lang="en")
    with pytest.raises(te.TTSWorkerError, match="unknown engine"):
        te.SubprocessTTS("nope").run(["x"], lang="en")
    with pytest.raises(te.TTSWorkerError, match="timed out"):
        te.SubprocessTTS("fake", timeout_s=0.5, extra={"sleep": 10}).run(["x"], lang="en")


def test_xtts_requires_license_and_enabled() -> None:
    cfg = SimpleNamespace(tts=TtsConfig())
    with pytest.raises(te.TTSWorkerError, match="XTTS is off"):
        te.xtts_worker(cfg)
    cfg.tts.xtts.enabled = True
    worker = te.xtts_worker(cfg)
    assert worker.engine == "xtts" and not worker.accept_license
    with pytest.raises(te.TTSWorkerError, match="accept_license"):
        worker.run(["Ciao."], lang="it")


def test_pick_segments_prefers_long_clean_turns() -> None:
    segs = [
        {"label": "A", "start": 0.0, "end": 1.0},  # too short
        {"label": "A", "start": 2.0, "end": 12.0},  # 10 s, overlaps B
        {"label": "B", "start": 11.0, "end": 13.0},
        {"label": "A", "start": 20.0, "end": 28.0},  # 8 s clean
        {"label": "A", "start": 30.0, "end": 45.0},  # 15 s clean
    ]
    got = voices.pick_segments(segs, {"A"}, max_seconds=20)
    assert [(g["start"], g["end"]) for g in got] == [(20.0, 25.0), (30.0, 45.0)]


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _tone(path: Path, seconds: float) -> str:
    t = np.arange(int(16000 * seconds)) / 16000
    sf.write(str(path), 0.2 * np.sin(2 * np.pi * 180 * t), 16000)
    return str(path)


@needs_ffmpeg
def test_voice_store_add_list_append_remove(tmp_path: Path) -> None:
    cfg = SimpleNamespace(tts=TtsConfig(voices_dir=str(tmp_path / "voices")))
    src = _tone(tmp_path / "me.wav", 12)
    v = voices.add_from_file(cfg, "Davide", src, start=1, end=9, note="me", consent="yes")
    assert v["name"] == "davide" and 7.5 <= v["seconds"] <= 8.5
    info = sf.info(v["samples"][0])
    assert info.samplerate == 24000 and info.channels == 1
    with pytest.raises(voices.VoiceError, match="exists"):
        voices.add_from_file(cfg, "davide", src)
    v2 = voices.add_from_file(cfg, "davide", src, append=True)
    assert len(v2["samples"]) == 2 and len(v2["sources"]) == 2
    with pytest.raises(voices.VoiceError, match="at least"):
        voices.add_from_file(cfg, "short", src, end=3)
    assert [x["name"] for x in voices.list_voices(cfg)] == ["davide"]
    assert voices.sample_paths(cfg, "davide") == v2["samples"]
    voices.remove_voice(cfg, "davide")
    assert voices.list_voices(cfg) == []
    with pytest.raises(voices.VoiceError):
        voices.check_name("../etc")
