"""Short turns keep their speaker, and no job can lower the naming thresholds too far."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from pawn_diarize.core import queue_listener as ql
from pawn_diarize.core.diarization import DiarizationEngine

VOICES = {"a": np.array([1.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0])}
TURNS = [("a", 0.0, 2.5), ("b", 2.6, 2.9), ("a", 3.0, 5.5), ("b", 5.6, 8.0), ("noise", 8.1, 8.3)]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> tuple[DiarizationEngine, list[float]]:
    eng = DiarizationEngine(device="cpu")
    embedded: list[float] = []

    def crop(_wav: Any, _sr: int, start: float, end: float) -> np.ndarray:
        embedded.append(end - start)
        who = next(s for s, a, b in TURNS if a <= start < b)
        return VOICES[who]

    monkeypatch.setattr(eng, "_initialize_models", lambda: None)
    monkeypatch.setattr(
        eng, "_diarize_turns", lambda _a: [dict(speaker=s, start=a, end=b) for s, a, b in TURNS]
    )
    monkeypatch.setattr(eng, "_embed_crop", crop)
    return eng, embedded


def _wav(path: Path) -> str:
    sf.write(path, np.zeros(16000 * 9, dtype="float32"), 16000)
    return str(path)


def test_single_file_keeps_short_turns(engine: Any, tmp_path: Path) -> None:
    eng, embedded = engine
    out = eng.diarize(_wav(tmp_path / "1.wav"))
    spans = [(s["speaker"], s["start"]) for s in out["segments"]]
    assert spans == [("a", 0.0), ("b", 2.6), ("a", 3.0), ("b", 5.6)]
    assert min(embedded) >= 0.5  # a blip never becomes part of a voiceprint
    assert out["speakers"] == ["a", "b"]


def test_several_files_keep_short_turns(engine: Any, tmp_path: Path) -> None:
    eng, embedded = engine
    out = eng.diarize([_wav(tmp_path / "1.wav"), _wav(tmp_path / "2.wav")])
    segs = out["segments"]
    assert len(segs) == 8 and len({s["speaker"] for s in segs}) == 2
    short = [s for s in segs if s["duration"] < 0.5]
    long_b = [s for s in segs if s["original_label"] == "b" and s["duration"] > 1]
    assert len(short) == 2 and {s["speaker"] for s in short} == {s["speaker"] for s in long_b}
    assert min(embedded) >= 0.5


@pytest.mark.parametrize(
    ("asked", "cfg", "want"),
    [
        (0.2, {}, (0.6, 0.45)),
        (None, {}, (0.7, 0.55)),
        (0.8, {}, (0.8, 0.8)),
        (
            0.2,
            {"speakers": {"min_identify_threshold": 0.65, "min_cross_file_threshold": 0.5}},
            (0.65, 0.5),
        ),
    ],
)
def test_threshold_floors(asked: Any, cfg: dict, want: tuple[float, float]) -> None:
    params = {} if asked is None else {"threshold": asked, "cross_file_threshold": asked}
    got = tuple(ql._threshold(params, cfg, n) for n in ("threshold", "cross_file_threshold"))
    assert got == want
