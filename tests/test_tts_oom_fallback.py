"""Kokoro TTSEngine moves to another GPU, then to CPU, when CUDA runs out of memory."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from pawn_core import tts as tts_mod
from pawn_core.tts import TTSEngine

loaded: list[str] = []
full: set[str] = set()


class _Result:
    def __init__(self) -> None:
        self.audio = np.zeros(240, dtype=np.float32)


class _FakePipeline:
    def __init__(self, lang_code: str, device: str) -> None:
        self.device = device
        loaded.append(device)

    def __call__(self, text, voice, speed):
        if self.device in full:
            raise RuntimeError("CUDA out of memory. Tried to allocate 52.00 MiB.")
        yield _Result()


@pytest.fixture(autouse=True)
def fake_kokoro(monkeypatch):
    loaded.clear()
    full.clear()
    mod = types.ModuleType("kokoro")
    mod.KPipeline = _FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro", mod)
    pytest.importorskip("soundfile")


def _free(monkeypatch, value):
    monkeypatch.setattr(tts_mod, "_cuda_free_mib", lambda: value)


def test_bare_cuda_picks_gpu_with_most_free_memory(monkeypatch):
    _free(monkeypatch, {0: 2000, 1: 6000})
    engine = TTSEngine(device="cuda", language_id="it")
    assert engine.synthesize("Ciao.")[:4] == b"RIFF"
    assert loaded == ["cuda:1"]
    engine.synthesize("Ancora.")
    assert loaded == ["cuda:1"]  # stays on the GPU it loaded on


def test_oom_moves_to_other_gpu(monkeypatch):
    _free(monkeypatch, {0: 4000, 1: 3000})
    full.add("cuda:0")
    engine = TTSEngine(device="cuda", language_id="it")
    engine.synthesize("Ciao.")
    assert loaded == ["cuda:0", "cuda:1"]
    assert all(k[0] == "cuda:1" for k in engine._pipelines)


def test_no_gpu_with_room_uses_cpu_without_trying_gpu(monkeypatch):
    _free(monkeypatch, {0: 2, 1: 1063})
    engine = TTSEngine(device="cuda", language_id="it")
    engine.synthesize("Ciao.")
    assert loaded == ["cpu"]


def test_all_gpus_oom_falls_back_to_cpu_with_cooldown(monkeypatch):
    _free(monkeypatch, {0: 4000, 1: 3000})
    full.update({"cuda:0", "cuda:1"})
    engine = TTSEngine(device="cuda", language_id="it")
    engine.synthesize("Ciao.")
    assert loaded == ["cuda:0", "cuda:1", "cpu"]
    assert list(engine._pipelines) == [("cpu", "i")]

    # Within the cooldown the GPUs are not retried.
    engine.synthesize("Ancora.")
    assert loaded == ["cuda:0", "cuda:1", "cpu"]

    # After it, the GPUs are looked at again.
    full.clear()
    engine._cpu_fallback_until = 0.0
    engine.synthesize("Di nuovo.")
    assert loaded[-1] == "cuda:0"


def test_explicit_index_is_used_as_given(monkeypatch):
    _free(monkeypatch, {0: 9000, 1: 100})
    engine = TTSEngine(device="cuda:1")
    engine.synthesize("Hi.")
    assert loaded == ["cuda:1"]


def test_unknown_free_memory_tries_plain_cuda_once(monkeypatch):
    _free(monkeypatch, None)
    full.add("cuda")
    engine = TTSEngine(device="cuda")
    engine.synthesize("Hi.")
    assert loaded == ["cuda", "cpu"]


def test_other_errors_are_not_swallowed(monkeypatch):
    _free(monkeypatch, {0: 4000})

    def boom(self, text, voice, speed):
        raise RuntimeError("bad voice")

    monkeypatch.setattr(_FakePipeline, "__call__", boom)
    engine = TTSEngine(device="cuda")
    with pytest.raises(RuntimeError, match="bad voice"):
        engine.synthesize("Hi.")
    assert loaded == ["cuda:0"]


def test_cpu_engine_never_looks_at_gpus(monkeypatch):
    monkeypatch.setattr(tts_mod, "_cuda_free_mib", lambda: pytest.fail("queried GPUs"))
    TTSEngine(device="cpu").synthesize("Hi.")
    assert loaded == ["cpu"]


def test_oom_detection():
    assert tts_mod._is_cuda_oom(RuntimeError("CUDA out of memory"))
    assert not tts_mod._is_cuda_oom(RuntimeError("out of range"))
