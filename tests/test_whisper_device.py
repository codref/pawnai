"""faster-whisper device mapping and retryable CUDA fallbacks."""

from __future__ import annotations

import pawn_core.transcription as tr


def test_whisper_device_kwargs_maps_cuda_index() -> None:
    assert tr._whisper_device_kwargs("cuda") == {"device": "cuda", "device_index": 0}
    assert tr._whisper_device_kwargs("cuda:0") == {"device": "cuda", "device_index": 0}
    assert tr._whisper_device_kwargs("cuda:1") == {"device": "cuda", "device_index": 1}
    assert tr._whisper_device_kwargs("cpu") == {"device": "cpu", "device_index": 0}


def test_unsupported_device_is_retryable() -> None:
    assert tr._is_retryable_device_error(ValueError("unsupported device cuda:1"))
    assert tr._is_retryable_device_error(RuntimeError("CUDA out of memory"))
    assert not tr._is_retryable_device_error(ValueError("bad model name"))


def test_whisper_init_uses_device_index(monkeypatch) -> None:  # noqa: ANN001
    calls: list[dict] = []

    class _FakeWhisperModel:
        def __init__(self, name, **kwargs):  # noqa: ANN001, ANN003
            calls.append({"name": name, **kwargs})

    monkeypatch.setattr(
        tr,
        "WhisperModel",
        _FakeWhisperModel,
        raising=False,
    )

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", _FakeWhisperModel)

    engine = tr.TranscriptionEngine(device="cuda", backend="whisper")
    engine._initialize_whisper_model()
    assert calls
    assert calls[0]["device"] == "cuda"
    assert calls[0]["device_index"] == 0
    assert engine.device in ("cuda", "cuda:0")
