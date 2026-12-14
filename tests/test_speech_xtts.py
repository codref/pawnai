"""POST /v1/audio/speech with an ``xtts:`` voice goes to XTTS-v2 on sallama."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_core import speech_client
from pawn_server.core import api_server, narration

AUTH = {"Authorization": "Bearer tok"}


def _cfg(*, xtts: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        api=SimpleNamespace(token="tok"),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn="sqlite://",
        tts_idle_timeout_minutes=10.0,
        tts_language="it",
        tts_voice="if_sara",
        tts_device="cpu",
        tts=SimpleNamespace(xtts=SimpleNamespace(enabled=xtts, speaker="Ana Florence")),
    )


class FakeKokoro:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def synthesize(self, text: str, **kw: Any) -> bytes:
        self.calls.append({"text": text, **kw})
        return b"KOKORO"


@pytest.fixture
def kokoro(monkeypatch: pytest.MonkeyPatch) -> FakeKokoro:
    engine = FakeKokoro()
    monkeypatch.setattr(api_server, "_get_tts_engine", lambda cfg: engine)
    return engine


@pytest.fixture
def spoken(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def fake_speak_text(cfg: Any, text: str, **kw: Any):
        seen.append({"text": text, **kw})
        return b"XTTS", 1.0, "xtts", kw.get("lang"), kw.get("voice")

    monkeypatch.setattr(narration, "speak_text", fake_speak_text)
    monkeypatch.setattr(speech_client, "enabled", lambda: True)
    return seen


def _post(cfg: Any, **body: Any):
    client = TestClient(api_server.create_app(cfg))
    return client.post("/v1/audio/speech", json={"model": "kokoro", "input": "Ciao", **body}, headers=AUTH)


def test_xtts_voice_goes_to_xtts(kokoro: FakeKokoro, spoken: list[dict[str, Any]]) -> None:
    resp = _post(_cfg(), voice="xtts:@Ana Florence", language="it")
    assert resp.status_code == 200
    assert resp.content == b"XTTS"
    assert spoken == [{"text": "Ciao", "lang": "it", "voice": "xtts:@Ana Florence"}]
    assert kokoro.calls == []


def test_xtts_voice_defaults_to_tts_language(kokoro: FakeKokoro, spoken: list[dict[str, Any]]) -> None:
    assert _post(_cfg(), voice="xtts:@Ana Florence").status_code == 200
    assert spoken[0]["lang"] == "it"


def test_plain_voice_stays_on_kokoro(kokoro: FakeKokoro, spoken: list[dict[str, Any]]) -> None:
    resp = _post(_cfg(), voice="im_nicola", language="it")
    assert resp.status_code == 200
    assert resp.content == b"KOKORO"
    assert spoken == []
    assert kokoro.calls[0]["voice"] == "im_nicola"


def test_xtts_off_is_422(kokoro: FakeKokoro, spoken: list[dict[str, Any]]) -> None:
    resp = _post(_cfg(xtts=False), voice="xtts:@Ana Florence")
    assert resp.status_code == 422
    assert "xtts is off" in resp.json()["detail"]


def test_xtts_without_sallama_is_422(
    kokoro: FakeKokoro, spoken: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(speech_client, "enabled", lambda: False)
    resp = _post(_cfg(), voice="xtts:@Ana Florence")
    assert resp.status_code == 422
    assert "sallama" in resp.json()["detail"]
    assert spoken == []


def test_narration_error_is_422(kokoro: FakeKokoro, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speech_client, "enabled", lambda: True)

    def boom(*a: Any, **kw: Any):
        raise narration.NarrationError("unknown voice")

    monkeypatch.setattr(narration, "speak_text", boom)
    resp = _post(_cfg(), voice="xtts:nobody")
    assert resp.status_code == 422
    assert resp.json()["detail"] == "unknown voice"


def test_kokoro_gets_secondary_language_from_config_or_request(kokoro: FakeKokoro, spoken) -> None:
    cfg = _cfg()
    cfg.tts_secondary_language = "en"
    assert _post(cfg, voice="if_sara", language="it").status_code == 200
    assert kokoro.calls[-1]["secondary_language"] == "en"
    assert _post(cfg, voice="if_sara", language="it", secondary_language="").status_code == 200
    assert kokoro.calls[-1]["secondary_language"] is None  # the request turns it off
    assert _post(_cfg(), voice="if_sara", secondary_language="en").status_code == 200
    assert kokoro.calls[-1]["secondary_language"] == "en"


def test_kokoro_gets_word_lists_from_config_or_request(kokoro: FakeKokoro, spoken) -> None:
    cfg = _cfg()
    cfg.tts_secondary_language = "en"
    cfg.tts_secondary_terms = ["code", " "]
    cfg.tts_native_terms = []
    assert _post(cfg, voice="if_sara", language="it").status_code == 200
    assert kokoro.calls[-1]["secondary_terms"] == ["code"]
    assert kokoro.calls[-1]["native_terms"] is None
    assert _post(cfg, voice="if_sara", secondary_terms=[], native_terms=["deploy"]).status_code == 200
    assert kokoro.calls[-1]["secondary_terms"] is None  # the request's own (empty) list wins
    assert kokoro.calls[-1]["native_terms"] == ["deploy"]
