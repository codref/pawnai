"""Edge API (/v1/pawn/edge) — stateless calls for desktop assistants.

The golden files in contracts/edge/ are replayed by pawn-assistant's edge
client tests: change them here, run scripts/sync-contracts.sh, fix the client.
"""

from __future__ import annotations

import io
import json
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils import model_catalog
from pawn_agent.utils.config import ApiSection, DevicesConfig, EdgeConfig
from pawn_server.core import api_server, edge_api

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts" / "edge"
AUTH = {"Authorization": "Bearer tok"}
CATALOG = [
    "ollama@gemma3:1b",
    "ollama@gemma3:4b",
    "openai@gpt-4o-mini",
    "openrouter@deepseek/deepseek-v4.1-flash",
    "openrouter@z-ai/glm-5.3-flash",
]


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for block in text.split("\n\n"):
        event, data = "message", []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
        if data:
            out.append((event, json.loads("\n".join(data))))
    return out


def _no_ms(events: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    return [(e, {k: v for k, v in d.items() if k != "ms"}) for e, d in events]


def _cfg(**edge: Any) -> SimpleNamespace:
    api = ApiSection(token="tok")
    return SimpleNamespace(
        api=api,
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn="sqlite://",
        devices=DevicesConfig(voice_model="ollama@gemma3:4b"),
        edge=EdgeConfig(**edge),
        tts_language="it",
    )


@pytest.fixture(autouse=True)
def catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [SimpleNamespace(id=i) for i in CATALOG]
    monkeypatch.setattr(model_catalog, "catalog_entries", lambda _cfg: entries)
    monkeypatch.setattr(model_catalog, "is_catalog_id", lambda _cfg, raw: raw in CATALOG)
    monkeypatch.setattr(
        model_catalog,
        "catalog_model_or_none",
        lambda _cfg, raw: raw if (raw or "") in CATALOG else None,
    )
    monkeypatch.setattr(model_catalog, "get_background_model", lambda _cfg: "openai@gpt-4o-mini")

    def selection(_cfg: Any, model_id: str) -> SimpleNamespace:
        provider, _, name = model_id.partition("@")
        return SimpleNamespace(
            catalog_id=model_id,
            litellm_model=f"{'openai' if provider == 'openrouter' else provider}/{name}",
            api_base="https://openrouter.ai/api/v1" if provider == "openrouter" else None,
            api_key=None,
            user_agent=None,
        )

    monkeypatch.setattr(edge_api, "_selection", selection)


def _client(cfg: SimpleNamespace | None = None) -> TestClient:
    return TestClient(api_server.create_app(cfg or _cfg()))


# ── model choice ──────────────────────────────────────────────────────────────


def test_resolve_model_order() -> None:
    cfg = _cfg(intent_model="ollama@gemma3:1b")
    assert edge_api.resolve_model(cfg, "openai@gpt-4o-mini", "intent") == "openai@gpt-4o-mini"
    assert edge_api.resolve_model(cfg, None, "intent") == "ollama@gemma3:1b"
    # phrase falls back to the intent model, then the voice model, then background.
    assert edge_api.resolve_model(cfg, None, "phrase") == "ollama@gemma3:1b"
    assert edge_api.resolve_model(_cfg(), None, "phrase") == "ollama@gemma3:4b"
    bare = _cfg()
    bare.devices = DevicesConfig()
    assert edge_api.resolve_model(bare, None, "intent") == "openai@gpt-4o-mini"


def test_device_model_ignored_when_not_allowed() -> None:
    cfg = _cfg(intent_model="ollama@gemma3:1b")
    cfg.devices = DevicesConfig(allow_device_model=False)
    assert edge_api.resolve_model(cfg, "ollama@gemma3:4b", "intent") == "ollama@gemma3:1b"


# ── /intent ───────────────────────────────────────────────────────────────────


def test_intent_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = json.loads((CONTRACTS / "intent.json").read_text(encoding="utf-8"))
    seen: list[dict] = []

    def fake_complete(**kwargs: Any) -> dict:
        seen.append(kwargs)
        return {"content": golden["model_output"]}

    monkeypatch.setattr(edge_api, "complete", fake_complete)
    resp = _client().post("/v1/pawn/edge/intent", json=golden["request"], headers=AUTH)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["content"] == golden["response"]["content"]
    assert body["model"] == golden["response"]["model"]
    assert isinstance(body["ms"], float)
    call = seen[0]
    assert call["model"] == "ollama/gemma3:1b"
    assert call["temperature"] == 0
    assert call["think"] is False  # ollama: no reasoning trace on intents
    assert call["response_format"]["json_schema"]["schema"] == golden["request"]["schema"]
    assert call["messages"][0] == {"role": "system", "content": golden["request"]["system"]}


def test_intent_retries_without_schema_when_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_complete(**kwargs: Any) -> dict:
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise RuntimeError("provider does not support response_format json_schema")
        return {"content": 'sure: {"intent": "unknown"}'}

    monkeypatch.setattr(edge_api, "complete", fake_complete)
    body = {
        "system": "s",
        "text": "boh",
        "schema": {"type": "object"},
        "model": "openai@gpt-4o-mini",
    }
    resp = _client().post("/v1/pawn/edge/intent", json=body, headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["content"] == {"intent": "unknown"}
    assert len(calls) == 2 and "think" not in calls[0]  # plain OpenAI: leave reasoning alone


@pytest.mark.parametrize(
    ("model", "think"),
    [
        ("ollama@gemma3:1b", False),
        ("openrouter@deepseek/deepseek-v4.1-flash", False),  # → reasoning.effort none
        ("openrouter@z-ai/glm-5.3-flash", "low"),  # GLM refuses to switch it off
        ("openai@gpt-4o-mini", None),
    ],
)
def test_reasoning_is_switched_off(monkeypatch: pytest.MonkeyPatch, model: str, think: Any) -> None:
    seen: list[dict] = []

    def fake_complete(**kwargs: Any) -> dict:
        seen.append(kwargs)
        return {"content": '{"intent": "unknown"}'}

    monkeypatch.setattr(edge_api, "complete", fake_complete)
    body = {"system": "s", "text": "t", "schema": {}, "model": model}
    assert _client().post("/v1/pawn/edge/intent", json=body, headers=AUTH).status_code == 200
    assert seen[0].get("think", None) == think


def test_ollama_v1_catalog_entry_uses_native_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real ``ollama@…`` entry is ``openai/<model>`` on ``…:11434/v1``, where
    ``think`` is ignored and a reasoning model returns empty intent JSON."""
    seen: list[dict] = []

    def selection(_cfg: Any, model_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            catalog_id=model_id,
            litellm_model="openai/gemma3:1b",
            api_base="http://localhost:11434/v1/",
            api_key="ollama",
            user_agent=None,
            provider="ollama",
        )

    def fake_complete(**kwargs: Any) -> dict:
        seen.append(kwargs)
        return {"content": '{"intent": "radio.play", "station": "bbc radio 2"}'}

    monkeypatch.setattr(edge_api, "_selection", selection)
    monkeypatch.setattr(edge_api, "complete", fake_complete)
    body = {
        "system": "s",
        "text": "riproduci bbc radio 2",
        "schema": {},
        "model": "ollama@gemma3:1b",
    }
    resp = _client().post("/v1/pawn/edge/intent", json=body, headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["content"] == {"intent": "radio.play", "station": "bbc radio 2"}
    assert seen[0]["model"] == "ollama/gemma3:1b"
    assert seen[0]["api_base"] == "http://localhost:11434"
    assert seen[0]["think"] is False


def test_intent_unknown_model_is_422() -> None:
    golden = json.loads((CONTRACTS / "intent.json").read_text(encoding="utf-8"))["unknown_model"]
    body = {"system": "s", "text": "t", "schema": {}, "model": "ollama@nope"}
    resp = _client().post("/v1/pawn/edge/intent", json=body, headers=AUTH)
    assert resp.status_code == golden["status"]
    assert resp.json()["detail"]["message"] == golden["detail"]["message"]
    assert resp.json()["detail"]["models"] == CATALOG


def test_intent_model_failure_is_502(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_kw: Any) -> dict:
        raise ConnectionError("ollama down")

    monkeypatch.setattr(edge_api, "complete", boom)
    resp = _client().post(
        "/v1/pawn/edge/intent", json={"system": "s", "text": "t", "schema": {}}, headers=AUTH
    )
    assert resp.status_code == 502
    assert "ollama down" in resp.json()["detail"]


def test_edge_requires_token() -> None:
    resp = _client().post("/v1/pawn/edge/intent", json={"system": "s", "text": "t"})
    assert resp.status_code == 401


# ── /phrase ───────────────────────────────────────────────────────────────────


def _chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


def test_phrase_streams_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = parse_sse((CONTRACTS / "phrase.sse").read_text(encoding="utf-8"))
    pieces = [d["text"] for e, d in golden if e == "delta"]
    seen: list[dict] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        seen.append(kwargs)

        async def gen():
            yield _chunk("")
            for piece in pieces:
                yield _chunk(piece)

        return gen()

    monkeypatch.setattr(edge_api, "acompletion", fake_acompletion)
    body = {
        "messages": [{"role": "system", "content": "short"}, {"role": "user", "content": "ok"}],
        "temperature": 0.7,
        "max_tokens": 40,
        "stop": ["\n"],
        "repeat_penalty": 1.1,
        "model": "ollama@gemma3:4b",
    }
    resp = _client().post("/v1/pawn/edge/phrase", json=body, headers=AUTH)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert _no_ms(parse_sse(resp.text)) == _no_ms(golden)
    call = seen[0]
    assert call["stream"] is True
    assert call["temperature"] == 0.7 and call["max_tokens"] == 40 and call["stop"] == ["\n"]
    assert "top_p" not in call and "repeat_penalty" not in call


def test_phrase_error_event(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = parse_sse((CONTRACTS / "phrase_error.sse").read_text(encoding="utf-8"))

    async def fake_acompletion(**_kw: Any) -> Any:
        raise RuntimeError(golden[0][1]["message"])

    monkeypatch.setattr(edge_api, "acompletion", fake_acompletion)
    body = {"messages": [{"role": "user", "content": "ok"}]}
    resp = _client().post("/v1/pawn/edge/phrase", json=body, headers=AUTH)
    assert resp.status_code == 200
    assert parse_sse(resp.text) == golden


def test_phrase_without_text_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = parse_sse((CONTRACTS / "phrase_empty.sse").read_text(encoding="utf-8"))
    seen: list[dict] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        seen.append(kwargs)

        async def gen():
            yield _chunk("")  # a reasoning model that spent max_tokens thinking

        return gen()

    monkeypatch.setattr(edge_api, "acompletion", fake_acompletion)
    body = {"messages": [{"role": "user", "content": "ok"}], "model": "ollama@gemma3:4b"}
    resp = _client().post("/v1/pawn/edge/phrase", json=body, headers=AUTH)
    assert parse_sse(resp.text) == golden
    assert seen[0]["think"] is False


def test_phrase_needs_messages() -> None:
    resp = _client().post("/v1/pawn/edge/phrase", json={"messages": []}, headers=AUTH)
    assert resp.status_code == 422


# ── /asr ──────────────────────────────────────────────────────────────────────


def _wav(seconds: float = 0.5, rate: int = 16000, channels: int = 1) -> bytes:
    n = int(seconds * rate)
    pcm = (np.sin(np.linspace(0, 440, n * channels)) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class FakeWhisper:
    # Whisper's language ID: Portuguese wins overall, English among it/en/fr.
    probs = {"pt": 0.5, "en": 0.3, "it": 0.15, "fr": 0.05}

    def __init__(self, size: str) -> None:
        self.size = size
        self.calls: list[dict] = []
        self.detect_calls = 0

    def detect_language(self, audio: Any, **kwargs: Any) -> tuple[str, float, list]:
        self.detect_calls += 1
        assert not isinstance(kwargs.get("vad_parameters"), dict)  # faster-whisper wants VadOptions
        ranked = sorted(self.probs.items(), key=lambda kv: -kv[1])
        return ranked[0][0], ranked[0][1], ranked

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list, None]:
        self.calls.append({"samples": len(audio), **kwargs})
        return [SimpleNamespace(text=" accendi la luce"), SimpleNamespace(text=" in cucina ")], None


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeWhisper]:
    loaded: dict[str, FakeWhisper] = {}

    def loader(size: str, _device: str, _compute: str) -> FakeWhisper:
        loaded[size] = FakeWhisper(size)
        return loaded[size]

    asr = edge_api.EdgeASR(loader=loader)
    monkeypatch.setattr(edge_api, "_asr", asr)
    yield loaded
    asr.unload_all()


def test_asr_golden(whisper: dict[str, FakeWhisper]) -> None:
    golden = json.loads((CONTRACTS / "asr.json").read_text(encoding="utf-8"))
    resp = _client().post(
        "/v1/pawn/edge/asr",
        data=golden["form"],
        files={"file": ("utt.wav", _wav(), "audio/wav")},
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == golden["response"]["text"]
    assert body["model"] == golden["response"]["model"]
    call = whisper["small"].calls[0]
    assert call["language"] == "it"
    assert call["initial_prompt"] == "luce, cucina, timer"
    assert call["samples"] == 8000


def test_asr_multilingual_golden(whisper: dict[str, FakeWhisper]) -> None:
    golden = json.loads((CONTRACTS / "asr.json").read_text(encoding="utf-8"))["multilingual"]
    form = dict(golden["form"], prompts=json.dumps(golden["form"]["prompts"]))
    resp = _client().post(
        "/v1/pawn/edge/asr",
        data=form,
        files={"file": ("utt.wav", _wav(), "audio/wav")},
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(golden["response"]) <= set(body)
    assert body["language"] == "en"
    assert body["language_prob"] == pytest.approx(0.3 / 0.5, abs=1e-3)  # renormalised over it/en/fr
    call = whisper["small"].calls[0]
    assert call["language"] == "en"
    assert call["initial_prompt"] == golden["form"]["prompts"]["en"]


def test_asr_forced_or_single_language_skips_detection(whisper: dict[str, FakeWhisper]) -> None:
    client = _client()
    for data in ({"language": "it", "languages": "it,en"}, {"languages": "fr"}):
        resp = client.post(
            "/v1/pawn/edge/asr",
            data=data,
            files={"file": ("utt.wav", _wav(), "audio/wav")},
            headers=AUTH,
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["language_prob"] == 1.0
    fake = whisper["small"]
    assert fake.detect_calls == 0
    assert [c["language"] for c in fake.calls] == ["it", "fr"]


def test_asr_rejects_bad_prompts(whisper: dict[str, FakeWhisper]) -> None:
    resp = _client().post(
        "/v1/pawn/edge/asr",
        data={"languages": "it,en", "prompts": "[1, 2]"},
        files={"file": ("utt.wav", _wav(), "audio/wav")},
        headers=AUTH,
    )
    assert resp.status_code == 422


def test_parse_languages() -> None:
    assert edge_api.parse_languages(" it, EN,fr_FR,it ,") == ("it", "en", "fr")
    assert edge_api.parse_languages("") == ()


def test_asr_default_size_and_resample(whisper: dict[str, FakeWhisper]) -> None:
    cfg = _cfg(asr_model="base")
    resp = _client(cfg).post(
        "/v1/pawn/edge/asr",
        files={"file": ("utt.wav", _wav(1.0, rate=48000, channels=2), "audio/wav")},
        headers=AUTH,
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "faster-whisper/base"
    call = whisper["base"].calls[0]
    assert call["samples"] == 16000 and call["language"] is None


def test_asr_rejects_unknown_size_and_bad_wav(whisper: dict[str, FakeWhisper]) -> None:
    client = _client()
    resp = client.post(
        "/v1/pawn/edge/asr",
        data={"model": "huge"},
        files={"file": ("utt.wav", _wav(), "audio/wav")},
        headers=AUTH,
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["models"] == list(edge_api.ASR_MODELS)
    resp = client.post(
        "/v1/pawn/edge/asr", files={"file": ("x.wav", b"not a wav", "audio/wav")}, headers=AUTH
    )
    assert resp.status_code == 422
    assert not whisper


def test_asr_engine_unloads_when_idle() -> None:
    asr = edge_api.EdgeASR(loader=lambda size, *_: FakeWhisper(size))
    cfg = _cfg(asr_idle_minutes=0.0005)  # 30 ms
    asr.model(cfg, "tiny")
    assert asr.loaded() == ["tiny"]
    deadline = time.monotonic() + 2
    while asr.loaded() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert asr.loaded() == []


# ── /warm ─────────────────────────────────────────────────────────────────────


def test_warm_returns_at_once_and_starts_parts(
    monkeypatch: pytest.MonkeyPatch, whisper: dict[str, FakeWhisper]
) -> None:
    golden = json.loads((CONTRACTS / "warm.json").read_text(encoding="utf-8"))
    pinged: list[dict] = []

    def slow_complete(**kwargs: Any) -> dict:
        time.sleep(0.2)
        pinged.append(kwargs)
        return {"content": "ok"}

    monkeypatch.setattr(edge_api, "complete", slow_complete)
    with _client() as client:
        t0 = time.perf_counter()
        resp = client.post("/v1/pawn/edge/warm", json=golden["request"], headers=AUTH)
        took = time.perf_counter() - t0
        assert resp.status_code == 200
        assert resp.json() == golden["response"]
        assert took < 0.2
        deadline = time.monotonic() + 3
        while (not pinged or "small" not in whisper) and time.monotonic() < deadline:
            time.sleep(0.02)
        while len(pinged) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
    # Each model the client named is loaded, so its first real call is warm.
    assert sorted(c["model"] for c in pinged) == ["ollama/gemma3:1b", "ollama/gemma3:4b"]
    assert all(c["max_tokens"] == 1 for c in pinged)
    assert "small" in whisper


class FakeEngine:
    backend = "nemo"
    model_name = "nvidia/parakeet-tdt-0.6b-v3"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.loaded = False

    def transcribe(self, paths: list[str], include_timestamps: bool = True) -> list[dict]:
        with wave.open(paths[0], "rb") as w:
            rate, frames = w.getframerate(), w.getnframes()
        self.calls.append({"rate": rate, "frames": frames, "ts": include_timestamps})
        return [{"text": " Riproduci stress fracture from the library. "}]

    def _initialize_model(self) -> None:
        self.loaded = True


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = FakeEngine()
    monkeypatch.setattr(api_server, "_get_transcription_engine", lambda _cfg: fake)
    return fake


def _parakeet_client(cfg: SimpleNamespace | None = None) -> TestClient:
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(
        edge_api.build_router(
            lambda: cfg or _cfg(), lambda: None, None, api_server._get_transcription_engine
        )
    )
    return TestClient(app)


def test_asr_parakeet(engine: FakeEngine, whisper: dict[str, FakeWhisper]) -> None:
    client = _parakeet_client()
    resp = client.post(
        "/v1/pawn/edge/asr",
        data={"model": "parakeet", "languages": "it,en", "prompts": json.dumps({"it": "luce"})},
        files={"file": ("utt.wav", _wav(1.0, rate=48000, channels=2), "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == "Riproduci stress fracture from the library."
    assert body["model"] == "nvidia/parakeet-tdt-0.6b-v3"
    assert body["language"] is None and body["language_prob"] == 0.0
    assert engine.calls == [{"rate": 16000, "frames": 16000, "ts": False}]
    assert not whisper  # no edge Whisper loaded

    resp = client.post(
        "/v1/pawn/edge/asr",
        data={"model": "parakeet", "languages": "it"},
        files={"file": ("utt.wav", _wav(), "audio/wav")},
    )
    assert resp.json()["language"] == "it" and resp.json()["language_prob"] == 1.0


def test_asr_models_catalog(engine: FakeEngine) -> None:
    resp = _parakeet_client(_cfg(asr_model="parakeet")).get("/v1/pawn/edge/asr/models")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["default"] == "parakeet"
    assert [m["id"] for m in body["models"]] == list(edge_api.ASR_MODELS)
    by_id = {m["id"]: m for m in body["models"]}
    assert by_id["small"] == {
        "id": "small",
        "label": "faster-whisper/small",
        "detects_language": True,
        "server_engine": False,
    }
    assert by_id["parakeet"]["label"] == "nvidia/parakeet-tdt-0.6b-v3"
    assert by_id["parakeet"]["detects_language"] is False
    assert by_id["parakeet"]["server_engine"] is True
    assert not engine.loaded  # listing does not load the model


def test_asr_models_whisper_backend_and_no_engine() -> None:
    whisper_engine = SimpleNamespace(backend="whisper", whisper_model_name="large-v3")
    body = edge_api.asr_catalog(_cfg(), whisper_engine)
    assert body["default"] == "small"
    assert body["models"][-1]["label"] == "faster-whisper/large-v3"

    # A router without a transcription engine does not offer parakeet.
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(edge_api.build_router(lambda: _cfg(), lambda: None))
    resp = TestClient(app).get("/v1/pawn/edge/asr/models")
    assert resp.status_code == 200, resp.text
    assert [m["id"] for m in resp.json()["models"]] == list(edge_api.ASR_SIZES)


def test_asr_parakeet_as_default_and_warm(
    engine: FakeEngine, whisper: dict[str, FakeWhisper]
) -> None:
    client = _parakeet_client(_cfg(asr_model="parakeet"))
    resp = client.post("/v1/pawn/edge/asr", files={"file": ("utt.wav", _wav(), "audio/wav")})
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "nvidia/parakeet-tdt-0.6b-v3"
    with client:
        warm = client.post("/v1/pawn/edge/warm", json={"parts": ["asr"]})
        assert warm.json()["parts"] == ["asr"]
        deadline = time.monotonic() + 2.0
        while not engine.loaded and time.monotonic() < deadline:
            time.sleep(0.01)
    assert engine.loaded and not whisper


# ── decide ────────────────────────────────────────────────────────────────────
def _ollama_selection(_cfg: Any, model_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        catalog_id=model_id,
        litellm_model="openai/" + model_id.partition("@")[2],
        api_base="http://localhost:11434/v1/",
        api_key="ollama",
        user_agent=None,
        provider="ollama",
    )


def _fake_systemone(seen: list[dict], favourite: str) -> Callable[..., dict]:
    def call(base: str, body: dict, timeout: float = 30.0) -> dict:
        seen.append({"base": base, **body})
        keys = list(body["questions"]["q"]["criteria"])
        rest = (1.0 - 0.9) / (len(keys) - 1) if favourite in keys else 1.0 / len(keys)
        probs = {k: (0.9 if k == favourite else rest) for k in keys}
        return {
            "model": body["model"],
            "answers": {"q": {"type": "choice", "probabilities": probs}},
        }

    return call


def test_decide_asks_ollama_systemone(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(edge_api, "_selection", _ollama_selection)
    monkeypatch.setattr(edge_api, "ollama_systemone", _fake_systemone(seen, "clock.time"))
    body = {
        "state": "che ore so",
        "question": "Which command?",
        "options": {"clock.time": "Tell the time", "unknown": ""},
    }
    resp = _client(_cfg(decide_model="ollama@gemma3:1b")).post(
        "/v1/pawn/edge/decide", json=body, headers=AUTH
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["choice"] == "clock.time" and data["model"] == "ollama@gemma3:1b"
    assert data["probabilities"] == {"clock.time": 0.9, "unknown": 0.1}
    assert seen == [
        {
            "base": "http://localhost:11434",
            "model": "gemma3:1b",
            "state": "che ore so",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Which command?",
                    "criteria": {"clock.time": "Tell the time", "unknown": None},
                }
            },
        }
    ]


def test_decide_reads_many_options_in_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(edge_api, "_selection", _ollama_selection)
    monkeypatch.setattr(edge_api, "ollama_systemone", _fake_systemone(seen, "o37"))
    options = {f"o{i}": f"option {i}" for i in range(46)}
    body = {"state": "x", "question": "q", "options": options, "model": "ollama@gemma3:4b"}
    resp = _client().post("/v1/pawn/edge/decide", json=body, headers=AUTH)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    sizes = [len(c["questions"]["q"]["criteria"]) for c in seen]
    assert sizes == [23, 23, 26]  # two groups, then a final of 13 leaders each
    assert data["choice"] == "o37"
    assert sum(data["probabilities"].values()) == pytest.approx(1.0, abs=5e-3)  # 46 values rounded to 4 places


def test_decide_needs_an_ollama_model(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    body = {"state": "x", "question": "q", "options": {"a": "", "b": ""}}
    assert client.post("/v1/pawn/edge/decide", json=body, headers=AUTH).status_code == 422
    body["model"] = "openai@gpt-4o-mini"
    resp = client.post("/v1/pawn/edge/decide", json=body, headers=AUTH)
    assert resp.status_code == 422 and "not an Ollama model" in resp.text
    body["options"] = {"a": ""}
    assert client.post("/v1/pawn/edge/decide", json=body, headers=AUTH).status_code == 422


def test_decide_ollama_failure_is_502(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> dict:
        raise RuntimeError("Ollama HTTP 404: model 'kev' not found")

    monkeypatch.setattr(edge_api, "_selection", _ollama_selection)
    monkeypatch.setattr(edge_api, "ollama_systemone", boom)
    body = {
        "state": "x",
        "question": "q",
        "options": {"a": "", "b": ""},
        "model": "ollama@gemma3:1b",
    }
    resp = _client().post("/v1/pawn/edge/decide", json=body, headers=AUTH)
    assert resp.status_code == 502 and "not found" in resp.text


def test_warm_xtts_voice_speaks_through_xtts(monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_core import speech_client
    from pawn_server.core import narration

    spoken: list[dict] = []
    monkeypatch.setattr(speech_client, "enabled", lambda: True)
    monkeypatch.setattr(
        narration, "speak_text", lambda cfg, text, **kw: spoken.append({"text": text, **kw}) or (b"", 0.0, "", "", "")
    )
    monkeypatch.setattr(api_server, "_get_tts_engine", lambda cfg: pytest.fail("Kokoro must not load"))
    cfg = _cfg()
    cfg.tts = SimpleNamespace(xtts=SimpleNamespace(enabled=True, speaker=""))
    with _client(cfg) as client:
        resp = client.post(
            "/v1/pawn/edge/warm", json={"parts": ["tts"], "voice": "xtts:@Ana Florence"}, headers=AUTH
        )
        assert resp.status_code == 200
        deadline = time.monotonic() + 3
        while not spoken and time.monotonic() < deadline:
            time.sleep(0.02)
    assert spoken and spoken[0]["voice"] == "xtts:@Ana Florence"
    assert spoken[0]["lang"] == "it"
