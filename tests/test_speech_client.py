"""Speech on sallama (pawn_core/speech_client.py): engines switch to it
when models.speech_server is set and load no model themselves."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from pawn_core import speech_client

VERBOSE = {
    "text": "hello world",
    "duration": 1.5,
    "segments": [{"id": 0, "start": 0.1, "end": 1.0, "text": " hello world"}],
    "words": [{"word": "hello", "start": 0.1, "end": 0.5}, {"word": "world", "start": 0.6, "end": 1.0}],
    "chars": [{"char": ["h"], "start": 0.1, "end": 0.12}],
}


@pytest.fixture
def server(monkeypatch):
    """A fake sallama: records requests, answers like the real one."""
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path = request.url.path
        if path == "/v1/audio/transcriptions":
            return httpx.Response(200, json=VERBOSE)
        if path == "/v1/audio/speech":
            return httpx.Response(200, content=b"RIFF....WAVE")
        if path == "/v1/audio/diarize":
            return httpx.Response(
                200,
                json={
                    "model": "diarize/nemotron-3:latest",
                    "source_model": "nvidia/diar_sortformer_4spk-v1",
                    "turns": [{"speaker": "SPEAKER_00", "start": 0, "end": 1.5}],
                },
            )
        if path == "/v1/audio/voiceprints":
            n = len(request.url.params["lengths"].split(","))
            return httpx.Response(200, json={"dim": 3, "embeddings": [[1.0, 0.0, 0.0]] * n})
        return httpx.Response(404, json={"error": {"message": "nope"}})

    transport = httpx.MockTransport(handler)
    real_post = httpx.post

    def post(url, **kwargs):
        with httpx.Client(transport=transport) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv(speech_client.ENV, "http://sallm.test:11434/")
    yield calls
    assert real_post is not None


def test_disabled_without_setting(monkeypatch):
    monkeypatch.delenv(speech_client.ENV, raising=False)
    assert not speech_client.enabled() and speech_client.server_url() is None


def test_config_sets_the_server(monkeypatch):
    from pawn_core.config import ModelsConfig

    monkeypatch.setenv(speech_client.ENV, "")  # restored (unset) after the test
    ModelsConfig(speech_server="http://127.0.0.1:11434")
    assert speech_client.server_url() == "http://127.0.0.1:11434"


def test_transcribe_file_maps_to_parakeet_schema(server, tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    r = speech_client.transcribe_file(str(audio), "nvidia/parakeet-tdt-0.6b-v3", language="it")
    assert r["text"] == "hello world"
    assert r["segment_timestamps"] == [{"segment": "hello world", "start": 0.1, "end": 1.0}]
    assert r["word_timestamps"][0]["word"] == "hello" and r["char_timestamps"][0]["char"] == ["h"]
    req = server[-1]
    assert str(req.url) == "http://sallm.test:11434/v1/audio/transcriptions"
    body = req.content.decode(errors="replace")
    assert "nvidia/parakeet-tdt-0.6b-v3" in body and "verbose_json" in body and "char" in body
    assert req.headers["X-Sallama-Client"] == "pawn"


def test_nemo_engine_uses_server(server, tmp_path):
    import soundfile as sf

    from pawn_core.transcription import TranscriptionEngine

    audio = tmp_path / "a.wav"
    sf.write(audio, np.zeros(16000, dtype="float32"), 16000)
    eng = TranscriptionEngine(device="cuda", backend="nemo")
    [r] = eng.transcribe([str(audio)], include_timestamps=True)
    assert r["text"] == "hello world" and eng.device == "sallama"
    assert r["word_timestamps"][1]["end"] == 1.0


def test_whisper_engine_uses_server(server, tmp_path):
    import soundfile as sf

    from pawn_core.transcription import TranscriptionEngine

    audio = tmp_path / "a.wav"
    sf.write(audio, np.zeros(16000, dtype="float32"), 16000)
    eng = TranscriptionEngine(device="cpu", backend="whisper", language="it")
    [r] = eng.transcribe([str(audio)])
    assert r["text"] == "hello world" and r["char_timestamps"] == []
    body = server[-1].content.decode(errors="replace")
    assert "large-v3" in body and 'name="language"' in body


def test_tts_engine_uses_server(server):
    from pawn_core.tts import TTSEngine

    eng = TTSEngine(device="cuda", language_id="it", voice="if_sara")
    assert eng.synthesize("Ciao", speed=1.2) == b"RIFF....WAVE"
    body = json.loads(server[-1].content)
    assert body == {"model": "tts/kokoro", "input": "Ciao", "voice": "if_sara", "speed": 1.2,
                    "response_format": "wav", "language": "it"}
    assert eng._pipelines == {}  # nothing loaded here


def test_diarization_backend_and_voiceprints(server):
    import torch

    backend = speech_client.RemoteDiarizationBackend("nvidia/Nemotron-3-Diarization")
    turns = backend.diarize_file({"waveform": torch.zeros(1, 16000), "sample_rate": 16000})
    assert turns == [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.5}]

    ex = speech_client.RemoteEmbeddingExtractor("nvidia/speakerverification_en_titanet_large")
    vec = ex.extract(torch.zeros(2, 800), 16000)  # stereo is mixed to mono
    assert vec.dtype == np.float32 and vec.tolist() == [1.0, 0.0, 0.0] and ex.dim == 3
    req = server[-1]
    assert req.url.params["lengths"] == "800" and len(req.content) == 800 * 4
    many = ex.extract_many([np.zeros(10), np.zeros(20)], 16000)
    assert len(many) == 2 and server[-1].url.params["lengths"] == "10,20"


def test_diarization_engine_loads_nothing(server):
    from pawn_diarize.core.diarization import DiarizationEngine

    eng = DiarizationEngine(device="cpu", diarization_backend="nemotron",
                            diarization_model="nvidia/Nemotron-3-Diarization")
    eng._initialize_models()
    assert isinstance(eng._backend, speech_client.RemoteDiarizationBackend)
    assert eng._backend.model_id == "nvidia/Nemotron-3-Diarization"
    assert isinstance(eng._extractor, speech_client.RemoteEmbeddingExtractor)


def test_server_errors_are_reported(server):
    with pytest.raises(speech_client.SpeechServerError, match="nope"):
        speech_client._post("/v1/other")


def test_command_asr_goes_to_sallm_server(server, monkeypatch):
    """Edge command ASR: no faster-whisper loads here; prompt and languages travel."""
    from pawn_server.core import edge_api

    def no_local(*_a, **_k):
        raise AssertionError("loaded a local model")

    asr = edge_api.EdgeASR(loader=no_local)
    out = asr.transcribe(
        None, "small", np.zeros(16000, dtype=np.float32), languages=("it", "en"), prompts={"it": "luce"}
    )
    assert out == {"text": "hello world", "language": None, "language_prob": 0.0}
    req = server[-1]
    body = req.content.decode(errors="replace")
    assert 'name="model"\r\n\r\nstt/faster-whisper-small' in body
    assert 'name="languages"\r\n\r\nit,en' in body and '{"it": "luce"}' in body
    assert req.headers["X-Sallama-Priority"] == "interactive" and req.headers["X-Sallama-Device"] == "auto"
    assert asr.model(None, "small") is None and asr.loaded() == []  # warm: a request, no local model


def test_command_asr_shared_code():
    """pawn_core.command_asr: the decode both pawn-server and sallama's worker run."""
    from types import SimpleNamespace

    from pawn_core.command_asr import transcribe_command

    class Model:
        def __init__(self):
            self.kwargs = None

        def detect_language(self, audio, **_):
            return "pt", 0.5, [("pt", 0.5), ("it", 0.3), ("en", 0.1)]

        def transcribe(self, audio, **kwargs):
            self.kwargs = kwargs
            return [SimpleNamespace(text=" accendi ")], SimpleNamespace(language="it", language_probability=0.3)

    m = Model()
    out = transcribe_command(m, np.zeros(10), languages=("it", "en"), prompts={"it": "luce"})
    assert out == {"text": "accendi", "language": "it", "language_prob": 0.75}
    assert m.kwargs["language"] == "it" and m.kwargs["initial_prompt"] == "luce"


def test_xtts_narration_on_sallm_server(monkeypatch, tmp_path):
    """XTTS: one request per chunk; a cloned voice is uploaded once, on its first 404."""
    import io
    import wave

    from types import SimpleNamespace

    from pawn_core import tts_engines as te

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000), w.writeframes(b"\0\0" * 240)
    stored: dict[str, int] = {}
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/v1/audio/voices":
            name = request.content.split(b'name="name"\r\n\r\n')[1].split(b"\r\n")[0].decode()
            stored[name] = request.content.count(b'name="files"')
            return httpx.Response(200, json={"name": name})
        voice = json.loads(request.content)["voice"]
        if not voice.startswith("@") and voice not in stored:
            return httpx.Response(404, json={"error": {"message": f"unknown voice {voice!r}"}})
        return httpx.Response(200, content=buf.getvalue(), headers={"X-Sallama-Device": "CUDA1"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Client(transport=transport).post(url, **kw))
    monkeypatch.setenv(speech_client.ENV, "http://sallm.test")
    cfg = SimpleNamespace(tts=SimpleNamespace(xtts=SimpleNamespace(enabled=True)))
    worker = te.worker_for(cfg, "xtts")
    assert isinstance(worker, speech_client.RemoteXTTS)

    voice = tmp_path / "davide"
    voice.mkdir()
    (voice / "sample.wav").write_bytes(b"RIFF-one")
    seen, loaded = [], []
    out = worker.run(["Ciao.", "Come stai?"], lang="it", speaker_wav=[str(voice / "sample.wav")],
                     progress=lambda n, t: seen.append((n, t)), on_loaded=loaded.append)
    assert len(out.wavs) == 2 and out.sample_rate == 24000 and seen == [(1, 2), (2, 2)]
    assert loaded == [{"device": "CUDA1", "server": "sallama"}]
    (name, n), = stored.items()
    assert name.startswith("davide-") and n == 1
    assert [c.url.path for c in calls] == ["/v1/audio/speech", "/v1/audio/voices", "/v1/audio/speech",
                                           "/v1/audio/speech"]
    first = json.loads(calls[0].content)
    assert first["model"] == "tts/xtts-v2" and first["language"] == "it"
    # Built-in speaker: no upload. Re-recorded samples: a new name.
    worker.run(["Hi."], lang="en", speaker="Ana Florence")
    assert json.loads(calls[-1].content)["voice"] == "@Ana Florence"
    (voice / "sample.wav").write_bytes(b"RIFF-two")
    assert speech_client.RemoteXTTS.voice_name("", [str(voice / "sample.wav")]) != name
    with pytest.raises(te.TTSWorkerError, match="xtts on sallama"):
        monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
            500, json={"error": {"message": "boom"}}, request=httpx.Request("POST", url)))
        worker.run(["x"], lang="en", speaker="Ana Florence")


def test_batch_work_on_cpu_edge_on_auto(server, tmp_path, monkeypatch):
    """Sessions, diarization and narration default to the CPU; the edge
    assistant's requests (inside interactive()) to auto. Both configurable."""
    from pawn_server.core import edge_api

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    speech_client.transcribe_file(str(audio), "nvidia/parakeet-tdt-0.6b-v3")
    assert server[-1].headers["X-Sallama-Device"] == "cpu"
    assert "X-Sallama-Priority" not in server[-1].headers
    speech_client.synthesize("A long chapter.", "af_heart")
    assert server[-1].headers["X-Sallama-Device"] == "cpu"

    with speech_client.interactive():
        speech_client.synthesize("Done.", "af_heart")
    assert server[-1].headers["X-Sallama-Device"] == "auto"
    assert server[-1].headers["X-Sallama-Priority"] == "interactive"
    assert speech_client.device() == "cpu"  # the scope ends with the block

    class Engine:  # parakeet as the edge ASR: the shared engine, sent as interactive
        def transcribe(self, paths, include_timestamps=False):
            speech_client.transcribe_file(paths[0], "nvidia/parakeet-tdt-0.6b-v3", timestamps=False)
            return [{"text": "hello world"}]

    edge_api.server_transcribe(Engine(), np.zeros(1600, dtype=np.float32))
    assert server[-1].headers["X-Sallama-Device"] == "auto"

    monkeypatch.setenv(speech_client.DEVICE_ENV, "gpu")
    monkeypatch.setenv(speech_client.INTERACTIVE_DEVICE_ENV, "CUDA0")
    speech_client.transcribe_file(str(audio), "nvidia/parakeet-tdt-0.6b-v3")
    assert server[-1].headers["X-Sallama-Device"] == "gpu"
    with speech_client.interactive():
        speech_client.synthesize("Done.", "af_heart")
    assert server[-1].headers["X-Sallama-Device"] == "CUDA0"


def test_speech_devices_in_settings_panel(monkeypatch):
    """The portal settings panel offers both devices, the CPU first, and
    ModelsConfig exports the defaults."""
    from pawn_core.config import ModelsConfig
    from pawn_server.core import settings_registry as reg

    for path in ("models.speech_device", "models.speech_device_interactive"):
        f = reg.BY_PATH[path]
        assert f.choices[0] == "cpu" and f.apply == "restart"
    assert reg.BY_PATH["models.speech_server"].apply == "restart"
    m = ModelsConfig()
    assert (m.speech_device, m.speech_device_interactive) == ("cpu", "auto")
    assert speech_client.device() == "cpu"
    with speech_client.interactive():
        assert speech_client.device() == "auto"


def test_diarize_config_reads_portal_speech_overrides(tmp_path, monkeypatch):
    """pawn-diarize honours the speech fields set in the portal (only those)."""
    import os

    from pawn_diarize.core.config import AppConfig

    cfg_file = tmp_path / "pawnai.yaml"
    cfg_file.write_text("agent:\n  sallm:\n    state_dir: state\nmodels:\n  speech_device: gpu\n")
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "settings.override.yaml").write_text(
        "models:\n  speech_server: http://sallm.test:11434\n  speech_device_interactive: CUDA0\n"
        "  transcription_model: not-this-one\n"
    )
    monkeypatch.chdir(tmp_path)
    for name in ("PAWN_AGENT__SALLM__STATE_DIR", speech_client.DEVICE_ENV, speech_client.INTERACTIVE_DEVICE_ENV):
        monkeypatch.delenv(name, raising=False)
    cfg = AppConfig(str(cfg_file))
    assert cfg.models.speech_server == "http://sallm.test:11434"
    assert (cfg.models.speech_device, cfg.models.speech_device_interactive) == ("gpu", "CUDA0")
    assert cfg.models.transcription_model != "not-this-one"
    assert speech_client.enabled() and os.environ[speech_client.INTERACTIVE_DEVICE_ENV] == "CUDA0"


def test_queue_diarizer_follows_configured_backend(server, monkeypatch):
    """The listener builds its engine from a device alone; it must not fall back to
    pyannote, which sallama does not serve."""
    from pawn_diarize.core import diarization
    from pawn_diarize.core.queue_listener import ModelCache

    monkeypatch.setattr(diarization, "DIARIZATION_BACKEND", "nemotron")
    monkeypatch.setattr(diarization, "DIARIZATION_MODEL", "nvidia/Nemotron-3-Diarization")
    eng = ModelCache().get_diarization_engine("cpu")
    eng._initialize_models()
    assert eng._backend.model_id == "nvidia/Nemotron-3-Diarization"
