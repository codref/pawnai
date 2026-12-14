"""Speech models served by sallama instead of loaded in this process.

When ``models.speech_server`` is set (e.g. ``http://127.0.0.1:11434``),
transcription, Kokoro TTS, diarization and voiceprints run in sallama's
speech workers, which use this project's own loading code
(``pawn_core.transcription``, ``pawn_core.tts``, ``pawn_diarize``). One
scheduler then sees all GPU memory, places the models and unloads them when
idle; nothing here loads a model or holds GPU memory.

The engines (:class:`~pawn_core.transcription.TranscriptionEngine`,
:class:`~pawn_core.tts.TTSEngine`, :class:`~pawn_diarize.core.diarization.
DiarizationEngine`) keep their interfaces and switch to the classes below.
Models are named by the ids already configured here (``nvidia/parakeet-tdt-
0.6b-v3``, ``large-v3``, ``nvidia/Nemotron-3-Diarization``, ...); sallama
maps them to its speech models (``sallama pull stt/parakeet-tdt-0.6b-v3``).

The edge command ASR (``pawn_server.core.edge_api``) uses
``stt/faster-whisper-{tiny,base,small,medium}`` there, and XTTS narrations
``tts/xtts-v2`` (:class:`RemoteXTTS`).

Where sallama runs a request (the ``X-Sallama-Device`` header: auto, cpu,
gpu, CUDA0, CUDA1) depends on who is waiting for it:

* batch work (session transcription, diarization, voiceprints, narration in
  Kokoro or XTTS): ``models.speech_device`` (env ``PAWN_MODELS__SPEECH_DEVICE``),
  default ``cpu``, so long audio never competes with the LLMs for GPU memory;
* the edge assistant (voice commands, its spoken replies through
  ``/v1/audio/speech``, parakeet as its ASR): ``models.speech_device_interactive``
  (env ``PAWN_MODELS__SPEECH_DEVICE_INTERACTIVE``), default ``auto``. Those
  calls run inside :func:`interactive`.
"""

from __future__ import annotations

import contextlib
import contextvars
import io
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

#: Set from ``models.speech_server`` by :class:`pawn_core.config.ModelsConfig`
#: (and read by pydantic from the environment under the same name).
ENV = "PAWN_MODELS__SPEECH_SERVER"
DEVICE_ENV = "PAWN_MODELS__SPEECH_DEVICE"
INTERACTIVE_DEVICE_ENV = "PAWN_MODELS__SPEECH_DEVICE_INTERACTIVE"
BATCH_DEVICE = "cpu"  # defaults when the environment says nothing
INTERACTIVE_DEVICE = "auto"
TIMEOUT_S = 3600.0  # a long recording can take minutes to transcribe or diarize
HEADERS = {"X-Sallama-Client": "pawn"}


class SpeechServerError(RuntimeError):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


def server_url() -> Optional[str]:
    """Base URL of sallama, or None to load models in-process."""
    url = (os.environ.get(ENV) or "").strip().rstrip("/")
    return url or None


def enabled() -> bool:
    return server_url() is not None


_interactive: contextvars.ContextVar[bool] = contextvars.ContextVar("speech_interactive", default=False)


@contextlib.contextmanager
def interactive() -> Any:
    """Requests sent inside run as someone waits for them (the edge assistant):
    on ``models.speech_device_interactive`` and at interactive priority."""
    token = _interactive.set(True)
    try:
        yield
    finally:
        _interactive.reset(token)


def device() -> str:
    """The device asked for the next request, by whether it is interactive."""
    if _interactive.get():
        return (os.environ.get(INTERACTIVE_DEVICE_ENV) or "").strip() or INTERACTIVE_DEVICE
    return (os.environ.get(DEVICE_ENV) or "").strip() or BATCH_DEVICE


def _post(path: str, **kwargs: Any) -> Any:
    import httpx  # noqa: PLC0415

    url = server_url()
    if url is None:
        raise SpeechServerError(f"{ENV} is not set")
    headers = {**HEADERS, **kwargs.pop("headers", {})}
    headers.setdefault("X-Sallama-Device", device())
    if _interactive.get():
        headers.setdefault("X-Sallama-Priority", "interactive")
    try:
        resp = httpx.post(url + path, headers=headers, timeout=TIMEOUT_S, **kwargs)
    except httpx.HTTPError as exc:
        raise SpeechServerError(f"sallama at {url} unreachable: {exc}") from exc
    if resp.status_code >= 400:
        try:
            err = resp.json().get("error")
            message = err.get("message") if isinstance(err, dict) else err
        except ValueError:
            message = resp.text
        raise SpeechServerError(f"sallama {path} failed ({resp.status_code}): {message}", resp.status_code)
    return resp


# ── speech-to-text ───────────────────────────────────────────────────────────


def transcribe_file(
    path: str, model: str, language: Optional[str] = None, timestamps: bool = True
) -> Dict[str, Any]:
    """One file -> parakeet's result schema (text, word/segment/char timestamps)."""
    data = {
        "model": model,
        "response_format": "verbose_json",
        "timestamp_granularities[]": ["word", "segment", "char"] if timestamps else ["segment"],
    }
    if language:
        data["language"] = language
    with open(path, "rb") as fh:
        resp = _post(
            "/v1/audio/transcriptions",
            files={"file": (Path(path).name, fh, "application/octet-stream")},
            data=data,
        )
    body = resp.json()
    result: Dict[str, Any] = {"text": body.get("text", "")}
    if timestamps:
        result["word_timestamps"] = body.get("words") or []
        result["segment_timestamps"] = [
            {"segment": s.get("text", "").strip(), "start": s["start"], "end": s["end"]}
            for s in body.get("segments") or []
        ]
        result["char_timestamps"] = body.get("chars") or []
    return result


class RemoteASRModel:
    """Stands in for a NeMo ASR model: ``transcribe(paths, timestamps=...)``
    returns objects with ``.text`` and ``.timestamp`` as NeMo's do."""

    def __init__(self, model: str) -> None:
        self.model = model

    def transcribe(self, paths: List[str], timestamps: bool = True, batch_size: int = 1, **_: Any) -> list:
        out = []
        for path in paths:
            r = transcribe_file(path, self.model, timestamps=timestamps)
            out.append(
                SimpleNamespace(
                    text=r["text"],
                    timestamp={
                        "word": r.get("word_timestamps", []),
                        "segment": r.get("segment_timestamps", []),
                        "char": r.get("char_timestamps", []),
                    },
                )
            )
        return out


# ── voice commands (edge ASR) ────────────────────────────────────────────────

COMMAND_MODEL = "stt/faster-whisper-{size}"


def _wav16k(audio: Any) -> bytes:
    """float32 mono 16 kHz samples -> 16-bit WAV bytes."""
    import wave  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def transcribe_command(
    size: str,
    audio: Any,
    *,
    language: str = "",
    prompt: str = "",
    languages: tuple = (),
    prompts: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """One voice command -> ``{text, language, language_prob}`` (as the local edge ASR)."""
    import json  # noqa: PLC0415

    data: Dict[str, Any] = {"model": COMMAND_MODEL.format(size=size), "response_format": "verbose_json"}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    if languages:
        data["languages"] = ",".join(languages)
    if prompts:
        data["prompts"] = json.dumps(prompts)
    with interactive():
        body = _post(
            "/v1/audio/transcriptions",
            files={"file": ("command.wav", _wav16k(audio), "audio/wav")},
            data=data,
        ).json()
    prob = body.get("language_probability")
    return {
        "text": str(body.get("text") or "").strip(),
        "language": body.get("language") or None,
        "language_prob": round(float(prob), 3) if prob is not None else 0.0,
    }


def warm_command(size: str) -> None:
    """Load the command model in sallama now (half a second of silence)."""
    import numpy as np  # noqa: PLC0415

    transcribe_command(size, np.zeros(8000, dtype=np.float32), language="en")


# ── text-to-speech ───────────────────────────────────────────────────────────


def synthesize(
    text: str,
    voice: str,
    speed: float = 1.0,
    language: Optional[str] = None,
    model: str = "tts/kokoro",
    secondary_language: Optional[str] = None,
    secondary_terms: Optional[Sequence[str]] = None,
    native_terms: Optional[Sequence[str]] = None,
) -> bytes:
    """WAV bytes (24 kHz mono) from the server's Kokoro (on the batch device
    unless called inside :func:`interactive`). ``secondary_language="en"``:
    English words in the text are said as English (pawn_core.tts_mix)."""
    body = {"model": model, "input": text, "voice": voice, "speed": speed, "response_format": "wav"}
    if language:
        body["language"] = language
    if secondary_language:
        body["secondary_language"] = secondary_language
        if secondary_terms:
            body["secondary_terms"] = list(secondary_terms)
        if native_terms:
            body["native_terms"] = list(native_terms)
    return _post("/v1/audio/speech", json=body).content


# ── diarization and voiceprints ──────────────────────────────────────────────


def _wav_bytes(waveform: Any, sample_rate: int) -> bytes:
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    data = waveform.detach().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    if data.ndim > 1:
        data = data.mean(axis=0)
    buf = io.BytesIO()
    sf.write(buf, data.astype("float32"), int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


class RemoteDiarizationBackend:
    """Same interface as ``pawn_diarize.core.diar_backends.DiarizationBackend``."""

    name = "sallama"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._pipeline = None  # code that looks for a raw pyannote pipeline finds none

    def diarize_file(self, audio: Union[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        if isinstance(audio, dict):
            name, content = "audio.wav", _wav_bytes(audio["waveform"], audio["sample_rate"])
        else:
            name, content = Path(audio).name, Path(audio).read_bytes()
        resp = _post(
            "/v1/audio/diarize",
            files={"file": (name, content, "application/octet-stream")},
            data={"model": self.model_id},
        )
        body = resp.json()
        if body.get("source_model") and body["source_model"] != self.model_id:
            logger.info("diarization by %s (%s)", body.get("model"), body["source_model"])
        return [
            {"speaker": str(t["speaker"]), "start": float(t["start"]), "end": float(t["end"])}
            for t in body.get("turns") or []
        ]


class RemoteEmbeddingExtractor:
    """Same interface as ``pawn_diarize.core.voice_embeddings.EmbeddingExtractor``."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._dim: Optional[int] = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            import numpy as np  # noqa: PLC0415

            probe = (np.random.default_rng(0).standard_normal(16000) * 0.05).astype("float32")
            self.extract_many([probe], 16000)
        return int(self._dim or 0)

    def extract_many(self, crops: List[Any], sample_rate: int) -> List[Any]:
        """L2-normalised embeddings for several mono crops in one request."""
        import numpy as np  # noqa: PLC0415

        arrays = []
        for crop in crops:
            data = crop.detach().cpu().numpy() if hasattr(crop, "detach") else np.asarray(crop)
            if data.ndim > 1:
                data = data.mean(axis=0)
            arrays.append(np.ascontiguousarray(data, dtype="<f4"))
        lengths = ",".join(str(len(a)) for a in arrays)
        resp = _post(
            "/v1/audio/voiceprints",
            params={"model": self.model_id, "sample_rate": str(int(sample_rate)), "lengths": lengths},
            content=b"".join(a.tobytes() for a in arrays),
            headers={"Content-Type": "application/octet-stream"},
        )
        body = resp.json()
        self._dim = int(body.get("dim") or 0) or self._dim
        return [np.asarray(e, dtype=np.float32) for e in body.get("embeddings") or []]

    def extract(self, waveform: Any, sample_rate: int) -> Any:
        return self.extract_many([waveform], sample_rate)[0]


# ── XTTS narrations ──────────────────────────────────────────────────────────

XTTS_MODEL = "tts/xtts-v2"


class RemoteXTTS:
    """Stands in for :class:`pawn_core.tts_engines.SubprocessTTS` ("xtts"):
    same ``run`` and result, one request per chunk to sallama's
    ``tts/xtts-v2``. A cloned voice is uploaded once under its name plus a
    hash of its samples, so a re-recorded voice gets a new copy there."""

    engine = "xtts"

    def __init__(self, model: str = XTTS_MODEL) -> None:
        self.model = model

    @staticmethod
    def voice_name(speaker: str, speaker_wav: Optional[List[str]]) -> str:
        import hashlib  # noqa: PLC0415
        import re  # noqa: PLC0415

        if not speaker_wav:
            return "@" + (speaker or "Ana Florence")
        digest = hashlib.sha256()
        for path in speaker_wav:
            digest.update(Path(path).read_bytes())
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(speaker_wav[0]).parent.name).strip("._-") or "voice"
        return f"{base[:40]}-{digest.hexdigest()[:10]}"

    def upload(self, name: str, speaker_wav: List[str]) -> None:
        files = [("files", (Path(p).name, Path(p).read_bytes(), "audio/wav")) for p in speaker_wav]
        _post("/v1/audio/voices", data={"name": name}, files=files)

    def run(
        self,
        chunks: List[str],
        *,
        lang: str,
        speaker: str = "",
        speaker_wav: Optional[List[str]] = None,
        progress: Any = None,
        on_loaded: Any = None,
    ) -> Any:
        import wave  # noqa: PLC0415

        from pawn_core.tts_engines import TTSWorkerError, WorkerResult  # noqa: PLC0415

        wavs = [p for p in speaker_wav or [] if p]
        try:
            voice = self.voice_name(speaker, wavs)
            out: List[bytes] = []
            for i, text in enumerate(chunks):
                body = {"model": self.model, "input": text, "voice": voice, "language": lang,
                        "response_format": "wav"}
                try:
                    resp = _post("/v1/audio/speech", json=body)
                except SpeechServerError as exc:
                    if exc.status != 404 or not wavs:
                        raise
                    self.upload(voice, wavs)  # first use of this voice (or of these samples)
                    resp = _post("/v1/audio/speech", json=body)
                if i == 0 and on_loaded:
                    on_loaded({"device": (resp.headers.get("X-Sallama-Device") or resp.headers.get("X-Sallm-Device") or ""), "server": "sallama"})
                out.append(resp.content)
                if progress:
                    progress(i + 1, len(chunks))
        except (SpeechServerError, OSError) as exc:
            raise TTSWorkerError(f"xtts on sallama: {exc}") from exc
        rate = 24000
        if out:
            with wave.open(io.BytesIO(out[0]), "rb") as w:
                rate = w.getframerate()
        return WorkerResult(wavs=out, sample_rate=rate, info={"server": "sallama"})
