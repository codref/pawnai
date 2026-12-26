"""Edge API (``/v1/pawn/edge``) — stateless model calls for desktop assistants.

pawn-assistant asks these first and only loads its own local models (llama.cpp
intent model, faster-whisper) when the server can't answer. No agent, no
memory, no tools: one request, one model call. See docs/EDGE_PROTOCOL.md.

* ``POST /intent``  ``{system, text, schema, model?}`` → ``{content, model, ms}``
* ``POST /phrase``  ``{messages, temperature?, top_p?, max_tokens?, stop?, model?}``
  → SSE ``delta {text}`` … ``done {model, ms}`` | ``error {message}``
* ``POST /asr``     multipart ``file`` (WAV), ``language?``, ``prompt?``, ``model?``,
  ``languages?`` (comma list), ``prompts?`` (JSON per language)
  → ``{text, ms, model, language, language_prob}``
* ``GET /asr/models`` → ``{default, models: [{id, label, detects_language, server_engine}]}``
* ``POST /decide``  ``{state, question, options: {id: description}, model?}``
  → ``{choice, probabilities, model, ms}`` (an Ollama decision model)
* ``POST /warm``    ``{parts: [llm, tts, asr], models?, asr_model?}`` → ``{ok, parts}`` (returns at once)

Speech stays on ``POST /v1/audio/speech`` (Kokoro, ``response_format=pcm``).
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import math
import threading
import time
import wave
from collections.abc import AsyncIterator, Callable
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

PREFIX = "/v1/pawn/edge"
ASR_SIZES = ("tiny", "base", "small", "medium")
# The server-wide transcription engine (Parakeet by default) instead of an edge
# Whisper: no language token, so mixed Italian/English stays as spoken.
ASR_SERVER = "parakeet"
ASR_MODELS = ASR_SIZES + (ASR_SERVER,)
WARM_PARTS = ("llm", "tts", "asr")
_SESSION = "pawn-edge"


# ──────────────────────────────────────────────────────────────────────────────
# Requests
# ──────────────────────────────────────────────────────────────────────────────


class IntentRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    system: str
    text: str
    json_schema: dict[str, Any] = Field(default_factory=dict, alias="schema")
    model: Optional[str] = None


class PhraseMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str


class PhraseRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messages: list[PhraseMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[list[str]] = None
    model: Optional[str] = None


class DecideRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: str
    question: str
    # Option id → description, in the order they are offered.
    options: dict[str, str]
    model: Optional[str] = None


class WarmRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    parts: list[str] = Field(default_factory=list)
    # Catalog ids the client will call (its intent and phrase picks). Empty →
    # the server's own intent model. Unknown ids are skipped.
    models: list[str] = Field(default_factory=list)
    # Whisper size or ``parakeet`` for ``asr``; empty → edge.asr_model.
    asr_model: Optional[str] = None
    # The voice replies will use; an ``xtts:`` voice warms XTTS-v2 in sallama
    # instead of Kokoro. Empty → models.tts_voice.
    voice: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Model choice
# ──────────────────────────────────────────────────────────────────────────────


def _edge(cfg: Any) -> Any:
    from pawn_agent.utils.config import EdgeConfig  # noqa: PLC0415

    return getattr(cfg, "edge", None) or EdgeConfig()


def resolve_model(cfg: Any, requested: Optional[str], role: str) -> str:
    """Catalog id for one call: request → ``edge.<role>_model`` → voice → background.

    An unknown requested id is a 422 listing the valid ids, so a typo in the
    assistant's config shows up instead of silently using another model. The
    request is ignored (not rejected) when ``devices.allow_device_model`` is off.
    """
    from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
        catalog_entries,
        catalog_model_or_none,
        get_background_model,
        is_catalog_id,
    )

    text = (requested or "").strip()
    devices = getattr(cfg, "devices", None)
    if text:
        if not is_catalog_id(cfg, text):
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"unknown model {text!r}",
                    "models": [entry.id for entry in catalog_entries(cfg)],
                },
            )
        if bool(getattr(devices, "allow_device_model", True)):
            return text
    edge = _edge(cfg)
    chain = [getattr(edge, f"{role}_model", None)]
    if role == "phrase":
        chain.append(edge.intent_model)
    chain.append(getattr(devices, "voice_model", None))
    for candidate in chain:
        picked = catalog_model_or_none(cfg, candidate)
        if picked:
            return picked
    return get_background_model(cfg) or ""


def _selection(cfg: Any, model_id: str) -> Any:
    """``ModelSelection`` for *model_id* on a copy (process selection untouched)."""
    from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
        active_selection,
        apply_model_selection,
    )

    local = copy.copy(cfg)
    return apply_model_selection(local, model_id) if model_id else active_selection(local)


def _reasoning_off(selection: Any) -> Any:
    """``think`` value that turns the reasoning trace off, or None to leave it.

    Edge calls have tiny budgets (an intent JSON, one spoken sentence): a model
    that reasons by default spends all of ``max_tokens`` on the trace and
    returns no text. Ollama gets ``think: false`` (on ``/api/chat``, the only
    Ollama route that honours it); OpenRouter gets ``reasoning.effort: none``,
    or ``low`` for models that refuse to switch it off (GLM).
    """
    from pawn_agent.utils.model_catalog import (  # noqa: PLC0415
        _is_openrouter,
        reasoning_mandatory,
    )

    model = str(selection.litellm_model or "")
    if model.startswith(("ollama/", "ollama_chat/")):
        return False
    if _is_openrouter(selection.api_base):
        return "low" if reasoning_mandatory(model or selection.catalog_id) else False
    return None


def _native_ollama(selection: Any) -> tuple[str, Any]:
    """``(litellm model, api_base)``, with ``ollama@…`` entries on Ollama's native API.

    Catalog entries point at Ollama's OpenAI-compatible ``/v1`` endpoint and
    become ``openai/<model>``, where ``think`` is not honoured: a reasoning
    model (gemma4, qwen3.x) then spends the whole intent budget thinking and
    the call returns empty content. ``ollama/<model>`` on the bare host takes
    the ``/api/chat`` path, where ``think: false`` works.
    """
    model = str(selection.litellm_model or "")
    api_base = selection.api_base
    provider = str(getattr(selection, "provider", "") or "").lower()
    if provider not in {"ollama", "sallama"} or not model.startswith("openai/"):
        return model, api_base
    base = str(api_base or "").rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return "ollama/" + model[len("openai/") :], base or None


def _call_kwargs(selection: Any) -> dict[str, Any]:
    from pawn_agent.utils.model_catalog import completion_headers  # noqa: PLC0415

    model, api_base = _native_ollama(selection)
    kwargs: dict[str, Any] = {"model": model, "api_base": api_base}
    if selection.api_key:
        kwargs["api_key"] = selection.api_key
    headers = completion_headers(selection, _SESSION)
    if headers:
        kwargs["extra_headers"] = headers
    think = False if model.startswith("ollama/") else _reasoning_off(selection)
    if think is not None:
        kwargs["think"] = think
    return kwargs


def _label(selection: Any, model_id: str) -> str:
    return model_id or str(getattr(selection, "catalog_id", "") or "")


# ──────────────────────────────────────────────────────────────────────────────
# LLM calls (module-level so tests can monkeypatch them)
# ──────────────────────────────────────────────────────────────────────────────


def complete(**kwargs: Any) -> dict[str, Any]:
    from sallm.llm import complete as _complete  # noqa: PLC0415

    return _complete(**kwargs)


async def acompletion(**kwargs: Any) -> Any:
    import litellm  # noqa: PLC0415
    from sallm.llm import _ollama_chat_model, prepare_completion_kwargs  # noqa: PLC0415

    model = kwargs.pop("model")
    if "think" in kwargs:
        model = _ollama_chat_model(model)  # what sallm.llm.complete does too
    return await litellm.acompletion(model=model, **prepare_completion_kwargs(model, kwargs))


def _record_stream(selection: Any, usage: Any, started: float, *, ok: bool) -> None:
    """Streamed calls bypass ``sallm.llm.complete``: put them in the usage ledger here."""
    from pawn_agent.core.usage import record_llm, usage_scope  # noqa: PLC0415

    with usage_scope(source="edge", model=getattr(selection, "catalog_id", None)):
        record_llm(
            model=getattr(selection, "litellm_model", "") or "",
            api_base=getattr(selection, "api_base", None),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            ok=ok,
            error_kind=None if ok else "EmptyReply",
            purpose="edge.phrase",
        )


def _schema_rejected(exc: Exception) -> bool:
    text = str(exc).lower()
    return "response_format" in text or "json_schema" in text


def run_intent(cfg: Any, body: IntentRequest, model_id: str) -> dict[str, Any]:
    from pawn_server.core.background_llm import parse_json_object  # noqa: PLC0415

    selection = _selection(cfg, model_id)
    messages = [
        {"role": "system", "content": body.system},
        {"role": "user", "content": body.text.strip()[:500]},
    ]
    kwargs = _call_kwargs(selection)
    kwargs.update(temperature=0, max_tokens=int(_edge(cfg).intent_max_tokens))
    started = time.perf_counter()
    if body.json_schema:
        fmt = {
            "type": "json_schema",
            "json_schema": {"name": "intent", "schema": body.json_schema, "strict": False},
        }
        try:
            result = complete(messages=messages, response_format=fmt, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if not _schema_rejected(exc):
                raise
            logger.info("edge intent: %s refused json_schema, retrying plain", selection.catalog_id)
            result = complete(messages=messages, **kwargs)
    else:
        result = complete(messages=messages, **kwargs)
    raw = str(result.get("content") or "")
    parsed = parse_json_object(raw)
    return {
        "content": parsed if parsed else raw,
        "model": _label(selection, model_id),
        "ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Decide: a choice from an Ollama decision model (kev, autotrust-jev, nimble, …)
# ──────────────────────────────────────────────────────────────────────────────


def ollama_systemone(base: str, body: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    """``POST {base}/v1/systemone`` (Ollama 0.35+); module-level so tests can replace it."""
    import httpx  # noqa: PLC0415

    response = httpx.post(base.rstrip("/") + "/v1/systemone", json=body, timeout=timeout)
    if response.status_code >= 400:
        try:
            detail = response.json().get("error") or response.text
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Ollama HTTP {response.status_code}: {str(detail)[:300]}")
    return response.json()


def decide_choice(
    read: Callable[[list[str]], dict[str, float]], ids: list[str], limit: int
) -> dict[str, float]:
    """Probabilities for every option; more than ``limit`` are read in groups, then a final.

    Each group's leaders go to a final round (at most ``limit`` in all). The
    finalists share the probability mass their groups gave them, split by the
    final; the others keep their group's share. Sums to 1.
    """
    if len(ids) <= limit:
        return read(ids)
    groups = math.ceil(len(ids) / limit)
    bounds = [(g * len(ids) // groups, (g + 1) * len(ids) // groups) for g in range(groups)]
    keep = max(1, limit // groups)
    inside: dict[str, float] = {}
    finalists: list[str] = []
    for start, end in bounds:
        part = ids[start:end]
        probs = read(part)
        inside.update({k: float(probs.get(k, 0.0)) for k in part})
        leaders = set(sorted(part, key=lambda k: -inside[k])[:keep])
        finalists += [k for k in part if k in leaders]
    final = read(finalists)
    mass = sum(inside[k] for k in finalists) / groups
    out = {k: inside[k] / groups for k in ids}
    for k in finalists:
        out[k] = mass * float(final.get(k, 0.0))
    total = sum(out.values()) or 1.0
    return {k: p / total for k, p in out.items()}


def run_decide(cfg: Any, body: DecideRequest, model_id: str) -> dict[str, Any]:
    selection = _selection(cfg, model_id)
    model, base = _native_ollama(selection)
    if not model.startswith("ollama/") or not base:
        raise HTTPException(
            status_code=422,
            detail=f"{model_id!r} is not an Ollama model: decide uses Ollama's /v1/systemone",
        )
    edge = _edge(cfg)
    name, state = model[len("ollama/") :], body.state.strip()[:500]

    def read(ids: list[str]) -> dict[str, float]:
        question = {
            "type": "choice",
            "instructions": body.question,
            "criteria": {k: body.options[k] or None for k in ids},
        }
        reply = ollama_systemone(
            base, {"model": name, "state": state, "questions": {"q": question}}
        )
        probs = ((reply.get("answers") or {}).get("q") or {}).get("probabilities")
        if not isinstance(probs, dict):
            raise ValueError(f"no probabilities in reply: {json.dumps(reply)[:200]}")
        return {k: float(v) for k, v in probs.items()}

    started = time.perf_counter()
    probs = decide_choice(read, list(body.options), max(2, int(edge.decide_max_options)))
    return {
        "choice": max(body.options, key=lambda k: probs.get(k, 0.0)),
        "probabilities": {k: round(p, 4) for k, p in probs.items()},
        "model": _label(selection, model_id),
        "ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _delta_text(chunk: Any) -> str:
    try:
        choice = chunk.choices[0]
    except (AttributeError, IndexError, TypeError):
        return ""
    delta = getattr(choice, "delta", None)
    text = getattr(delta, "content", None) if delta is not None else None
    return text if isinstance(text, str) else ""


async def stream_phrase(cfg: Any, body: PhraseRequest, model_id: str) -> AsyncIterator[str]:
    started = time.perf_counter()
    try:
        selection = _selection(cfg, model_id)
        kwargs = _call_kwargs(selection)
        for key in ("temperature", "top_p", "max_tokens", "stop"):
            value = getattr(body, key)
            if value is not None:
                kwargs[key] = value
        messages = [m.model_dump() for m in body.messages]
        stream = await acompletion(messages=messages, stream=True, **kwargs)
        produced = False
        usage: Any = None
        async for chunk in stream:
            usage = getattr(chunk, "usage", None) or usage
            text = _delta_text(chunk)
            if text:
                produced = True
                yield _sse("delta", {"text": text})
        _record_stream(selection, usage, started, ok=produced)
        if not produced:
            # Usually a reasoning trace that ate max_tokens. An error (not an
            # empty ``done``) lets the client fall back to its local model.
            yield _sse("error", {"message": f"{_label(selection, model_id)} returned no text"})
            return
    except Exception as exc:  # noqa: BLE001
        logger.warning("edge phrase failed: %s", exc)
        yield _sse("error", {"message": str(exc) or exc.__class__.__name__})
        return
    yield _sse(
        "done",
        {
            "model": _label(selection, model_id),
            "ms": round((time.perf_counter() - started) * 1000.0, 1),
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Command ASR: small faster-whisper models, separate from the server-wide engine.
# With models.speech_server set they run in sallama (stt/faster-whisper-*).
# ──────────────────────────────────────────────────────────────────────────────


def load_whisper(size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel  # noqa: PLC0415

    logger.info("edge ASR: loading faster-whisper %s (%s, %s)", size, device, compute_type)
    return WhisperModel(size, device=device, compute_type=compute_type)


class EdgeASR:
    """One cached faster-whisper model per size, unloaded after idling."""

    def __init__(self, loader: Callable[[str, str, str], Any] = load_whisper) -> None:
        self._loader = loader
        self._models: dict[str, Any] = {}
        self._used: dict[str, float] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._timers: dict[str, threading.Timer] = {}

    def loaded(self) -> list[str]:
        return sorted(self._models)

    def _lock(self, size: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(size, threading.Lock())

    def model(self, cfg: Any, size: str) -> Any:
        from pawn_core import speech_client  # noqa: PLC0415

        if speech_client.enabled():  # warm sallama's worker; nothing loads here
            speech_client.warm_command(size)
            return None
        edge = _edge(cfg)
        with self._lock(size):
            model = self._models.get(size)
            if model is None:
                model = self._loader(size, edge.asr_device, edge.asr_compute_type)
                self._models[size] = model
            self._used[size] = time.monotonic()
        self._schedule_unload(size, float(edge.asr_idle_minutes) * 60.0)
        return model

    def _schedule_unload(self, size: str, idle_s: float) -> None:
        if idle_s <= 0:
            return
        with self._guard:
            old = self._timers.pop(size, None)
            if old is not None:
                old.cancel()
            timer = threading.Timer(idle_s, self._maybe_unload, args=(size, idle_s))
            timer.daemon = True
            self._timers[size] = timer
            timer.start()

    def _maybe_unload(self, size: str, idle_s: float) -> None:
        with self._lock(size):
            if time.monotonic() - self._used.get(size, 0.0) < idle_s - 0.5:
                return
            if self._models.pop(size, None) is not None:
                logger.info("edge ASR: unloaded idle faster-whisper %s", size)

    def unload_all(self) -> None:
        with self._guard:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
        self._models.clear()

    def transcribe(
        self,
        cfg: Any,
        size: str,
        audio: Any,
        *,
        language: str = "",
        prompt: str = "",
        languages: tuple[str, ...] = (),
        prompts: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """``{text, language, language_prob}``.

        ``language`` forces the decode language. Otherwise ``languages`` (two or
        more) restricts Whisper's language ID to that set — a short Italian
        command must not come out as Portuguese — and the winner is decoded with
        ``prompts[winner]``. With neither, Whisper detects freely.
        """
        from pawn_core import speech_client  # noqa: PLC0415
        from pawn_core.command_asr import transcribe_command  # noqa: PLC0415

        if speech_client.enabled():  # the model runs in sallama
            return speech_client.transcribe_command(
                size, audio, language=language, prompt=prompt, languages=languages, prompts=prompts
            )
        model = self.model(cfg, size)
        with self._lock(size):
            return transcribe_command(
                model, audio, language=language, prompt=prompt, languages=languages, prompts=prompts
            )


def _pick_language(model: Any, audio: Any, languages: tuple[str, ...]) -> tuple[str, float]:
    """Kept for callers of the old name; see :func:`pawn_core.command_asr.pick_language`."""
    from pawn_core.command_asr import pick_language  # noqa: PLC0415

    return pick_language(model, audio, languages)


def parse_languages(raw: str) -> tuple[str, ...]:
    """``"it, EN,fr_FR"`` → ``("it", "en", "fr")`` (order kept, duplicates dropped)."""
    codes = (c.strip().lower().replace("-", "_").split("_")[0] for c in (raw or "").split(","))
    return tuple(dict.fromkeys(c for c in codes if c))


def parse_prompts(raw: str) -> dict[str, str]:
    if not (raw or "").strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422, detail=f"prompts must be a JSON object: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=422, detail="prompts must be a JSON object")
    return {str(k).strip().lower(): str(v or "") for k, v in data.items()}


_asr = EdgeASR()
# NeMo models are not safe to call from several threads at once.
_server_asr_lock = threading.Lock()


def server_transcribe(
    engine: Any, audio: Any, *, language: str = "", languages: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Decode with the shared ``TranscriptionEngine`` (Parakeet or large-v3).

    It takes no prompt and reports no language: with ``language`` (or a single
    entry in ``languages``) that one is echoed with probability 1.0, otherwise
    ``language`` is ``null`` and the assistant tells the languages apart by the
    words.
    """
    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="edge-asr-")
    try:
        with os.fdopen(fd, "wb") as fh, wave.open(fh, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(pcm.tobytes())
        from pawn_core import speech_client  # noqa: PLC0415

        with _server_asr_lock, speech_client.interactive():
            results = engine.transcribe([path], include_timestamps=False)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    text = str((results[0] if results else {}).get("text") or "").strip()
    if not language and len(languages) == 1:
        language = languages[0]
    return {"text": text, "language": language or None, "language_prob": 1.0 if language else 0.0}


def server_asr_label(engine: Any) -> str:
    if getattr(engine, "backend", "") == "whisper":
        return f"faster-whisper/{getattr(engine, 'whisper_model_name', 'large-v3')}"
    return str(getattr(engine, "model_name", "") or ASR_SERVER)


def warm_server_asr(engine: Any) -> None:
    """Load the shared engine's model without decoding anything."""
    if getattr(engine, "backend", "") == "whisper":
        engine._initialize_whisper_model()
    else:
        engine._initialize_model()


def resolve_asr_size(cfg: Any, requested: Optional[str]) -> str:
    text = (requested or "").strip().lower()
    if text:
        if text not in ASR_MODELS:
            raise HTTPException(
                status_code=422,
                detail={"message": f"unknown ASR model {text!r}", "models": list(ASR_MODELS)},
            )
        return text
    size = str(_edge(cfg).asr_model or "small").strip().lower()
    return size if size in ASR_MODELS else "small"


def asr_catalog(cfg: Any, engine: Any = None) -> dict[str, Any]:
    """What ``POST /asr`` accepts as ``model``, with labels, for client pickers.

    ``parakeet`` is listed only when the server has a transcription engine
    (``engine`` not ``None``); its label is that engine's real model id.
    """
    models: list[dict[str, Any]] = [
        {
            "id": size,
            "label": f"faster-whisper/{size}",
            "detects_language": True,
            "server_engine": False,
        }
        for size in ASR_SIZES
    ]
    if engine is not None:
        models.append(
            {
                "id": ASR_SERVER,
                "label": server_asr_label(engine),
                "detects_language": False,
                "server_engine": True,
            }
        )
    return {"default": resolve_asr_size(cfg, None), "models": models}


def decode_wav(data: bytes) -> Any:
    """16-bit PCM WAV → float32 mono at 16 kHz (what faster-whisper expects)."""
    import numpy as np  # noqa: PLC0415

    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise HTTPException(status_code=422, detail=f"bad WAV: {exc}") from exc
    if width != 2:
        raise HTTPException(status_code=422, detail="WAV must be 16-bit PCM")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and audio.size:
        n = int(round(audio.size * 16000 / rate))
        audio = np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio).astype(
            np.float32
        )
    return audio


# ──────────────────────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────────────────────


def build_router(
    get_cfg: Callable[..., Any],
    require_token: Callable[..., Any],
    get_tts_engine: Optional[Callable[[Any], Any]] = None,
    get_transcription_engine: Optional[Callable[[Any], Any]] = None,
) -> APIRouter:
    router = APIRouter(prefix=PREFIX, tags=["edge"], dependencies=[Depends(require_token)])
    warming: set[str] = set()
    tasks: set[asyncio.Task] = set()

    @router.post("/intent")
    async def edge_intent(body: IntentRequest, cfg: Any = Depends(get_cfg)) -> dict:
        model_id = resolve_model(cfg, body.model, "intent")
        try:
            return await asyncio.to_thread(run_intent, cfg, body, model_id)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("edge intent failed: %s", exc)
            raise HTTPException(status_code=502, detail=f"intent model failed: {exc}") from exc

    @router.post("/decide")
    async def edge_decide(body: DecideRequest, cfg: Any = Depends(get_cfg)) -> dict:
        if len(body.options) < 2 or any(not k.strip() for k in body.options):
            raise HTTPException(status_code=422, detail="options: 2 or more named ones")
        requested = (body.model or "").strip() or _edge(cfg).decide_model
        if not requested:
            raise HTTPException(
                status_code=422, detail="no decide model: set edge.decide_model or pass model"
            )
        model_id = resolve_model(cfg, requested, "decide")
        try:
            return await asyncio.to_thread(run_decide, cfg, body, model_id)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("edge decide failed: %s", exc)
            raise HTTPException(status_code=502, detail=f"decide model failed: {exc}") from exc

    @router.post("/phrase")
    async def edge_phrase(body: PhraseRequest, cfg: Any = Depends(get_cfg)) -> StreamingResponse:
        if not body.messages:
            raise HTTPException(status_code=422, detail="messages is required")
        model_id = resolve_model(cfg, body.model, "phrase")
        return StreamingResponse(
            stream_phrase(cfg, body, model_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/asr/models")
    async def edge_asr_models(cfg: Any = Depends(get_cfg)) -> dict:
        engine = None
        if get_transcription_engine is not None:
            try:
                engine = get_transcription_engine(cfg)  # constructs only; no model load
            except Exception as exc:  # noqa: BLE001
                logger.warning("edge ASR catalog: no transcription engine: %s", exc)
        return asr_catalog(cfg, engine)

    @router.post("/asr")
    async def edge_asr(
        file: UploadFile = File(...),
        language: str = Form(default=""),
        prompt: str = Form(default=""),
        model: str = Form(default=""),
        languages: str = Form(default=""),
        prompts: str = Form(default=""),
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        size = resolve_asr_size(cfg, model)
        allowed = parse_languages(languages)
        per_language = parse_prompts(prompts)
        audio = decode_wav(await file.read())
        started = time.perf_counter()
        if size == ASR_SERVER:
            if get_transcription_engine is None:
                raise HTTPException(
                    status_code=422, detail="this server has no transcription engine"
                )
            try:
                engine = get_transcription_engine(cfg)
                out = await asyncio.to_thread(
                    server_transcribe,
                    engine,
                    audio,
                    language=language.strip().lower(),
                    languages=allowed,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("edge ASR (%s) failed: %s", ASR_SERVER, exc)
                raise HTTPException(status_code=502, detail=f"ASR failed: {exc}") from exc
            return {
                **out,
                "ms": round((time.perf_counter() - started) * 1000.0, 1),
                "model": server_asr_label(engine),
            }
        try:
            out = await asyncio.to_thread(
                _asr.transcribe,
                cfg,
                size,
                audio,
                language=language.strip().lower(),
                prompt=prompt,
                languages=allowed,
                prompts=per_language,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("edge ASR failed: %s", exc)
            raise HTTPException(status_code=502, detail=f"ASR failed: {exc}") from exc
        return {
            **out,
            "ms": round((time.perf_counter() - started) * 1000.0, 1),
            "model": f"faster-whisper/{size}",
        }

    def _warm_llm(cfg: Any, body: WarmRequest) -> None:
        picked: list[str] = []
        for raw in body.models or [""]:
            try:
                model_id = resolve_model(cfg, raw or None, "intent")
            except HTTPException:
                logger.info("edge warm: skipping unknown model %r", raw)
                continue
            if model_id not in picked:
                picked.append(model_id)
        for model_id in picked:
            # One token loads the model (Ollama keeps it resident for keep_alive).
            kwargs = _call_kwargs(_selection(cfg, model_id))
            complete(messages=[{"role": "user", "content": "ok"}], max_tokens=1, **kwargs)
            logger.info("edge warm: %s ready", model_id or "(background)")

    def _warm_tts(cfg: Any, body: WarmRequest) -> None:
        from pawn_core import speech_client  # noqa: PLC0415
        from pawn_core import tts_engines as te  # noqa: PLC0415

        if te.parse_voice(body.voice)[0] == "xtts":
            if te.xtts_enabled(cfg) and speech_client.enabled():
                from pawn_server.core import narration  # noqa: PLC0415

                with speech_client.interactive():
                    narration.speak_text(cfg, "Ok, ci sono.", lang=getattr(cfg, "tts_language", "") or "", voice=body.voice or "")
            return
        if get_tts_engine is None:
            return
        engine = get_tts_engine(cfg)

        if speech_client.enabled():  # load Kokoro in sallama, where replies are spoken
            with speech_client.interactive():
                engine.synthesize("Ok.", language_id=getattr(cfg, "tts_language", None) or None)
            return
        engine._get_pipeline(engine._resolve_lang(getattr(cfg, "tts_language", "en") or "en"))

    def _warm_asr(cfg: Any, body: WarmRequest) -> None:
        try:
            size = resolve_asr_size(cfg, body.asr_model)
        except HTTPException:
            size = resolve_asr_size(cfg, None)
        if size == ASR_SERVER:
            if get_transcription_engine is not None:
                warm_server_asr(get_transcription_engine(cfg))
            return
        _asr.model(cfg, size)

    warmers = {"llm": _warm_llm, "tts": _warm_tts, "asr": _warm_asr}

    async def _run_warm(part: str, cfg: Any, body: WarmRequest) -> None:
        try:
            await asyncio.to_thread(warmers[part], cfg, body)
        except Exception as exc:  # noqa: BLE001
            logger.info("edge warm %s failed: %s", part, exc)
        finally:
            warming.discard(part)

    @router.post("/warm")
    async def edge_warm(body: WarmRequest, cfg: Any = Depends(get_cfg)) -> dict:
        started: list[str] = []
        for part in dict.fromkeys(p.strip().lower() for p in body.parts):
            if part not in warmers or part in warming:
                continue
            warming.add(part)
            task = asyncio.get_running_loop().create_task(_run_warm(part, cfg, body))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            started.append(part)
        return {"ok": True, "parts": started}

    return router
