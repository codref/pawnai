"""FastAPI HTTP interface for pawn-server.

Exposes the PydanticAI agent over a REST API with an OpenAI-compatible
``POST /v1/chat/completions`` endpoint so any OpenAI client can drive
conversations directly — no litellm proxy required.

Session history is persisted in PostgreSQL via :mod:`pawn_agent.core.session_store`
and is shared with the queue listener — conversations started via the queue
can be continued through the API and vice versa.

Endpoints
---------
POST /v1/chat/completions
    OpenAI-compatible chat completions (works with obsidian-copilot).  Handles
    the ``/reset`` sentinel inline.  ``stream=true`` sends SSE keep-alives and
    tool progress (``reasoning_content``) while the agent runs, then the answer.

GET /v1/models
    OpenAI-compatible model list (``pawn-agent``).

POST /v1/pawn/chat
    Native SSE chat for the Pawn Obsidian plugin (typed progress/answer/job
    events, structured note context).

POST /v1/jobs, POST /v1/jobs/upload, GET /v1/jobs, GET /v1/jobs/{id},
POST /v1/jobs/{id}/approve, POST /v1/jobs/{id}/cancel, POST /v1/jobs/{id}/dismiss,
DELETE /v1/jobs/{id}, POST /v1/jobs/delete, GET /v1/jobs/events
    Background jobs (ask / push_note / upload / capture_enrich / research); always 202.
    Delete removes finished jobs (and ask task notes). ``flush_terminal`` clears done/blocked.
    ``/v1/vault/tasks*`` remain as deprecated aliases.

GET /v1/sessions, GET /v1/sessions/{id}, PATCH /v1/sessions/{id} (title),
DELETE /v1/sessions/{id} (to trash), POST /v1/sessions/{id}/restore,
GET /v1/sessions/trash, POST /v1/sessions/trash (bulk), POST /v1/sessions/trash/empty,
DELETE /v1/sessions/{id}/purge?confirm={id} (delete forever),
GET|PATCH|DELETE /v1/speakers, POST /v1/speakers, POST /v1/speakers/{id}/merge,
POST /v1/sessions/{id}/enroll|reidentify|relabel|reprocess|extract|ignore|speakers-trained,
GET /v1/captures, GET /v1/captures/collections,
POST /v1/captures, POST /v1/captures/file, DELETE /v1/captures/snippets/{id}
    Sessions management + Speakers train (Obsidian plugin). Browser capture
    still uses GET /v1/sessions for the target picker. Research mode writes
    inbox atoms and may enqueue capture_enrich jobs.

DELETE /sessions/{session_id}
    Clear all stored turns for a session (start fresh).

POST /v1/audio/transcriptions
    OpenAI-compatible audio transcription.  Accepts WAV, FLAC, and any format
    convertible by ffmpeg (OGG Opus, MP3, M4A, WebM, …).  ``response_format``
    controls the response: ``json`` (default), ``verbose_json`` (with
    word-level timestamps), or ``text`` (bare string).

POST /v1/audio/speech
    OpenAI-compatible text-to-speech.  Uses NeMo FastPitch + HiFi-GAN.
    ``response_format`` controls audio encoding: ``wav`` (default), ``mp3``,
    ``opus``, ``aac``, ``flac``, or ``pcm``.  ``speed`` (0.25 – 4.0) maps to
    FastPitch *pace*.  Models are lazily loaded on the first call and
    automatically evicted after ``models.tts_idle_timeout_minutes`` of
    inactivity.

GET /health
    Liveness probe — no auth required.

GET /docs
    Swagger UI (FastAPI built-in).  Disabled when ``api.enable_docs`` is false.

GET /openapi.json
    OpenAPI spec (FastAPI built-in, auto-generated from Pydantic models).
    Disabled when ``api.enable_docs`` is false.

Authentication
--------------
All endpoints except ``/health`` require ``Authorization: Bearer <token>``.
If ``api.token`` is not set in ``pawnai.yaml`` the server starts in open
mode with a warning — useful for local development.

When the API is exposed beyond localhost, set ``api.enable_docs: false`` and
rely on ``api.whitelist_ips`` / auto-blacklist (see ``pawn-server blacklist``).

Model selection
---------------
The server always routes through the sallm agent.  ``/v1/chat/completions``
honors a catalog id (``provider@model``) and ignores any other ``model``
value, including ``pawn-agent``.  ``POST /v1/pawn/chat`` and ask jobs take
the same id and fall back to the background default when it is omitted.

Session management
------------------
Set the ``user`` field to your session ID.  If omitted, a stable UUID is
derived from the MD5 of the first user message so the same conversation
always maps to the same session.

Reset
-----
Send ``/reset`` as the last user message to clear the session history.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional, Union

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Module-level state
# ──────────────────────────────────────────────────────────────────────────────

_cfg: Optional[Any] = None  # AgentConfig, set by create_app()
_idle_handle: Optional[asyncio.TimerHandle] = None
_transcription_engine: Optional[Any] = None  # pawn_core.TranscriptionEngine, lazy-loaded
_transcription_lock = threading.Lock()
_tts_engine: Optional[Any] = None  # pawn_core.TTSEngine, lazy-loaded
_tts_lock = threading.Lock()
_tts_idle_handle: Optional[asyncio.TimerHandle] = None
_cors_installed = False
_ip_guard_installed = False

_DOC_PATHS = frozenset({"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"})

from pawn_agent.core.agent_runner import run_agent_turn  # noqa: E402

# Sallm session registry — lazily populated, survives across requests.
from pawn_agent.core.sallm_registry import SallmSessionRegistry  # noqa: E402
from pawn_agent.core.sallm_session import strip_tool_trail  # noqa: E402
from pawn_server.core.progress import SSE_HEADERS  # noqa: E402

_sallm_registry = SallmSessionRegistry()

_security = HTTPBearer(auto_error=False)

_RESET_SENTINEL = "/reset"


def get_sallm_registry() -> SallmSessionRegistry:
    """Return the process-wide sallm registry."""
    return _sallm_registry


def set_sallm_registry(registry: SallmSessionRegistry) -> None:
    """Replace the process-wide registry (tests / serve wiring)."""
    global _sallm_registry
    _sallm_registry = registry


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic schemas — OpenAI-compatible chat completions
# ──────────────────────────────────────────────────────────────────────────────


def _flatten_content(value: Any) -> str:
    """Collapse OpenAI content parts (``[{"type": "text", "text": ...}]``) to text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "input_text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(p for p in parts if p)
    return str(value)


class ChatCompletionMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_content(cls, value: Any) -> str:
        return _flatten_content(value)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: List[ChatCompletionMessage]
    user: Optional[str] = None
    stream: Optional[bool] = False


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    finish_reason: str


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: ChatCompletionUsage


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic schemas — transcription & TTS
# ──────────────────────────────────────────────────────────────────────────────


class TranscriptionResponse(BaseModel):
    """OpenAI-compatible transcription response (response_format=json)."""

    text: str


class SpeechRequest(BaseModel):
    """OpenAI-compatible TTS request body for POST /v1/audio/speech."""

    model_config = ConfigDict(extra="ignore")

    model: str
    input: str
    voice: str = "alloy"  # OpenAI alias, Kokoro id, or "xtts:<voice>" (XTTS-v2 on sallama)
    response_format: str = "wav"  # wav | mp3 | opus | aac | flac | pcm
    speed: float = 1.0  # 0.25 – 4.0
    language: Optional[str] = None  # BCP-47 code, e.g. "en", "it", "fr"; falls back to config
    # "en": English words in non-English text said as English (Kokoro);
    # falls back to models.tts_secondary_language; "" turns it off.
    secondary_language: Optional[str] = None
    # Extra words said in English / kept; fall back to models.tts_*_terms.
    secondary_terms: Optional[list[str]] = None
    native_terms: Optional[list[str]] = None


class JobCreateRequest(BaseModel):
    """POST /v1/jobs — accept a background job (always 202)."""

    model_config = ConfigDict(extra="ignore")

    kind: str = "ask"
    id: Optional[str] = None
    conversation: Optional[str] = None
    note_path: Optional[str] = None
    # ask
    instruction: Optional[str] = None
    selection: Optional[str] = None
    context_paths: List[str] = Field(default_factory=list)
    context: Optional[str] = None
    # Catalog id (provider@model). Omitted turns use the background default.
    model: Optional[str] = None
    # OpenRouter reasoning effort: none, low, medium, high.
    reasoning: Optional[str] = None
    # OpenRouter route: balanced, nitro, floor, exacto.
    route: Optional[str] = None
    # push_note
    path: Optional[str] = None
    content: Optional[str] = None
    mode: str = "replace"
    # research (question, optional start url; ``instruction`` also works)
    question: Optional[str] = None
    url: Optional[str] = None


class JobApproveRequest(BaseModel):
    """POST /v1/jobs/{id}/approve — index a result into agent memory."""

    model_config = ConfigDict(extra="ignore")

    result: Optional[str] = None


class JobsDeleteRequest(BaseModel):
    """POST /v1/jobs/delete — remove finished jobs (or flush done/blocked)."""

    model_config = ConfigDict(extra="ignore")

    ids: Optional[list[str]] = None
    flush_terminal: bool = False


class ItemActionRequest(BaseModel):
    """POST /v1/items/{id}/action — triage a coworker inbox item."""

    model_config = ConfigDict(extra="ignore")

    action: str
    arg: Optional[str] = None


class ItemsDeleteRequest(BaseModel):
    """POST /v1/items/delete — dismiss one or many items."""

    model_config = ConfigDict(extra="ignore")

    ids: Optional[list[str]] = None
    all_open: bool = False
    # Comma list, or "all" for every status (when all_open).
    statuses: Optional[str] = None
    kind: Optional[str] = None
    q: Optional[str] = None


class ItemsBulkRequest(BaseModel):
    """POST /v1/items/bulk — one reversible action on many items."""

    model_config = ConfigDict(extra="ignore")

    ids: list[str]
    action: str
    arg: Optional[str] = None


class SourceMuteRequest(BaseModel):
    """POST /v1/sources/mute|unmute — a whole session or note."""

    model_config = ConfigDict(extra="ignore")

    source_kind: str = "session"
    source_ref: str
    reason: Optional[str] = None


class PlannerCheckRequest(BaseModel):
    """POST /v1/planner/checks — a free-form check on a day."""

    model_config = ConfigDict(extra="ignore")

    text: str = ""
    date: Optional[str] = None
    # The web page it came from (browser companion Task): {url, title, quote}.
    source: Optional[dict[str, Any]] = None


class ContextNote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str
    content: Optional[str] = None
    # False = path pointer only; server must not vault-fill or inline the body.
    inline: bool = True


class ChatImage(BaseModel):
    """One image on a native chat turn (dropped file or a note embed)."""

    model_config = ConfigDict(extra="ignore")

    filename: str
    media_type: str = ""
    data_base64: str
    role: str = "question"


class PawnVoiceRequest(BaseModel):
    """POST /v1/pawn/voice — short spoken turns from the pawn voice assistant.

    ``access="chat"`` runs the agent with no executable tools; ``"full"`` is
    the stock pawn surface. The caller (pawn-assistant) decides the level after
    its own keypad unlock; the Bearer token remains the trust boundary.
    """

    conversation: str
    message: str = ""
    access: str = "chat"
    lang: str = "it"
    # Registered assistant sending the turn (docs/ASSISTANTS.md): links the
    # conversation to a device for hand-off and the portal mirror.
    device_id: Optional[str] = None
    # Catalog id the assistant picked (its Brain setting). Unknown ids and
    # ``devices.allow_device_model: false`` fall back to ``devices.voice_model``.
    model: Optional[str] = None


class VoiceSessionRequest(BaseModel):
    device_id: str
    lang: str = "it"
    # Start a new conversation ("nuova conversazione") instead of resuming.
    new: bool = False


class VoiceClaimRequest(BaseModel):
    device_id: str


class AccessRequestBody(BaseModel):
    device_id: str
    conversation: Optional[str] = None
    minutes: int = 15


class PawnChatRequest(BaseModel):
    """POST /v1/pawn/chat — native streaming chat for the Pawn Obsidian plugin."""

    model_config = ConfigDict(extra="ignore")

    conversation: str
    message: str = ""
    active_note: Optional[ContextNote] = None
    selection: Optional[str] = None
    context: List[ContextNote] = Field(default_factory=list)
    background: bool = False
    # Catalog id (provider@model). Omitted turns use the background default.
    model: Optional[str] = None
    # OpenRouter reasoning effort: none, low, medium, high.
    reasoning: Optional[str] = None
    # OpenRouter route: balanced, nitro, floor, exacto.
    route: Optional[str] = None
    images: List[ChatImage] = Field(default_factory=list)
    # Recaption images this session has already seen.
    force_caption: bool = False
    # When false, note embeds are not read from the vault.
    include_note_images: bool = True


class CaptureTarget(BaseModel):
    """Where browser snippets should land."""

    model_config = ConfigDict(extra="ignore")

    kind: str = "new"  # new | capture | note | session | research | event
    path: Optional[str] = None
    session_id: Optional[str] = None
    title: Optional[str] = None
    source_url: Optional[str] = None
    collection: Optional[str] = None
    hint: Optional[str] = None
    # Planner event fields (kind=event)
    start: Optional[str] = None
    end: Optional[str] = None
    attendees: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    organizer: Optional[str] = None
    location: Optional[str] = None
    meeting_url: Optional[str] = None


class CaptureSnippet(BaseModel):
    """One ordered text or image snippet from the browser tray."""

    model_config = ConfigDict(extra="ignore")

    id: str
    kind: str = "text"  # text | image
    text: Optional[str] = None
    data_base64: Optional[str] = None
    media_type: Optional[str] = None
    source_url: Optional[str] = None
    captured_at: Optional[str] = None
    # Page overlay anchor (e.g. Teams message). Requires site when present.
    anchor: Optional[dict] = None


class CaptureSaveRequest(BaseModel):
    """POST /v1/captures — append ordered snippets to a vault note."""

    model_config = ConfigDict(extra="ignore")

    target: CaptureTarget
    snippets: List[CaptureSnippet]


class CaptureFileRequest(BaseModel):
    """POST /v1/captures/file — file or ignore a research inbox capture."""

    model_config = ConfigDict(extra="ignore")

    path: str
    collection: Optional[str] = None
    entity: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    ignore: bool = False


class PlannerEventRequest(BaseModel):
    """POST /v1/planner/events — create or upsert a day-planner event."""

    model_config = ConfigDict(extra="ignore")

    title: str
    start: Optional[str] = None
    end: Optional[str] = None
    source: str = "manual"
    source_url: Optional[str] = None
    attendees: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    organizer: Optional[str] = None
    location: Optional[str] = None
    meeting_url: Optional[str] = None
    session_id: Optional[str] = None
    body: Optional[str] = None
    id: Optional[str] = None


class PlannerLinkRequest(BaseModel):
    """POST /v1/planner/events/{id}/link — set or clear session_id."""

    model_config = ConfigDict(extra="ignore")

    session_id: Optional[str] = None


class PlannerEventPatch(BaseModel):
    """PATCH /v1/planner/events/{id} — partial update of one event note."""

    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    attendees: Optional[List[str]] = None
    organizer: Optional[str] = None
    location: Optional[str] = None
    meeting_url: Optional[str] = None
    topics: Optional[List[str]] = None
    focus: Optional[bool] = None
    focus_before: Optional[int] = None
    session_id: Optional[str] = None
    body: Optional[str] = None


class CreateSpeakerRequest(BaseModel):
    """POST /v1/speakers — create a Speakers gallery person."""

    model_config = ConfigDict(extra="ignore")

    display_name: str


class SpeakerPatchRequest(BaseModel):
    """PATCH /v1/speakers/{id} — rename, aliases, notes, optional reidentify."""

    model_config = ConfigDict(extra="ignore")

    display_name: Optional[str] = None
    aliases: Optional[List[str]] = None
    notes: Optional[str] = None
    reidentify: bool = False


class SpeakerMergeRequest(BaseModel):
    """POST /v1/speakers/{id}/merge — fold this person into another."""

    model_config = ConfigDict(extra="ignore")

    into: str
    reidentify: bool = False


class SessionEnrollRequest(BaseModel):
    """POST /v1/sessions/{session_id}/enroll — approve a voiceprint."""

    model_config = ConfigDict(extra="ignore")

    speaker: str
    from_label: str
    force: bool = False


class SessionRelabelRequest(BaseModel):
    """POST /v1/sessions/{session_id}/relabel — display rename only."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    from_label: str = Field(alias="from")
    to_label: str = Field(alias="to")


class SessionReprocessRequest(BaseModel):
    """POST /v1/sessions/{session_id}/reprocess — queue rediarize or retranscribe."""

    model_config = ConfigDict(extra="ignore")

    confirm: bool = False
    mode: str = "rediarize"  # rediarize | retranscribe
    backend: str = "nemo"  # nemo | whisper (retranscribe only)
    language: Optional[str] = None  # Whisper language lock (e.g. it)
    threshold: float = 0.7
    cross_file_threshold: float = 0.55
    margin: Optional[float] = None
    id: Optional[str] = None  # optional client job id


class SessionIgnoreRequest(BaseModel):
    """POST /v1/sessions/{session_id}/ignore — mark a label as noise."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    from_label: str = Field(alias="from")
    ignore: bool = True


class SessionSpeakersTrainedRequest(BaseModel):
    """POST /v1/sessions/{session_id}/speakers-trained — suppress needs-training."""

    model_config = ConfigDict(extra="ignore")

    trained: bool = True


class SessionExtractRequest(BaseModel):
    """POST /v1/sessions/{session_id}/extract — coworker items and/or people."""

    model_config = ConfigDict(extra="ignore")

    items: bool = True
    people: bool = False


class SessionPatchRequest(BaseModel):
    """PATCH /v1/sessions/{session_id} — set or clear (null/blank) the user title."""

    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None


class SessionTrashRequest(BaseModel):
    """POST /v1/sessions/trash — move several sessions to the trash."""

    model_config = ConfigDict(extra="ignore")

    session_ids: List[str]


class SessionEmptyTrashRequest(BaseModel):
    """POST /v1/sessions/trash/empty — ``confirm`` must be ``empty``."""

    model_config = ConfigDict(extra="ignore")

    confirm: str = ""


class BulkReidentifyRequest(BaseModel):
    """POST /v1/sessions/reidentify — reidentify several sessions in the background."""

    model_config = ConfigDict(extra="ignore")

    session_ids: Optional[List[str]] = None
    needs_speakers: bool = False
    limit: int = 50


class VaultTaskCreateRequest(BaseModel):
    """Deprecated: POST /v1/vault/tasks (alias of an ``ask`` job)."""

    model_config = ConfigDict(extra="ignore")

    id: Optional[str] = None
    instruction: str
    note_path: Optional[str] = None
    context: Optional[str] = None
    conversation: Optional[str] = None
    timeout_seconds: Optional[float] = None


class VaultTaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[str] = None
    agent_run_id: Optional[str] = None
    error_code: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Dependencies
# ──────────────────────────────────────────────────────────────────────────────


def _get_cfg() -> Any:
    if _cfg is None:  # pragma: no cover
        raise RuntimeError("Server not initialised — call create_app(cfg) first")
    return _cfg


def _get_transcription_engine(cfg: Any) -> Any:
    """Return the module-level TranscriptionEngine, creating it on first call."""
    global _transcription_engine
    if _transcription_engine is None:
        with _transcription_lock:
            if _transcription_engine is None:
                from pawn_core.transcription import TranscriptionEngine  # noqa: PLC0415

                _transcription_engine = TranscriptionEngine(
                    device=cfg.transcription_device,
                    backend=cfg.transcription_backend,
                    model_name=cfg.transcription_model,
                )
    return _transcription_engine


def _get_tts_engine(cfg: Any) -> Any:
    """Return the module-level TTSEngine, creating it on first call (no model loaded yet)."""
    global _tts_engine
    if _tts_engine is None:
        with _tts_lock:
            if _tts_engine is None:
                from pawn_core.tts import TTSEngine  # noqa: PLC0415

                _tts_engine = TTSEngine(
                    device=cfg.tts_device,
                    language_id=cfg.tts_language,
                    voice=cfg.tts_voice,
                )
    return _tts_engine


def _terms(given: Optional[list[str]], cfg: Any, setting: str) -> Optional[list[str]]:
    """The request's word list, else the server's (``models.tts_*_terms``)."""
    words = given if given is not None else list(getattr(cfg, setting, None) or [])
    return [w for w in (str(x).strip() for x in words) if w] or None


def _check_xtts_speech(cfg: Any) -> None:
    """422 unless an ``xtts:`` voice can be spoken in real time: XTTS enabled
    and run by sallama (``models.speech_server``). The in-process fallback
    starts a worker and loads the model per job, far too slow for a reply."""
    from pawn_core import speech_client  # noqa: PLC0415
    from pawn_core import tts_engines as te  # noqa: PLC0415

    if not te.xtts_enabled(cfg):
        raise HTTPException(status_code=422, detail="xtts is off; set tts.xtts.enabled: true")
    if not speech_client.enabled():
        raise HTTPException(
            status_code=422, detail="xtts voices on /v1/audio/speech need models.speech_server (sallama)"
        )


def _speak_xtts(cfg: Any, text: str, language: Optional[str], voice: str) -> bytes:
    """WAV (24 kHz mono) of *text* with an ``xtts:`` voice (``xtts:@Ana Florence``
    built-in, ``xtts:davide`` cloned), through sallama's ``tts/xtts-v2``.
    ``speed`` does not apply: XTTS has no rate control."""
    from pawn_server.core import narration  # noqa: PLC0415

    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")
    try:
        wav, *_ = narration.speak_text(cfg, text, lang=language or "", voice=voice)
    except narration.NarrationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return wav


def _require_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
    cfg: Any = Depends(_get_cfg),
) -> None:
    token = cfg.api_token
    if not token:
        return
    if credentials is None or credentials.credentials != token:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


# ──────────────────────────────────────────────────────────────────────────────
# Idle timer — clears the agent cache after inactivity
# ──────────────────────────────────────────────────────────────────────────────


def _clear_agent_cache() -> None:
    _sallm_registry.evict_all()
    logger.info("Model idle timeout reached — sallm sessions evicted")


def _schedule_idle_reset(loop: asyncio.AbstractEventLoop, timeout_seconds: float) -> None:
    global _idle_handle
    if _idle_handle is not None:
        _idle_handle.cancel()
    _idle_handle = loop.call_later(timeout_seconds, _clear_agent_cache)


def _clear_tts_models() -> None:
    """Unload TTS models from memory after the idle timeout fires.

    Runs on the event loop thread — kept intentionally short.  ``unload()``
    only sets references to None and clears the CUDA cache; it acquires the
    engine's internal lock, which should be uncontended at idle time.
    """
    global _tts_engine
    if _tts_engine is not None:
        try:
            _tts_engine.unload()
            logger.info("TTS idle timeout reached — models unloaded from memory")
        except Exception:
            logger.warning("TTS idle unload failed", exc_info=True)


def _schedule_tts_idle_reset(loop: asyncio.AbstractEventLoop, timeout_seconds: float) -> None:
    global _tts_idle_handle
    if _tts_idle_handle is not None:
        _tts_idle_handle.cancel()
    _tts_idle_handle = loop.call_later(timeout_seconds, _clear_tts_models)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _last_user_message(messages: List[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and m.get("content"):
            return m["content"]
    return ""


def _is_reset(messages: List[dict]) -> bool:
    return _last_user_message(messages).strip() == _RESET_SENTINEL


def _session_id(messages: List[dict], user: Optional[str], header: Optional[str] = None) -> str:
    if user:
        return user
    if header and header.strip():
        return header.strip()
    first = next((m["content"] for m in messages if m.get("role") == "user"), "")
    if first:
        return str(uuid.UUID(hashlib.md5(first.encode()).hexdigest()))
    return str(uuid.uuid4())


def _system_prompt(messages: List[dict]) -> str:
    return "\n\n".join(
        m["content"] for m in messages if m.get("role") == "system" and m.get("content")
    )


def _build_prompt(messages: List[dict], include_system: bool) -> str:
    prompt = _last_user_message(messages)
    if not include_system or not prompt:
        return prompt
    system = _system_prompt(messages)
    if not system:
        return prompt
    return f"Client instructions (from the calling app):\n{system}\n\nUser message:\n{prompt}"


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


_SSE_KEEPALIVE = ": keep-alive\n\n"


def _chunk(completion_id: str, created: int, model: str, delta: dict, finish: Any = None) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


async def _stream_agent_turn_openai(
    cfg: Any,
    *,
    prompt: str,
    session_id: str,
    model: str,
    agent_model: Optional[str] = None,
    pin_skill: Optional[str] = None,
) -> AsyncIterator[str]:
    """OpenAI SSE while the agent runs: keep-alives, progress as reasoning, answer."""
    from pawn_server.core.progress import stream_turn  # noqa: PLC0415

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    show_progress = bool(getattr(cfg.api, "stream_progress", True))
    yield _sse(_chunk(completion_id, created, model, {"role": "assistant", "content": ""}))

    async def _run(on_progress: Any) -> Any:
        return await run_agent_turn(
            cfg=cfg,
            registry=_sallm_registry,
            prompt=prompt,
            session_id=session_id,
            source="api",
            command="run",
            model=agent_model,
            on_progress=on_progress,
            pin_skill=pin_skill,
        )

    reply = ""
    async for event, data in stream_turn(
        _run, keepalive_seconds=float(getattr(cfg.api, "stream_keepalive_seconds", 10.0))
    ):
        if event == "keepalive":
            yield _SSE_KEEPALIVE
        elif event == "progress":
            if show_progress:
                delta = {"reasoning_content": f"{data['text']}\n"}
                yield _sse(_chunk(completion_id, created, model, delta))
        elif event == "error":
            logger.error("sallm agent error for session %r: %s", session_id, data)
            reply = f"Agent error: {data}"
        elif event == "result":
            reply = data.response

    words = reply.split(" ")
    for i, word in enumerate(words):
        content = word if i == 0 else f" {word}"
        yield _sse(_chunk(completion_id, created, model, {"content": content}))
    yield _sse(_chunk(completion_id, created, model, {}, "stop"))
    yield "data: [DONE]\n\n"


def _build_openai_response(reply: str, model: str) -> ChatCompletionResponse:
    completion_tokens = len(reply) // 4
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=reply),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=0,
            completion_tokens=completion_tokens,
            total_tokens=completion_tokens,
        ),
    )


async def _stream_sse(reply: str, model: str) -> AsyncIterator[str]:
    """Yield OpenAI-compatible SSE chunks for *reply*, word by word."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    # Opening chunk carries the role
    opening = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        ],
    }
    yield f"data: {json.dumps(opening)}\n\n"

    # Stream word by word, preserving spacing
    words = reply.split(" ")
    for i, word in enumerate(words):
        content = word if i == 0 else f" {word}"
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Final chunk
    final = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI application
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="pawn-server API",
    description="HTTP interface for the pawn-server conversational AI.",
    version="1.0.0",
)

# Phone bridge (/v1/devices/*) — see docs/PHONE_BRIDGE.md.
from pawn_server.core.devices_api import build_router as _build_devices_router  # noqa: E402

app.include_router(_build_devices_router(_get_cfg, _require_token))

# Pawn Reader, the e-reader app (/v1/devices/{id}/reader/*, pairing) — see docs/READER.md.
from pawn_server.core.reader_api import build_router as _build_reader_router  # noqa: E402

app.include_router(_build_reader_router(_get_cfg, _require_token))

# Voice assistants: wake-word training + the portal Assistants tab — see docs/ASSISTANTS.md.
from pawn_server.core.assistants_api import build_router as _build_assistants_router  # noqa: E402

app.include_router(_build_assistants_router(_get_cfg, _require_token))

# Chat-first web portal API (/v1/portal/*) — see docs/PORTAL.md.
from pawn_server.core.portal_api import build_router as _build_portal_router  # noqa: E402

app.include_router(_build_portal_router(_get_cfg, _require_token))

# Portal Inbox (ideas, research captures, counts) and settings.
from pawn_server.core.inbox_api import build_router as _build_inbox_router  # noqa: E402

app.include_router(_build_inbox_router(_get_cfg, _require_token))

from pawn_server.core.settings_api import build_router as _build_settings_router  # noqa: E402

app.include_router(_build_settings_router(_get_cfg, _require_token))

# User skills (vault notes under Pawn/Skills, approved by hash) — docs/SKILLS.md.
from pawn_server.core.skills_api import build_router as _build_skills_router  # noqa: E402

app.include_router(_build_skills_router(_get_cfg, _require_token))

from pawn_server.core.persona_api import build_router as _build_persona_router  # noqa: E402

app.include_router(_build_persona_router(_get_cfg, _require_token))

from pawn_server.core.quality_api import build_router as _build_quality_router  # noqa: E402

app.include_router(_build_quality_router(_get_cfg, _require_token))

from pawn_server.core.workflows_api import build_router as _build_workflows_router  # noqa: E402

app.include_router(_build_workflows_router(_get_cfg, _require_token))

# Brainmap boards (corkboard over Items and the emergence web) — docs/PORTAL.md.
from pawn_server.core.brainmap_api import build_router as _build_brainmap_router  # noqa: E402

app.include_router(_build_brainmap_router(_get_cfg, _require_token))

# User boards (lens / manual / question, board chat, proposals) — docs/PORTAL.md.
from pawn_server.core.boards_api import build_router as _build_boards_router  # noqa: E402

app.include_router(_build_boards_router(_get_cfg, _require_token))

# Pulses tab (/v1/portal/pulses) — docs/PORTAL.md "Pulses".
from pawn_server.core.pulses_api import build_router as _build_pulses_router  # noqa: E402

app.include_router(_build_pulses_router(_get_cfg, _require_token))

# Browser tab: live view of the server browser (/v1/portal/browser) — docs/BROWSE.md.
from pawn_server.core.browser_api import build_router as _build_browser_router  # noqa: E402

app.include_router(_build_browser_router(_get_cfg, _require_token))

# Browser extension: package download, installs, version check — docs/BROWSER_CAPTURE.md.
from pawn_server.core.extension_api import build_router as _build_extension_router  # noqa: E402

app.include_router(_build_extension_router(_get_cfg, _require_token))

# Library: saved articles, tags, collections, narrations — docs/LIBRARY.md.
from pawn_server.core.library_api import build_router as _build_library_router  # noqa: E402
from pawn_server.core.player_api import build_router as _build_player_router  # noqa: E402

app.include_router(_build_library_router(_get_cfg, _require_token))
app.include_router(_build_player_router(_get_cfg, _require_token))

# Sources: save what a link points to (podcast episodes) — docs/plans/SOURCES.md.
from pawn_server.core.sources_api import build_router as _build_sources_router  # noqa: E402

app.include_router(_build_sources_router(_get_cfg, _require_token))

# Quick drops timeline (/v1/portal/drops) — docs/PORTAL.md "Drops".
from pawn_server.core.drops_api import build_router as _build_drops_router  # noqa: E402

app.include_router(_build_drops_router(_get_cfg, _require_token))

# Browser companion (/v1/web) — notes on web pages; docs/BROWSER_COMPANION.md.
from pawn_server.core.web_api import build_router as _build_web_router  # noqa: E402

app.include_router(_build_web_router(_get_cfg, _require_token))

# Share links ("dead drops"): public /v1/share and the owner's /v1/portal/shares.
from pawn_server.core.shares_api import build_owner_router as _build_shares_router  # noqa: E402
from pawn_server.core.shares_api import build_public_router as _build_share_router  # noqa: E402

app.include_router(_build_share_router(_get_cfg))
app.include_router(_build_shares_router(_get_cfg, _require_token))

# Edge API (/v1/pawn/edge) — stateless model calls for desktop assistants.
from pawn_server.core.edge_api import build_router as _build_edge_router  # noqa: E402

app.include_router(
    _build_edge_router(_get_cfg, _require_token, _get_tts_engine, _get_transcription_engine)
)


# Live insights (/v1/pawn/live) — cards for the desktop assistant during a recording.
from pawn_server.core.live_api import build_router as _build_live_router  # noqa: E402

app.include_router(_build_live_router(_get_cfg, _require_token))


@app.get("/health", include_in_schema=True)
async def health() -> dict:
    """Liveness probe. No authentication required."""
    return {"status": "ok"}


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    dependencies=[Depends(_require_token)],
)
async def chat_completions(
    req: ChatCompletionRequest,
    cfg: Any = Depends(_get_cfg),
    x_pawn_conversation: Optional[str] = Header(default=None),
) -> Union[ChatCompletionResponse, StreamingResponse]:
    """OpenAI-compatible chat completions endpoint.

    All requests are handled by the sallm agent.  The ``model`` field is
    A catalog id (``provider@model``) selects that profile and provider.
    Any other value, including ``pawn-agent``, is ignored and the background
    default is used.  sallm owns the
    conversation history, so only the last user message is sent to the agent
    (plus the client system prompt when ``api.include_system_prompt`` is on).

    Session key: ``user`` field, then ``X-Pawn-Conversation`` header, then a
    hash of the first user message.

    Send ``/reset`` as the last user message to clear the session history.
    """
    logger.debug("chat/completions raw payload: %s", req.model_dump())
    messages = [m.model_dump() for m in req.messages]
    session_id = _session_id(messages, req.user, x_pawn_conversation)
    loop = asyncio.get_running_loop()
    _schedule_idle_reset(loop, cfg.api_model_idle_timeout_minutes * 60)

    if req.user or x_pawn_conversation:
        logger.info("chat/completions: session_id=%r model=%r", session_id, req.model)
    else:
        logger.warning(
            "chat/completions: session_id=%r model=%r "
            "— 'user' field not set in request payload, session_id derived from message hash",
            session_id,
            req.model,
        )

    if _is_reset(messages):
        await _sallm_registry.reset(session_id, cfg.db_dsn)
        reply = "Session reset."
        if req.stream:
            return StreamingResponse(
                _stream_sse(reply, req.model),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
            )
        return _build_openai_response(reply, req.model)

    from pawn_agent.core.coworker.slash import resolve_chat_message  # noqa: PLC0415

    resolved = await resolve_chat_message(
        cfg, _last_user_message(messages), registry=_sallm_registry
    )
    if resolved.mode == "reply":
        _sallm_registry.note_exchange(
            session_id, _last_user_message(messages), resolved.text, cfg
        )
        if req.stream:
            return StreamingResponse(
                _stream_sse(resolved.text, req.model),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
            )
        return _build_openai_response(resolved.text, req.model)

    prompt = _build_prompt(messages, bool(getattr(cfg.api, "include_system_prompt", False)))
    if resolved.rewritten:
        prompt = resolved.text
    if not prompt:
        raise HTTPException(status_code=422, detail="No user message found in messages")

    from pawn_agent.utils.model_catalog import catalog_model_or_none  # noqa: PLC0415

    agent_model = catalog_model_or_none(cfg, req.model)
    if req.stream:
        return StreamingResponse(
            _stream_agent_turn_openai(
                cfg,
                prompt=prompt,
                session_id=session_id,
                model=req.model,
                agent_model=agent_model,
                pin_skill=resolved.skill or None,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    try:
        result = await run_agent_turn(
            cfg=cfg,
            registry=_sallm_registry,
            prompt=prompt,
            session_id=session_id,
            source="api",
            command="run",
            model=agent_model,
            pin_skill=resolved.skill or None,
        )
        reply = result.response
    except Exception as exc:
        logger.error("sallm agent error for session %r: %s", session_id, exc, exc_info=True)
        reply = f"Agent error: {exc}"

    return _build_openai_response(reply, req.model)


@app.get("/v1/pawn/models", dependencies=[Depends(_require_token)])
async def list_pawn_models(cfg: Any = Depends(_get_cfg)) -> dict:
    """Selectable catalog ids for the model pickers. No credentials."""
    from pawn_agent.utils.model_catalog import public_catalog  # noqa: PLC0415
    from pawn_agent.utils.model_discovery import refresh  # noqa: PLC0415

    await asyncio.to_thread(refresh, cfg)
    return public_catalog(cfg)


@app.get("/v1/models", dependencies=[Depends(_require_token)])
async def list_models() -> dict:
    """OpenAI-compatible model list (one virtual model: the Pawn agent)."""
    return {
        "object": "list",
        "data": [
            {
                "id": "pawn-agent",
                "object": "model",
                "created": 0,
                "owned_by": "pawnai",
            }
        ],
    }


@app.delete(
    "/sessions/{session_id}",
    status_code=204,
    dependencies=[Depends(_require_token)],
)
async def delete_session(
    session_id: str,
    cfg: Any = Depends(_get_cfg),
) -> Response:
    """Clear all stored turns for a session.

    The next ``/v1/chat/completions`` call with the same ``session_id`` (via
    the ``user`` field) will start fresh.  Returns 404 if the session does not
    exist.
    """
    await _sallm_registry.reset(session_id, cfg.db_dsn)
    return Response(status_code=204)


@app.post(
    "/v1/audio/transcriptions",
    response_model=None,
    dependencies=[Depends(_require_token)],
)
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default="whisper-1"),  # accepted for OpenAI compat; always uses parakeet
    response_format: str = Form(default="json"),  # "json" | "text"
    cfg: Any = Depends(_get_cfg),
) -> Union[TranscriptionResponse, PlainTextResponse, dict]:
    """OpenAI-compatible audio transcription endpoint.

    Accepts WAV, FLAC, and any format convertible by ffmpeg (OGG Opus from
    Matrix, MP3, M4A, WebM, …).  Files not natively supported by libsndfile
    are transparently converted to 16 kHz mono WAV before transcription.

    The ``model`` parameter is accepted for protocol compatibility with OpenAI
    clients (e.g. ``whisper-1``, ``pawn-transcribe``) but is ignored — the
    engine is always configured via ``pawnai.yaml`` (``models.transcription_model``).

    ``response_format`` controls the response body:

    * ``json`` (default) — ``{"text": "…"}``
    * ``verbose_json`` — ``{"text": "…", "words": […]}`` with word-level timestamps
    * ``text`` — bare string, Content-Type: text/plain
    """
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    # libsndfile handles WAV/FLAC/AIFF natively; everything else (OGG Opus,
    # MP3, M4A, WebM …) must be re-encoded to WAV via ffmpeg first.
    _NATIVE_FORMATS = {".wav", ".flac", ".aiff", ".aif"}

    verbose = response_format == "verbose_json"

    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        tmp.write(await file.read())

    # Convert to WAV when the format is not supported by libsndfile (e.g. OGG Opus).
    wav_path: Optional[str] = None
    transcribe_path = tmp_path
    if suffix.lower() not in _NATIVE_FORMATS:
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", tmp_path, "-ar", "16000", "-ac", "1", wav_path],
                check=True,
                capture_output=True,
            )
            transcribe_path = wav_path
        except subprocess.CalledProcessError as exc:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
            raise HTTPException(
                status_code=422, detail=f"Audio conversion failed: {stderr}"
            ) from exc

    loop = asyncio.get_running_loop()
    try:

        def _do_transcribe() -> dict:
            engine = _get_transcription_engine(cfg)
            results = engine.transcribe([transcribe_path], include_timestamps=verbose)
            return results[0] if results else {"text": ""}

        result = await loop.run_in_executor(None, _do_transcribe)
    except Exception as exc:
        logger.error("Transcription error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        if wav_path:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    text = result.get("text", "")

    if response_format == "text":
        return PlainTextResponse(content=text)
    if response_format == "verbose_json":
        words = [
            {"word": w["word"], "start": w.get("start"), "end": w.get("end")}
            for w in result.get("word_timestamps", [])
        ]
        return {"text": text, "words": words} if words else {"text": text}
    return TranscriptionResponse(text=text)


_SPEECH_FORMATS: dict = {
    # format → (ffmpeg output args, media_type)
    "mp3": (["-f", "mp3"], "audio/mpeg"),
    "opus": (["-f", "opus"], "audio/ogg"),
    "aac": (["-f", "adts"], "audio/aac"),
    "flac": (["-f", "flac"], "audio/flac"),
    "pcm": (["-f", "s16le", "-ac", "1"], "audio/pcm"),
}


@app.post(
    "/v1/audio/speech",
    response_model=None,
    dependencies=[Depends(_require_token)],
)
async def audio_speech(
    body: SpeechRequest,
    cfg: Any = Depends(_get_cfg),
) -> Response:
    """OpenAI-compatible text-to-speech endpoint.

    Synthesises *body.input* with Kokoro TTS and returns audio.  Pipelines are
    loaded lazily per language and evicted after
    ``models.tts_idle_timeout_minutes`` of inactivity.

    ``language`` defaults to ``models.tts_language`` in ``pawnai.yaml`` and can
    be overridden per-request (BCP-47, e.g. ``"en"``, ``"it"``, ``"fr"``).
    ``voice`` accepts OpenAI aliases (``"alloy"``, ``"echo"`` …) or native
    Kokoro IDs (``"af_heart"``, ``"am_echo"`` …); defaults to
    ``models.tts_voice``.  ``model`` is accepted for OpenAI compat but ignored.
    An ``xtts:`` voice (``"xtts:@Ana Florence"``, ``"xtts:davide"``) is spoken
    by XTTS-v2 on sallama instead (needs ``tts.xtts.enabled`` and
    ``models.speech_server``); it ignores ``speed``.

    ``response_format`` controls audio encoding:

    * ``wav`` (default) — uncompressed PCM, returned directly
    * ``mp3`` / ``opus`` / ``aac`` / ``flac`` / ``pcm`` — converted via ffmpeg
    """
    import subprocess  # noqa: PLC0415

    if not (0.25 <= body.speed <= 4.0):
        raise HTTPException(status_code=422, detail="speed must be between 0.25 and 4.0")

    loop = asyncio.get_running_loop()
    _schedule_tts_idle_reset(loop, cfg.tts_idle_timeout_minutes * 60)

    from pawn_core import speech_client  # noqa: PLC0415
    from pawn_core import tts_engines as te  # noqa: PLC0415

    voice_engine, _ = te.parse_voice(body.voice)
    if voice_engine == "xtts":
        _check_xtts_speech(cfg)

    second = (
        body.secondary_language
        if body.secondary_language is not None
        else getattr(cfg, "tts_secondary_language", "")
    )

    try:
        engine = None if voice_engine == "xtts" else _get_tts_engine(cfg)

        def speak() -> bytes:
            with speech_client.interactive():  # replies someone waits for (edge assistant)
                if engine is None:
                    return _speak_xtts(cfg, body.input, body.language or cfg.tts_language, body.voice)
                return engine.synthesize(
                    body.input,
                    speed=body.speed,
                    language_id=body.language or cfg.tts_language,
                    voice=body.voice,
                    secondary_language=second or None,
                    secondary_terms=_terms(body.secondary_terms, cfg, "tts_secondary_terms"),
                    native_terms=_terms(body.native_terms, cfg, "tts_native_terms"),
                )

        wav_bytes: bytes = await loop.run_in_executor(None, speak)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("TTS synthesis error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {exc}") from exc

    fmt = body.response_format.lower()
    if fmt == "wav":
        return Response(content=wav_bytes, media_type="audio/wav")

    if fmt not in _SPEECH_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported response_format '{fmt}'. Use: wav, mp3, opus, aac, flac, pcm",
        )

    ffmpeg_args, media_type = _SPEECH_FORMATS[fmt]
    cmd = ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0"] + ffmpeg_args + ["pipe:1"]
    try:
        proc = subprocess.run(
            cmd,
            input=wav_bytes,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
        raise HTTPException(status_code=500, detail=f"Audio conversion failed: {stderr}") from exc

    return Response(content=proc.stdout, media_type=media_type)


# ── Background jobs ───────────────────────────────────────────────────────────


def _job_error(exc: Exception) -> HTTPException:
    from pawn_server.core.jobs import JobError  # noqa: PLC0415

    if isinstance(exc, JobError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


async def _create_job(cfg: Any, body: JobCreateRequest) -> dict:
    from pawn_server.core import jobs  # noqa: PLC0415
    from pawn_server.core.vault_tasks import new_task_id  # noqa: PLC0415

    job_id = (body.id or "").strip() or new_task_id()
    if body.kind == "ask":
        row = await jobs.create_ask_job(
            cfg,
            registry=_sallm_registry,
            job_id=job_id,
            instruction=body.instruction or "",
            note_path=body.note_path,
            selection=body.selection,
            context_paths=body.context_paths,
            context=body.context,
            conversation=body.conversation,
            model=(body.model or "").strip() or None,
            reasoning=(body.reasoning or "").strip() or None,
            route=(body.route or "").strip() or None,
        )
    elif body.kind == "push_note":
        row = await jobs.create_push_note_job(
            cfg,
            job_id=job_id,
            path=body.path or body.note_path or "",
            content=body.content or "",
            mode=body.mode,
            conversation=body.conversation,
        )
    elif body.kind == "research":
        row = await jobs.create_research_job(
            cfg,
            registry=_sallm_registry,
            question=body.question or body.instruction or "",
            url=(body.url or "").strip() or None,
            conversation=body.conversation,
            model=(body.model or "").strip() or None,
            job_id=job_id,
        )
    else:
        raise jobs.JobError(
            f"unknown job kind {body.kind!r} (use ask, push_note or research; uploads "
            "go to /v1/jobs/upload)",
            status_code=422,
        )
    return jobs.serialize_job(row)


@app.post("/v1/jobs", status_code=202, dependencies=[Depends(_require_token)])
async def job_create(body: JobCreateRequest, cfg: Any = Depends(_get_cfg)) -> JSONResponse:
    """Accept a background job. Always returns 202 with the job record."""
    try:
        job = await _create_job(cfg, body)
    except Exception as exc:
        raise _job_error(exc) from exc
    return JSONResponse(status_code=202, content=job)


@app.post("/v1/jobs/upload", status_code=202, dependencies=[Depends(_require_token)])
async def job_upload(
    file: UploadFile = File(...),
    conversation: Optional[str] = Form(default=None),
    note_path: Optional[str] = Form(default=None),
    index: bool = Form(default=False),
    job_id: Optional[str] = Form(default=None, alias="id"),
    cfg: Any = Depends(_get_cfg),
) -> JSONResponse:
    """Upload a file: audio is queued for transcribe-diarize, other files land in Pawn/Inbox/."""
    from pawn_server.core import jobs  # noqa: PLC0415
    from pawn_server.core.vault_tasks import new_task_id  # noqa: PLC0415

    data = await file.read()
    try:
        row = await jobs.create_upload_job(
            cfg,
            registry=_sallm_registry,
            job_id=(job_id or "").strip() or new_task_id(),
            filename=file.filename or "upload.bin",
            data=data,
            content_type=file.content_type,
            note_path=note_path,
            conversation=conversation,
            index=index,
        )
    except Exception as exc:
        raise _job_error(exc) from exc
    return JSONResponse(status_code=202, content=jobs.serialize_job(row))


@app.get("/v1/jobs", dependencies=[Depends(_require_token)])
async def job_list(
    conversation: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None, description="Comma-separated statuses"),
    limit: int = Query(default=50),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """List jobs newest first, optionally filtered by conversation / status."""
    from pawn_server.core import jobs  # noqa: PLC0415

    statuses = [s.strip() for s in (status or "").split(",") if s.strip()]
    return {
        "object": "list",
        "data": jobs.list_jobs(cfg, conversation=conversation, statuses=statuses, limit=limit),
    }


@app.get("/v1/jobs/events", dependencies=[Depends(_require_token)])
async def job_events_stream(request: Request, cfg: Any = Depends(_get_cfg)) -> StreamingResponse:
    """SSE stream of job updates (``event: job`` with the full job record)."""
    from pawn_server.core import jobs  # noqa: PLC0415
    from pawn_server.core.job_events import SHUTDOWN_EVENT, job_events  # noqa: PLC0415

    keepalive = float(getattr(cfg.api, "stream_keepalive_seconds", 10.0))
    queue = job_events.subscribe()

    async def _gen() -> AsyncIterator[str]:
        try:
            yield _sse_event("ready", {"subscribers": job_events.subscriber_count})
            while True:
                if job_events.closed or await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=keepalive)
                except asyncio.TimeoutError:
                    yield _SSE_KEEPALIVE
                    continue
                if event is SHUTDOWN_EVENT:
                    break
                job = await asyncio.to_thread(jobs.get_job, cfg, event["job_id"])
                if job is not None:
                    yield _sse_event("job", job)
                elif event.get("status") == "deleted":
                    yield _sse_event(
                        "job",
                        {
                            "id": event["job_id"],
                            "status": "deleted",
                            "kind": event.get("kind") or "ask",
                            "title": "",
                            "instruction": "",
                            "conversation": event.get("conversation") or "",
                            "approved": False,
                        },
                    )
        finally:
            job_events.unsubscribe(queue)

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=SSE_HEADERS)


_VAULT_POLL_MAX_SECONDS = 25.0


@app.get("/v1/sessions", dependencies=[Depends(_require_token)])
async def sessions_list(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    q: str = Query(default=""),
    needs_speakers: bool = Query(default=False),
    speaker: str = Query(default=""),
    date_from: str = Query(default="", alias="from"),
    date_to: str = Query(default="", alias="to"),
    sort: str = Query(default="recent"),
    has_analysis: Optional[bool] = Query(default=None),
    kind: str = Query(default="", pattern="^(|manual|ambient)$"),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Recent diarization sessions (plugin Sessions tab + capture picker)."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        page = await asyncio.to_thread(
            sessions_api.list_sessions_page,
            cfg,
            limit=limit,
            offset=offset,
            q=q,
            needs_speakers=needs_speakers,
            speaker=speaker,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            has_analysis=has_analysis,
            kind=kind,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "object": "list",
        "data": page["data"],
        "facets": page.get("facets") or {},
    }


def _lifecycle_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=getattr(exc, "status_code", 422), detail=str(exc))


@app.get("/v1/sessions/trash", dependencies=[Depends(_require_token)])
async def sessions_trash_list(cfg: Any = Depends(_get_cfg)) -> dict:
    """Sessions in the trash with their purge dates."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    rows = await asyncio.to_thread(lc.list_trash, cfg)
    return {"object": "list", "data": rows, "trash_days": lc.trash_days(cfg)}


@app.post("/v1/sessions/trash", dependencies=[Depends(_require_token)])
async def sessions_trash_bulk(body: SessionTrashRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Move several sessions to the trash."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    return await asyncio.to_thread(lc.trash_sessions, cfg, body.session_ids)


@app.post("/v1/sessions/trash/empty", dependencies=[Depends(_require_token)])
async def sessions_trash_empty(
    body: SessionEmptyTrashRequest, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Delete every trashed session for good."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    if body.confirm != "empty":
        raise HTTPException(status_code=422, detail='confirm must be "empty"')
    return await asyncio.to_thread(lc.empty_trash, cfg)


@app.patch("/v1/sessions/{session_id}", dependencies=[Depends(_require_token)])
async def sessions_patch(
    session_id: str, body: SessionPatchRequest, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Rename a session (display title only; the id never changes)."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    try:
        return await asyncio.to_thread(lc.set_title, cfg.db_dsn, session_id, body.title)
    except lc.SessionLifecycleError as exc:
        raise _lifecycle_error(exc) from exc


@app.delete("/v1/sessions/{session_id}", dependencies=[Depends(_require_token)])
async def sessions_trash(session_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Move a session to the trash (restorable for ``sessions.trash_days``)."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    try:
        return await asyncio.to_thread(lc.trash_session, cfg, session_id)
    except lc.SessionLifecycleError as exc:
        raise _lifecycle_error(exc) from exc


@app.post("/v1/sessions/{session_id}/restore", dependencies=[Depends(_require_token)])
async def sessions_restore(session_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Take a session out of the trash."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    try:
        return await asyncio.to_thread(lc.restore_session, cfg, session_id)
    except lc.SessionLifecycleError as exc:
        raise _lifecycle_error(exc) from exc


@app.delete("/v1/sessions/{session_id}/purge", dependencies=[Depends(_require_token)])
async def sessions_purge(
    session_id: str,
    confirm: str = Query(default=""),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Delete a session for good now. ``confirm`` must equal the session id."""
    from pawn_agent.core import session_lifecycle as lc  # noqa: PLC0415

    if confirm.strip() != session_id.strip():
        raise HTTPException(status_code=422, detail="confirm must equal the session id")
    try:
        return await asyncio.to_thread(lc.purge_session, cfg, session_id)
    except lc.SessionLifecycleError as exc:
        raise _lifecycle_error(exc) from exc


@app.get("/v1/sessions/{session_id}", dependencies=[Depends(_require_token)])
async def sessions_get(session_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Session detail with labels + gallery for the Train modal."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(sessions_api.get_session, cfg, session_id)
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get(
    "/v1/sessions/{session_id}/transcript",
    dependencies=[Depends(_require_token)],
)
async def sessions_transcript(
    session_id: str,
    words: bool = Query(default=False),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Merged transcript turns, captures and per-file offsets."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.session_transcript, cfg, session_id, words=words
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/audio-url",
    dependencies=[Depends(_require_token)],
)
async def sessions_audio_url(
    session_id: str,
    request: Request,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Signed same-origin audio URLs (the player cannot send a bearer token)."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.session_audio_urls, cfg, session_id, str(request.base_url)
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get("/v1/sessions/{session_id}/audio/{index}")
async def sessions_audio(
    session_id: str,
    index: int,
    request: Request,
    sig: str = Query(default=""),
    exp: int = Query(default=0),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
    cfg: Any = Depends(_get_cfg),
) -> StreamingResponse:
    """Proxy one session audio file, with HTTP Range. Bearer token or HMAC sig."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    token = str(getattr(cfg, "api_token", "") or "")
    bearer_ok = bool(token) and credentials is not None and credentials.credentials == token
    signed_ok = sessions_api.audio_signature_ok(token, session_id, index, exp, sig or None)
    if token and not bearer_ok and not signed_ok:
        if sig:
            # 403, not 401: an expired player link must not count toward the
            # auth-fail auto-ban. The client re-signs and resumes.
            raise HTTPException(status_code=403, detail="Audio link expired or invalid")
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")
    range_header = request.headers.get("range")
    try:
        status, mime, headers, chunks = await asyncio.to_thread(
            sessions_api.open_session_audio, cfg, session_id, index, range_header
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=str(exc), headers=exc.headers or None
        ) from exc
    return StreamingResponse(chunks, status_code=status, media_type=mime, headers=headers)


@app.get("/v1/media/{item_id}/cover")
async def media_cover(
    item_id: str,
    sig: str = Query(default=""),
    exp: int = Query(default=0),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
    cfg: Any = Depends(_get_cfg),
) -> Response:
    """A library item's artwork. Bearer token or a signed link."""
    from pawn_server.core import media  # noqa: PLC0415

    token = str(getattr(cfg, "api_token", "") or "")
    bearer_ok = bool(token) and credentials is not None and credentials.credentials == token
    if token and not bearer_ok and not media.signature_ok(token, f"cover:{item_id}", exp, sig):
        raise HTTPException(status_code=403 if sig else 401, detail="Cover link expired or invalid")
    try:
        data = await asyncio.to_thread(media.read_cover, cfg, item_id)
    except media.MediaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return Response(
        content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
    )


@app.get("/v1/media/{item_id}")
async def media_stream(
    item_id: str,
    request: Request,
    sig: str = Query(default=""),
    exp: int = Query(default=0),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
    cfg: Any = Depends(_get_cfg),
) -> StreamingResponse:
    """Stream a library item's audio (narration or uploaded track) with HTTP
    Range. Bearer token or a signed ``exp``/``sig`` link (docs/LIBRARY.md)."""
    from pawn_server.core import media  # noqa: PLC0415

    token = str(getattr(cfg, "api_token", "") or "")
    bearer_ok = bool(token) and credentials is not None and credentials.credentials == token
    signed_ok = media.signature_ok(token, item_id, exp, sig or None)
    if token and not bearer_ok and not signed_ok:
        if sig:
            # 403, not 401: an expired player link must not count toward the
            # auth-fail auto-ban. The assistant re-resolves and resumes.
            raise HTTPException(status_code=403, detail="Media link expired or invalid")
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")
    try:
        status, mime, headers, chunks = await asyncio.to_thread(
            media.open_media, cfg, item_id, request.headers.get("range")
        )
    except media.MediaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    headers["Cache-Control"] = "private, max-age=3600"
    return StreamingResponse(chunks, status_code=status, media_type=mime, headers=headers)


@app.post(
    "/v1/sessions/reidentify",
    status_code=202,
    dependencies=[Depends(_require_token)],
)
async def sessions_reidentify_bulk(
    body: BulkReidentifyRequest,
    background: BackgroundTasks,
    cfg: Any = Depends(_get_cfg),
) -> JSONResponse:
    """Reidentify many sessions. Returns a job id; work runs after the response."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        queued = await asyncio.to_thread(
            sessions_api.queue_bulk_reidentify,
            cfg,
            session_ids=body.session_ids,
            needs_speakers=body.needs_speakers,
            limit=body.limit,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    background.add_task(
        sessions_api.run_bulk_reidentify, cfg, queued["job_id"], queued["session_ids"]
    )
    return JSONResponse(status_code=202, content=queued)


@app.post("/v1/speakers", dependencies=[Depends(_require_token)])
async def speakers_create(body: CreateSpeakerRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Create (or return existing) Speakers gallery person."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(sessions_api.create_speaker, cfg, body.display_name)
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _schedule_reidentify(background: BackgroundTasks, cfg: Any, payload: dict) -> dict:
    """Start the bulk reidentify worker when a gallery write queued one."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    ids = list(payload.pop("_reidentify_ids", []) or [])
    job_id = payload.get("job_id")
    if job_id and ids:
        background.add_task(sessions_api.run_bulk_reidentify, cfg, str(job_id), ids)
    return payload


@app.get("/v1/speakers", dependencies=[Depends(_require_token)])
async def speakers_list(
    q: str = Query(default=""),
    include_inactive: bool = Query(default=False),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Gallery cards: counts, last seen, and the People note path when it exists."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            speakers_api.list_speakers, cfg, query=q, include_inactive=include_inactive
        )
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get("/v1/speakers/{speaker_id}", dependencies=[Depends(_require_token)])
async def speakers_get(speaker_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """One person, their enrollments, and the sessions that name them."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(speakers_api.speaker_detail, cfg, speaker_id)
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.patch("/v1/speakers/{speaker_id}", dependencies=[Depends(_require_token)])
async def speakers_patch(
    speaker_id: str,
    body: SpeakerPatchRequest,
    background: BackgroundTasks,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Rename, edit aliases or notes. Optionally queue reidentify for mapped sessions."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        payload = await asyncio.to_thread(
            speakers_api.update_speaker,
            cfg,
            speaker_id,
            **body.model_dump(exclude_unset=True),
        )
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return _schedule_reidentify(background, cfg, payload)


@app.delete("/v1/speakers/{speaker_id}", dependencies=[Depends(_require_token)])
async def speakers_deactivate(speaker_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Soft-deactivate a gallery person. Enrollments stay until removed."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(speakers_api.deactivate_speaker, cfg, speaker_id)
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.delete(
    "/v1/speakers/{speaker_id}/enrollments/{enrollment_id}",
    dependencies=[Depends(_require_token)],
)
async def speakers_delete_enrollment(
    speaker_id: str,
    enrollment_id: str,
    cfg: Any = Depends(_get_cfg),
) -> Response:
    """Drop one approved voiceprint."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        await asyncio.to_thread(speakers_api.delete_enrollment, cfg, speaker_id, enrollment_id)
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return Response(status_code=204)


@app.post("/v1/speakers/{speaker_id}/merge", dependencies=[Depends(_require_token)])
async def speakers_merge(
    speaker_id: str,
    body: SpeakerMergeRequest,
    background: BackgroundTasks,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Move enrollments and session links onto another person, then deactivate."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        payload = await asyncio.to_thread(
            speakers_api.merge_speakers,
            cfg,
            speaker_id,
            body.into,
            reidentify=body.reidentify,
        )
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return _schedule_reidentify(background, cfg, payload)


@app.post("/v1/speakers/{speaker_id}/people", dependencies=[Depends(_require_token)])
async def speakers_people(speaker_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Create the People note when it is missing. An existing note is kept."""
    from pawn_server.core import speakers_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(speakers_api.ensure_people_note, cfg, speaker_id)
    except speakers_api.SpeakersApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/enroll",
    dependencies=[Depends(_require_token)],
)
async def sessions_enroll(
    session_id: str,
    body: SessionEnrollRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Approve a voiceprint from a session label centroid."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.enroll_session_speaker,
            cfg,
            session_id,
            speaker=body.speaker,
            from_label=body.from_label,
            force=body.force,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/reidentify",
    dependencies=[Depends(_require_token)],
)
async def sessions_reidentify(session_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Rematch session labels against the curated Speakers gallery."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(sessions_api.reidentify_session_api, cfg, session_id)
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/relabel",
    dependencies=[Depends(_require_token)],
)
async def sessions_relabel(
    session_id: str,
    body: SessionRelabelRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Display-only rename of a speaker label within one session."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.relabel_session_api,
            cfg,
            session_id,
            from_label=body.from_label,
            to_label=body.to_label,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/reprocess",
    status_code=202,
    dependencies=[Depends(_require_token)],
)
async def sessions_reprocess(
    session_id: str,
    body: SessionReprocessRequest,
    cfg: Any = Depends(_get_cfg),
) -> JSONResponse:
    """Queue rediarize (default) or full retranscribe for a session."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        result = await sessions_api.enqueue_session_reprocess(
            cfg,
            session_id,
            confirm=body.confirm,
            mode=body.mode,
            backend=body.backend,
            language=body.language,
            threshold=body.threshold,
            cross_file_threshold=body.cross_file_threshold,
            margin=body.margin,
            job_id=body.id,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return JSONResponse(status_code=202, content=result)


@app.post(
    "/v1/sessions/{session_id}/ignore",
    dependencies=[Depends(_require_token)],
)
async def sessions_ignore(
    session_id: str,
    body: SessionIgnoreRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Mark a local speaker label as ignored noise (or clear ignore)."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.ignore_session_speaker,
            cfg,
            session_id,
            from_label=body.from_label,
            ignore=body.ignore,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/speakers-trained",
    dependencies=[Depends(_require_token)],
)
async def sessions_speakers_trained(
    session_id: str,
    body: SessionSpeakersTrainedRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Mark the session as speaker-trained (suppresses needs-training badge)."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            sessions_api.set_speakers_trained,
            cfg,
            session_id,
            trained=body.trained,
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/sessions/{session_id}/extract",
    dependencies=[Depends(_require_token)],
)
async def sessions_extract(
    session_id: str,
    body: SessionExtractRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Re-run coworker item extract and/or people refresh for a session.

    Item extract includes vault ``## Annotations`` as user context. Replaces
    untriaged items for this session; triaged fingerprints stay suppressed.
    """
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        return await sessions_api.extract_session(
            cfg,
            session_id,
            items=bool(body.items),
            people=bool(body.people),
        )
    except sessions_api.SessionsApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get("/v1/captures", dependencies=[Depends(_require_token)])
async def captures_list(
    limit: int = Query(default=40, ge=1, le=200),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Recent capture notes under ``{agent_root}/Captures/``."""
    from pawn_server.core import captures  # noqa: PLC0415

    return {
        "object": "list",
        "data": await asyncio.to_thread(captures.list_captures, cfg, limit=limit),
    }


@app.get("/v1/captures/anchors", dependencies=[Depends(_require_token)])
async def captures_anchors(
    page_key: str = Query(default=""),
    site: str = Query(default=""),
    limit: int = Query(default=200, ge=1, le=200),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Reverse-lookup capture overlays (by page_key and/or site)."""
    from pawn_server.core import captures  # noqa: PLC0415

    try:
        data = await asyncio.to_thread(
            captures.list_anchors,
            cfg,
            page_key=page_key,
            site=site,
            limit=limit,
        )
    except captures.CaptureError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {"object": "list", "data": data}


@app.get("/v1/captures/collections", dependencies=[Depends(_require_token)])
async def captures_collections(cfg: Any = Depends(_get_cfg)) -> dict:
    """Existing collection folders under ``capture.enriched_dir`` (discovered)."""
    from pawn_server.core import captures  # noqa: PLC0415

    return {
        "object": "list",
        "data": await asyncio.to_thread(captures.list_collections, cfg),
    }


@app.post("/v1/captures", dependencies=[Depends(_require_token)])
async def captures_save(body: CaptureSaveRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Append ordered text/image snippets to a vault note."""
    from pawn_server.core import captures  # noqa: PLC0415
    from pawn_server.core.jobs import create_capture_enrich_job  # noqa: PLC0415

    try:
        result = await asyncio.to_thread(
            captures.save_snippets,
            cfg,
            target=body.target.model_dump(),
            snippets=[s.model_dump() for s in body.snippets],
        )
    except captures.CaptureError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    job_ids: list[str] = []
    if result.get("enrich"):
        for path in list(result.get("enrich_paths") or []):
            try:
                row = await create_capture_enrich_job(
                    cfg,
                    registry=get_sallm_registry(),
                    path=path,
                )
                job_ids.append(row.id)
            except Exception as exc:
                logger.warning("capture enrich enqueue failed for %s: %s", path, exc)
        result = {**result, "jobs": job_ids}
    return result


@app.get("/v1/planner/day", dependencies=[Depends(_require_token)])
async def planner_day(
    date: str = Query(default=""),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Merged day timeline: events, sessions, items, link suggestions."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(planner.build_day, cfg, date or "")
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post("/v1/planner/sync", dependencies=[Depends(_require_token)])
async def planner_sync(
    days: int = Query(default=0, ge=0, le=28),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Mirror the Outlook calendar into event notes through the browser
    extension's connector (docs/CONNECTORS.md). Waits for the browser."""
    from pawn_server.core.connectors import ConnectorError  # noqa: PLC0415
    from pawn_server.core.connectors import calendar_sync  # noqa: PLC0415

    try:
        report = await asyncio.to_thread(calendar_sync.sync, cfg, days=days or None)
    except ConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {**report, "text": calendar_sync.describe_sync(report)}


@app.get("/v1/planner/events", dependencies=[Depends(_require_token)])
async def planner_events_list(
    date_from: str = Query(default="", alias="from"),
    date_to: str = Query(default="", alias="to"),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """List planner events in an inclusive local-date range."""
    from pawn_server.core import planner  # noqa: PLC0415

    rows = await asyncio.to_thread(planner.list_events, cfg, date_from=date_from, date_to=date_to)
    return {"object": "list", "data": rows}


@app.get("/v1/planner/range", dependencies=[Depends(_require_token)])
async def planner_range(
    date_from: str = Query(alias="from"),
    date_to: str = Query(alias="to"),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Merged timelines for an inclusive local-date range (14 days max)."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(planner.build_range, cfg, date_from, date_to)
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post("/v1/planner/events", dependencies=[Depends(_require_token)])
async def planner_events_create(body: PlannerEventRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Create or upsert a ``pawn: event`` note."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            planner.upsert_event,
            cfg,
            title=body.title,
            start=body.start or "",
            end=body.end or "",
            source=body.source or "manual",
            source_url=body.source_url or "",
            attendees=list(body.attendees or []),
            topics=list(body.topics or []),
            organizer=body.organizer or "",
            location=body.location or "",
            meeting_url=body.meeting_url or "",
            session_id=body.session_id or "",
            body=body.body or "",
            event_id=body.id or "",
        )
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.patch(
    "/v1/planner/events/{event_id}",
    dependencies=[Depends(_require_token)],
)
async def planner_events_patch(
    event_id: str,
    body: PlannerEventPatch,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Partially update one event note. Prep, snippets and extra frontmatter stay."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            planner.update_event,
            cfg,
            event_id,
            **body.model_dump(exclude_unset=True),
        )
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/planner/events/{event_id}/link",
    dependencies=[Depends(_require_token)],
)
async def planner_events_link(
    event_id: str,
    body: PlannerLinkRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Link or unlink a diarization session on an event."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            planner.link_event,
            cfg,
            event_id,
            session_id=body.session_id,
        )
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.delete(
    "/v1/planner/events/{event_id}",
    dependencies=[Depends(_require_token)],
)
async def planner_events_delete(
    event_id: str,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Delete one planner event note from the vault."""
    from pawn_server.core import planner  # noqa: PLC0415

    try:
        return await asyncio.to_thread(planner.delete_event, cfg, event_id)
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post(
    "/v1/planner/events/{event_id}/prep",
    dependencies=[Depends(_require_token)],
    status_code=202,
)
async def planner_events_prep(
    event_id: str,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Enqueue an LLM meeting_prep job for one event (202)."""
    from pawn_server.core import planner  # noqa: PLC0415
    from pawn_server.core.jobs import create_meeting_prep_job, serialize_job  # noqa: PLC0415

    try:
        ev = await asyncio.to_thread(planner.find_event_by_id, cfg, event_id)
    except planner.PlannerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    try:
        row = await create_meeting_prep_job(
            cfg,
            registry=get_sallm_registry(),
            event_id=str(ev.get("id") or event_id),
            path=str(ev.get("path") or ""),
        )
    except Exception as exc:
        from pawn_server.core.jobs import JobError  # noqa: PLC0415

        if isinstance(exc, JobError):
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        raise
    return serialize_job(row)


@app.post("/v1/captures/file", dependencies=[Depends(_require_token)])
async def captures_file(body: CaptureFileRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """File (or ignore) a research capture inbox note."""
    from pawn_server.core import captures  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            captures.file_capture,
            cfg,
            path=body.path,
            collection=body.collection or "",
            entity=body.entity or "",
            tags=list(body.tags or []),
            ignore=bool(body.ignore),
        )
    except captures.CaptureError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.delete(
    "/v1/captures/snippets/{snippet_id}",
    dependencies=[Depends(_require_token)],
)
async def captures_delete_snippet(
    snippet_id: str,
    path: str = Query(..., description="Vault note that holds the snippet"),
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Remove one snippet block from a note (and its image asset when present)."""
    from pawn_server.core import captures  # noqa: PLC0415

    try:
        result = await asyncio.to_thread(
            captures.delete_snippet,
            cfg,
            snippet_id,
            path=path,
        )
    except captures.CaptureError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return result


@app.get("/v1/vault/events", dependencies=[Depends(_require_token)])
async def vault_events_poll(
    since: int = Query(default=0, ge=0),
    timeout: float = Query(default=_VAULT_POLL_MAX_SECONDS, ge=0, le=_VAULT_POLL_MAX_SECONDS),
) -> dict:
    """Long-poll vault writes from agent turns in this process.

    Returns immediately when an event newer than ``since`` is buffered.
    Otherwise waits up to ``timeout`` seconds (max 25). An empty ``events``
    list means the client should poll again. ``resync`` is set when the ring
    dropped events behind ``since``.
    """
    from pawn_server.core.vault_events import vault_events  # noqa: PLC0415

    return await vault_events.wait(since, timeout)


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(_require_token)])
async def job_get(job_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    from pawn_server.core import jobs  # noqa: PLC0415

    job = jobs.get_job(cfg, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def _approve(cfg: Any, job_id: str, result: Optional[str]) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.vault_tasks import approve_vault_task  # noqa: PLC0415

    try:
        store = vault_store_from_config(cfg)
    except Exception:
        store = None
    outcome = await approve_vault_task(
        cfg, job_id, registry=_sallm_registry, store=store, result_text=result
    )
    if outcome.error_code == "not_found":
        raise HTTPException(status_code=404, detail="Job not found")
    if outcome.error_code == "not_ready":
        raise HTTPException(status_code=409, detail=f"Job is {outcome.status}, not ready")
    if outcome.error_code == "index_failed":
        raise HTTPException(status_code=500, detail="Could not index into agent memory")
    return outcome


@app.post("/v1/jobs/{job_id}/approve", dependencies=[Depends(_require_token)])
async def job_approve(job_id: str, body: JobApproveRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Index an ``ask`` job's result into sallm memory and mark it done."""
    from pawn_server.core import jobs  # noqa: PLC0415

    job = jobs.get_job(cfg, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["kind"] != "ask":
        raise HTTPException(status_code=409, detail="Only ask jobs can be approved")
    await _approve(cfg, job_id, body.result)
    return jobs.get_job(cfg, job_id) or job


@app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(_require_token)])
async def job_cancel(job_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Stop tracking a running job and mark it blocked/cancelled."""
    from pawn_server.core import jobs  # noqa: PLC0415

    try:
        return await jobs.cancel_job(cfg, job_id)
    except Exception as exc:
        raise _job_error(exc) from exc


@app.delete("/v1/jobs/{job_id}", dependencies=[Depends(_require_token)])
async def job_delete(job_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Permanently remove a finished job (review/done/blocked)."""
    from pawn_server.core import jobs  # noqa: PLC0415

    try:
        return await jobs.delete_job(cfg, job_id)
    except jobs.JobError as exc:
        raise _job_error(exc) from exc


@app.post("/v1/jobs/delete", dependencies=[Depends(_require_token)])
async def jobs_delete(body: JobsDeleteRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Delete selected finished jobs, or flush all done/blocked history."""
    from pawn_server.core import jobs  # noqa: PLC0415

    try:
        return await jobs.delete_jobs(
            cfg,
            ids=body.ids,
            flush_terminal=body.flush_terminal,
        )
    except jobs.JobError as exc:
        raise _job_error(exc) from exc


@app.post("/v1/jobs/{job_id}/dismiss", dependencies=[Depends(_require_token)])
async def job_dismiss(job_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """Close a review ask job without indexing the result into memory."""
    from pawn_server.core import jobs  # noqa: PLC0415

    try:
        return await jobs.dismiss_job(cfg, job_id)
    except Exception as exc:
        raise _job_error(exc) from exc


@app.get("/v1/items", dependencies=[Depends(_require_token)])
async def items_list(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    kind: Optional[str] = None,
    q: Optional[str] = None,
    source_kind: Optional[str] = None,
    source_ref: Optional[str] = None,
    lane: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """List coworker inbox items, newest first.

    ``lane`` filters by admission lane (comma-separated: inbox, approvals,
    watch, ledger, feed); omitted means every lane.
    """
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    status_list: Optional[list[str]] = None
    single = status or None
    if statuses:
        raw = statuses.strip().lower()
        if raw in {"*", "all"}:
            status_list = None
            single = None
        else:
            status_list = [part.strip() for part in statuses.split(",") if part.strip()]
    elif not status:
        status_list = list(itemdb.OPEN_STATUSES)
    capped = min(max(1, limit), 200)
    start = max(0, offset)
    sk = (source_kind or "").strip() or None
    sr = (source_ref or "").strip() or None
    lanes = [part.strip() for part in (lane or "").split(",") if part.strip()] or None

    def _load() -> tuple[list, int]:
        rows = itemdb.list_items(
            cfg.db_dsn,
            status=single,
            statuses=status_list,
            kind=kind or None,
            q=q or None,
            source_kind=sk,
            source_ref=sr,
            lanes=lanes,
            limit=capped,
            offset=start,
        )
        total = itemdb.count_items(
            cfg.db_dsn,
            status=single,
            statuses=status_list,
            kind=kind or None,
            q=q or None,
            source_kind=sk,
            source_ref=sr,
            lanes=lanes,
        )
        _with_source_titles(cfg.db_dsn, rows)
        return rows, total

    rows, total = await asyncio.to_thread(_load)
    return {"items": rows, "total": total}


def _with_source_titles(dsn: str, rows: list[dict[str, Any]]) -> None:
    """Add ``source_title`` (latest analysis title) to session items, in place."""
    ids = sorted({r["source_ref"] for r in rows if r.get("source_kind") == "session"})
    if not ids:
        return
    try:
        from pawn_server.core.sessions_api import _load_analyses  # noqa: PLC0415

        analyses = _load_analyses(dsn, ids)
    except Exception as exc:
        logger.debug("item source titles skipped: %s", exc)
        return
    for r in rows:
        a = analyses.get(r.get("source_ref") or "") if r.get("source_kind") == "session" else None
        if a is not None and getattr(a, "title", None):
            r["source_title"] = str(a.title)


@app.post("/v1/items/delete", dependencies=[Depends(_require_token)])
async def items_delete(
    body: ItemsDeleteRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Delete selected items or all open items matching optional filters."""
    from pawn_agent.core.coworker.actions import delete_items  # noqa: PLC0415

    if not body.all_open and not body.ids:
        raise HTTPException(status_code=400, detail="Provide ids or all_open=true")
    # None = default open; [] = every status; else explicit list.
    status_filter: Optional[list[str]] = None
    if body.statuses is not None:
        raw = body.statuses.strip().lower()
        if raw in {"*", "all", ""}:
            status_filter = []
        else:
            status_filter = [part.strip() for part in body.statuses.split(",") if part.strip()]
    result = await delete_items(
        cfg,
        ids=body.ids,
        all_open=body.all_open,
        statuses=status_filter,
        kind=body.kind,
        q=body.q,
        registry=_sallm_registry,
    )
    return result


@app.post("/v1/planner/checks", dependencies=[Depends(_require_token)], status_code=201)
async def planner_check_create(body: PlannerCheckRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Add a check to a day (default today). Tick / move / drop it through
    ``POST /v1/items/{id}/action`` with ``done`` / ``check <date>`` / ``mute``."""
    from pawn_agent.core.coworker.checks import create_check  # noqa: PLC0415

    try:
        item = await asyncio.to_thread(
            create_check, cfg, body.text, body.date, source=body.source
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"item": item}


@app.post("/v1/items/bulk", dependencies=[Depends(_require_token)])
async def items_bulk(body: ItemsBulkRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Apply file, later, ignore, mute or unmute to many items (labels: bulk)."""
    from pawn_agent.core.coworker.actions import apply_bulk  # noqa: PLC0415

    if not body.ids:
        raise HTTPException(status_code=400, detail="Provide ids")
    try:
        return await apply_bulk(cfg, body.ids, body.action, body.arg, registry=_sallm_registry)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class ItemsExpireRequest(BaseModel):
    """Expire open items created before a date (Inbox "bankruptcy")."""

    before: str  # YYYY-MM-DD (local midnight) or an ISO datetime
    lanes: Optional[list[str]] = None


@app.post("/v1/items/expire", dependencies=[Depends(_require_token)])
async def items_expire(body: ItemsExpireRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Expire every open item created before ``before`` (default lanes: inbox,
    watch, fold, feed). Not a rejection: nothing is labelled. Undo with
    ``POST /v1/items/bulk`` ``{"action": "reopen", "ids": [...]}``."""
    from pawn_agent.core.coworker import admission  # noqa: PLC0415

    raw = (body.before or "").strip()
    try:
        if len(raw) == 10:
            local = datetime.strptime(raw, "%Y-%m-%d")
            before = admission.day_start(cfg, local.replace(hour=12, tzinfo=timezone.utc))
        else:
            before = datetime.fromisoformat(raw)
            if before.tzinfo is None:
                before = before.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"bad date {raw!r}") from exc
    ids = await asyncio.to_thread(admission.expire_before, cfg, before, lanes=body.lanes)
    return {"count": len(ids), "ids": ids}


@app.get("/v1/sources/muted", dependencies=[Depends(_require_token)])
async def sources_muted(cfg: Any = Depends(_get_cfg)) -> dict:
    """Muted sources, newest first."""
    from pawn_agent.core.coworker.mute import list_muted  # noqa: PLC0415

    return {"sources": await asyncio.to_thread(list_muted, cfg.db_dsn)}


@app.post("/v1/sources/mute", dependencies=[Depends(_require_token)])
async def source_mute(body: SourceMuteRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Mute a source: its items, observations and orphaned subjects go quiet."""
    from pawn_agent.core.coworker.mute import mute_source  # noqa: PLC0415

    ref = body.source_ref.strip()
    if not ref:
        raise HTTPException(status_code=400, detail="source_ref is required")
    out = await asyncio.to_thread(
        mute_source, cfg, body.source_kind.strip() or "session", ref, reason=body.reason or ""
    )
    return {"receipt": f"Muted {ref}: {out['items']} item(s).", "source": out}


@app.post("/v1/sources/unmute", dependencies=[Depends(_require_token)])
async def source_unmute(body: SourceMuteRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """Reverse a source mute."""
    from pawn_agent.core.coworker.mute import unmute_source  # noqa: PLC0415

    ref = body.source_ref.strip()
    out = await asyncio.to_thread(unmute_source, cfg, body.source_kind.strip() or "session", ref)
    if out is None:
        raise HTTPException(status_code=404, detail=f"{ref} is not muted")
    return {"receipt": f"Unmuted {ref}.", "source": out}


@app.get("/v1/items/{item_id}", dependencies=[Depends(_require_token)])
async def item_show(item_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """One inbox item by id or short id, whatever its status."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    def _load() -> Optional[dict[str, Any]]:
        item = itemdb.get_item(cfg.db_dsn, item_id)
        if item is not None:
            _with_source_titles(cfg.db_dsn, [item])
        return item

    item = await asyncio.to_thread(_load)
    if item is None:
        raise HTTPException(status_code=404, detail=f"No item {item_id}.")
    return item


@app.post("/v1/items/{item_id}/action", dependencies=[Depends(_require_token)])
async def item_action(
    item_id: str,
    body: ItemActionRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Apply file, task, todo, delete, later, ignore, mute, unmute, approve, or reject."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.core.coworker.actions import apply_action, delete_items  # noqa: PLC0415

    # Bulk-delete path is threaded (DB + S3); reuse it for single delete so a
    # slow vault round-trip cannot stall Matrix sync / long-poll SSE.
    if body.action == "delete":
        result = await delete_items(cfg, ids=[item_id], registry=_sallm_registry)
        receipt = (result.get("receipts") or ["Deleted."])[0]
    else:
        receipt = await apply_action(cfg, item_id, body.action, body.arg, registry=_sallm_registry)
    item = await asyncio.to_thread(itemdb.get_item, cfg.db_dsn, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=receipt)
    return {"receipt": receipt, "item": item}


class EmergenceLabelRequest(BaseModel):
    """A verdict on something Pawn extracted, or something it missed."""

    type: str
    text: str
    verdict: str = "missed"  # missed | accept | reject
    quote: Optional[str] = None
    source_ref: Optional[str] = None
    start_sec: Optional[float] = None
    target_id: Optional[str] = None


@app.post("/v1/emergence/labels", dependencies=[Depends(_require_token)])
async def emergence_label(
    body: EmergenceLabelRequest,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Record a label. ``missed`` marks a passage Pawn should have extracted."""
    from pawn_agent.core.emergence.labels import record_api_label  # noqa: PLC0415

    try:
        return await asyncio.to_thread(record_api_label, cfg, body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _public_subject(row: dict) -> dict:
    out = {k: v for k, v in row.items() if k != "centroid" and not k.startswith("_")}
    out["fields"] = {k: v for k, v in (row.get("fields") or {}).items() if not k.startswith("_")}
    for key in (
        "last_evidence_at",
        "state_at",
        "checked_at",
        "review_at",
        "created_at",
        "updated_at",
    ):
        if out.get(key) is not None and hasattr(out[key], "isoformat"):
            out[key] = out[key].isoformat()
    return out


@app.get("/v1/emergence/subjects", dependencies=[Depends(_require_token)])
async def emergence_subjects(
    kind: Optional[str] = None,
    status: Optional[str] = None,
    cfg: Any = Depends(_get_cfg),
) -> dict:
    """Threads, questions, decisions, commitments, predictions, hypotheses."""
    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

    kinds = [k for k in (kind or "").split(",") if k] or None
    statuses = [s for s in (status or "").split(",") if s] or None
    rows = await asyncio.to_thread(subj.list_subjects, cfg.db_dsn, kinds=kinds, statuses=statuses)
    return {"subjects": [_public_subject(r) for r in rows]}


@app.get("/v1/emergence/subjects/{subject_id}", dependencies=[Depends(_require_token)])
async def emergence_subject(subject_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    """One subject with its linked observations and history."""
    from datetime import datetime  # noqa: PLC0415

    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415

    row = await asyncio.to_thread(subj.get_subject, cfg.db_dsn, subject_id)
    if row is None:
        raise HTTPException(status_code=404, detail="no such subject")
    observations = await asyncio.to_thread(subj.subject_observations, cfg.db_dsn, subject_id)
    for o in observations:
        o.pop("embedding", None)
        for key in ("created_at", "linked_at"):
            if o.get(key) is not None:
                o[key] = o[key].isoformat()
    since = row.get("created_at") or datetime.min
    events = [
        {**e, "at": e["at"].isoformat()}
        for e in await asyncio.to_thread(subj.events_since, cfg.db_dsn, since)
        if e["subject_id"] == subject_id
    ]
    return {"subject": _public_subject(row), "observations": observations, "events": events}


class EmergenceStatusRequest(BaseModel):
    status: str
    # Where the verdict was given (labels record it): api | brainmap.
    surface: Optional[str] = None


@app.post("/v1/emergence/subjects/{subject_id}/status", dependencies=[Depends(_require_token)])
async def emergence_subject_status(
    subject_id: str, body: EmergenceStatusRequest, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Accept (``active``), drop (``dismissed``), close (``done``) a subject."""
    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415
    from pawn_agent.core.emergence.threads import USER_STATUSES  # noqa: PLC0415

    if body.status not in USER_STATUSES:
        raise HTTPException(
            status_code=400, detail=f"status must be one of {sorted(USER_STATUSES)}"
        )
    from pawn_agent.core.emergence.labels import record_subject_label  # noqa: PLC0415

    before = await asyncio.to_thread(subj.get_subject, cfg.db_dsn, subject_id)
    if before is None:
        raise HTTPException(status_code=404, detail="no such subject")
    row = await asyncio.to_thread(
        subj.set_status, cfg.db_dsn, subject_id, body.status, reason="api"
    )
    if row is None:
        raise HTTPException(status_code=404, detail="no such subject")
    if before["status"] != body.status:
        surface = body.surface if body.surface in {"api", "brainmap"} else "api"
        await asyncio.to_thread(record_subject_label, cfg, before, body.status, surface=surface)
    return {"subject": _public_subject(row)}


@app.get("/v1/emergence/provocations", dependencies=[Depends(_require_token)])
async def emergence_provocations(days: int = 14, cfg: Any = Depends(_get_cfg)) -> dict:
    """Recent provocations (shown and candidate) with verdicts."""
    from pawn_agent.core.emergence.provocations import list_recent  # noqa: PLC0415

    return {"provocations": await asyncio.to_thread(list_recent, cfg, days=days)}


class EmergenceVerdictRequest(BaseModel):
    verdict: str  # useful | wrong | not_now


@app.post("/v1/emergence/provocations/{short_id}/verdict", dependencies=[Depends(_require_token)])
async def emergence_verdict(
    short_id: str, body: EmergenceVerdictRequest, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Record a verdict on a provocation (and act on its subject)."""
    from pawn_agent.core.emergence.provocations import apply_verdict  # noqa: PLC0415

    return {"receipt": await asyncio.to_thread(apply_verdict, cfg, short_id, body.verdict)}


class EmergenceNightRequest(BaseModel):
    jobs: Optional[list[str]] = None


@app.post("/v1/emergence/night", status_code=202, dependencies=[Depends(_require_token)])
async def emergence_night(
    body: EmergenceNightRequest, background: BackgroundTasks, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Start the night shift now (all jobs, or the ones listed)."""
    from pawn_agent.core.emergence.night import JOBS, run_night  # noqa: PLC0415

    unknown = [j for j in body.jobs or [] if j not in JOBS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"unknown jobs: {unknown}")
    background.add_task(run_night, cfg, jobs=body.jobs)
    return {"started": body.jobs or "all"}


@app.post(
    "/v1/emergence/subjects/{subject_id}/council",
    status_code=202,
    dependencies=[Depends(_require_token)],
)
async def emergence_council(
    subject_id: str, background: BackgroundTasks, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Run the council (five personas + pre-mortem) on a decision."""
    from pawn_agent.core.emergence import subjects as subj  # noqa: PLC0415
    from pawn_agent.core.emergence.dream import council  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    row = await asyncio.to_thread(subj.get_subject, cfg.db_dsn, subject_id)
    if row is None or row["kind"] != "decision":
        raise HTTPException(status_code=404, detail="no such decision")
    background.add_task(council, cfg, vault_store_from_config(cfg), subject_id)
    return {"started": subject_id}


# ── Deprecated vault task aliases (plugin <= 0.1) ─────────────────────────────


def _legacy_status(job: dict) -> VaultTaskStatusResponse:
    return VaultTaskStatusResponse(
        task_id=job["id"],
        status=job["status"],
        result=job.get("result"),
        agent_run_id=job.get("agent_run_id"),
        error_code=job.get("error_code"),
    )


@app.post("/v1/vault/tasks", deprecated=True, dependencies=[Depends(_require_token)])
async def vault_task_create(
    body: VaultTaskCreateRequest, cfg: Any = Depends(_get_cfg)
) -> JSONResponse:
    """Deprecated alias: starts an ``ask`` job and returns 202 immediately."""
    try:
        job = await _create_job(
            cfg,
            JobCreateRequest(
                kind="ask",
                id=body.id,
                instruction=body.instruction,
                note_path=body.note_path,
                context=body.context,
                conversation=body.conversation,
            ),
        )
    except Exception as exc:
        raise _job_error(exc) from exc
    return JSONResponse(
        status_code=202,
        content={"task_id": job["id"], "status": "accepted", "message": "running in background"},
    )


@app.get(
    "/v1/vault/tasks/{task_id}",
    deprecated=True,
    response_model=VaultTaskStatusResponse,
    dependencies=[Depends(_require_token)],
)
async def vault_task_get(task_id: str, cfg: Any = Depends(_get_cfg)) -> VaultTaskStatusResponse:
    return _legacy_status(await job_get(task_id, cfg))


@app.post(
    "/v1/vault/tasks/{task_id}/approve",
    deprecated=True,
    response_model=VaultTaskStatusResponse,
    dependencies=[Depends(_require_token)],
)
async def vault_task_approve(
    task_id: str, body: JobApproveRequest, cfg: Any = Depends(_get_cfg)
) -> VaultTaskStatusResponse:
    return _legacy_status(await job_approve(task_id, body, cfg))


# ── Native streaming chat for the Pawn plugin ─────────────────────────────────


class PawnChatHooks:
    """Callbacks that let a caller persist a chat turn (portal mirror).

    Each hook returns extra ``(event, data)`` pairs to emit on the stream.
    The default implementation does nothing, so ``/v1/pawn/chat`` is
    unchanged.
    """

    async def on_user(self, message: str) -> list[tuple[str, dict]]:
        return []

    async def on_answer(
        self,
        content: str,
        *,
        run_id: Optional[str],
        written_files: list[str],
        extra_context: Optional[dict] = None,
    ) -> list[tuple[str, dict]]:
        return []


@app.post("/v1/pawn/chat", dependencies=[Depends(_require_token)])
async def pawn_chat(body: PawnChatRequest, cfg: Any = Depends(_get_cfg)) -> StreamingResponse:
    """SSE chat with typed events: ``progress``, ``answer``, ``job``, ``error``, ``done``.

    Context (active note, selection, extra notes) is structured; the server
    builds the agent prompt. ``background: true`` turns the message into an
    ``ask`` job instead of a live turn.
    """
    return StreamingResponse(
        pawn_chat_stream(body, cfg), media_type="text/event-stream", headers=SSE_HEADERS
    )


def pawn_chat_stream(
    body: PawnChatRequest,
    cfg: Any,
    hooks: Optional[PawnChatHooks] = None,
    *,
    source: str = "obsidian",
    board: Optional[str] = None,
    board_selection: Optional[list[str]] = None,
    item_task: Optional[str] = None,
) -> AsyncIterator[str]:
    """Validate *body* and return the SSE generator for one chat turn.

    With *item_task* (an item id; the portal's guided Task chat), every turn
    carries the item snapshot and runs with :class:`ItemTaskProfile`.

    With *board* (a board chat), every turn carries the board snapshot (the
    *board_selection* first), runs with :class:`BoardProfile`, and the ghosts
    the turn proposed are emitted as a ``board`` event.

    Shared by ``/v1/pawn/chat`` and the portal (``/v1/portal/chats/{id}/messages``).
    With *hooks*, the user turn and the answer are reported to the caller and
    vault keys written by the run are emitted as a ``files`` event.
    """
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.chat_context import (  # noqa: PLC0415
        NoteRef,
        build_chat_prompt,
        resolve_notes,
    )
    from pawn_server.core.progress import stream_turn  # noqa: PLC0415

    conversation = body.conversation.strip()
    message = body.message.strip()
    if not conversation or (not message and not body.images):
        raise HTTPException(status_code=422, detail="conversation and message are required")
    if not message and body.images:
        message = "Look at this image."
    loop = asyncio.get_running_loop()
    _schedule_idle_reset(loop, cfg.api_model_idle_timeout_minutes * 60)
    keepalive = float(getattr(cfg.api, "stream_keepalive_seconds", 10.0))

    async def _extra(pairs: list[tuple[str, dict]]) -> AsyncIterator[str]:
        for event, data in pairs:
            yield _sse_event(event, data)

    async def _answer(
        content: str,
        run_id: Optional[str] = None,
        written: Optional[list[str]] = None,
        proposals: Optional[list[dict]] = None,
        pulse_events: Optional[list[dict]] = None,
        skill_proposals: Optional[list[dict]] = None,
        workflow_actions: Optional[list[dict]] = None,
    ) -> AsyncIterator[str]:
        yield _sse_event("answer", {"content": content})
        if skill_proposals:
            yield _sse_event("skills", {"proposals": skill_proposals, "run_id": run_id})
        if workflow_actions:
            yield _sse_event("workflows", {"actions": workflow_actions, "run_id": run_id})
        if proposals:
            yield _sse_event("board", {"board": board, "proposals": proposals, "run_id": run_id})
        if pulse_events:
            yield _sse_event("pulses", {"events": pulse_events, "run_id": run_id})
        if hooks is not None:
            if written:
                yield _sse_event("files", {"paths": written, "run_id": run_id})
            extra_ctx: Optional[dict] = (
                {"board_proposals": [p["id"] for p in proposals]} if proposals else None
            )
            if pulse_events:
                extra_ctx = {**(extra_ctx or {}), "pulse_events": pulse_events}
            if skill_proposals:
                extra_ctx = {**(extra_ctx or {}), "skill_proposals": skill_proposals}
            if workflow_actions:
                extra_ctx = {**(extra_ctx or {}), "workflow_actions": workflow_actions}
            pairs = await hooks.on_answer(
                content, run_id=run_id, written_files=written or [], extra_context=extra_ctx
            )
            async for chunk in _extra(pairs):
                yield chunk

    async def _gen() -> AsyncIterator[str]:
        if hooks is not None:
            async for chunk in _extra(await hooks.on_user(message)):
                yield chunk
        if message == _RESET_SENTINEL:
            await _sallm_registry.reset(conversation, cfg.db_dsn)
            async for chunk in _answer("Session reset."):
                yield chunk
            yield _sse_event("done", {"conversation": conversation})
            return

        from pawn_agent.core.coworker.slash import resolve_chat_message  # noqa: PLC0415

        resolved = await resolve_chat_message(cfg, message, registry=_sallm_registry)
        if resolved.mode == "reply":
            _sallm_registry.note_exchange(conversation, message, resolved.text, cfg)
            async for chunk in _answer(resolved.text):
                yield chunk
            yield _sse_event("done", {"conversation": conversation})
            return
        agent_message = resolved.text if resolved.rewritten else message

        if body.background:
            context_paths = [n.path for n in body.context]
            try:
                job = await _create_job(
                    cfg,
                    JobCreateRequest(
                        kind="ask",
                        instruction=agent_message,
                        conversation=conversation,
                        note_path=body.active_note.path if body.active_note else None,
                        selection=body.selection,
                        context_paths=context_paths,
                        model=(body.model or "").strip() or None,
                        reasoning=(body.reasoning or "").strip() or None,
                        route=(body.route or "").strip() or None,
                    ),
                )
            except Exception as exc:
                yield _sse_event("error", {"message": str(exc)})
            else:
                yield _sse_event("job", job)
            yield _sse_event("done", {"conversation": conversation})
            return

        try:
            store = vault_store_from_config(cfg)
        except Exception:
            store = None
        active = (
            NoteRef(
                path=body.active_note.path,
                content=body.active_note.content,
                inline=body.active_note.inline,
            )
            if body.active_note
            else None
        )
        if active is not None:
            active = (await resolve_notes(store, [active]))[0]
        extra = await resolve_notes(
            store,
            [NoteRef(n.path, n.content, inline=n.inline) for n in body.context],
        )
        board_sections: list[tuple[str, str]] = []
        profile: Any = None
        if board:
            from pawn_agent.core.board_profile import BoardProfile  # noqa: PLC0415
            from pawn_server.core import boards as boards_mod  # noqa: PLC0415

            profile = BoardProfile(board)
            try:
                snap = await asyncio.to_thread(
                    boards_mod.snapshot, cfg, board, list(board_selection or [])
                )
                board_sections.append(("Board", snap))
            except Exception as exc:  # the turn still runs without the snapshot
                logger.warning("board snapshot failed for %s: %s", board, exc)
        elif item_task:
            from pawn_agent.core.coworker.tasks import item_snapshot  # noqa: PLC0415
            from pawn_agent.core.item_task_profile import ItemTaskProfile  # noqa: PLC0415

            profile = ItemTaskProfile(item_task)
            try:
                board_sections.append(
                    ("Item", await asyncio.to_thread(item_snapshot, cfg, item_task))
                )
            except Exception as exc:  # the turn still runs without the snapshot
                logger.warning("item snapshot failed for %s: %s", item_task, exc)
        if resolved.rewritten and not resolved.skill:
            prompt = agent_message
        else:
            # A skill command keeps the chat context (note, selection, board).
            prompt = build_chat_prompt(
                agent_message,
                active_note=active,
                selection=body.selection,
                context=extra,
                extra_sections=board_sections,
            )

        from pawn_agent.core.vision import (  # noqa: PLC0415
            MAX_CANDIDATE_IMAGES,
            ImageRejected,
            decode_chat_image,
            load_note_images,
        )

        try:
            decoded = [
                decode_chat_image(
                    filename=image.filename,
                    media_type=image.media_type,
                    data_base64=image.data_base64,
                    role=image.role,
                )
                for image in body.images[:MAX_CANDIDATE_IMAGES]
            ]
        except ImageRejected as exc:
            yield _sse_event("error", {"message": str(exc)})
            yield _sse_event("done", {"conversation": conversation})
            return
        questions = [image for image in decoded if image.role == "question"]
        supplied_context = [image for image in decoded if image.role == "context"]
        note_images: list = []
        if body.include_note_images and not supplied_context:
            note_pairs = []
            if active is not None:
                note_pairs.append((active.path, active.content))
            note_pairs.extend((note.path, note.content) for note in extra)
            note_images = await asyncio.to_thread(load_note_images, store, note_pairs)
        turn_images = (questions + supplied_context + note_images)[:MAX_CANDIDATE_IMAGES]

        async def _run(on_progress: Any) -> Any:
            return await run_agent_turn(
                cfg=cfg,
                registry=_sallm_registry,
                prompt=prompt,
                session_id=conversation,
                source=source,
                command="run",
                model=(body.model or "").strip() or None,
                reasoning=(body.reasoning or "").strip() or None,
                route=(body.route or "").strip() or None,
                on_progress=on_progress,
                images=turn_images or None,
                force_caption=bool(body.force_caption),
                voice=profile,
                pin_skill=resolved.skill or None,
            )

        from pawn_server.core.vault_events import vault_events  # noqa: PLC0415

        seq_before = vault_events.seq
        turn_started = datetime.now(timezone.utc).replace(tzinfo=None)
        turn_t0 = time.time()
        run_id: Optional[str] = None
        async for event, data in stream_turn(_run, keepalive_seconds=keepalive):
            if event == "keepalive":
                yield _SSE_KEEPALIVE
            elif event == "progress":
                yield _sse_event("progress", data)
            elif event == "error":
                logger.error("pawn chat error for %r: %s", conversation, data)
                yield _sse_event("error", {"message": data})
            elif event == "result":
                run_id = data.run_id
                written: list[str] = []
                if hooks is not None and run_id:
                    for ev in vault_events.snapshot(seq_before)["events"]:
                        if ev.get("run_id") == run_id:
                            written.extend(p for p in ev["paths"] if p not in written)
                proposals: list[dict] = []
                if board and run_id:
                    from pawn_server.core import boards as boards_mod  # noqa: PLC0415

                    try:
                        proposals = await asyncio.to_thread(
                            boards_mod.proposals_for_run, cfg.db_dsn, run_id
                        )
                    except Exception as exc:
                        logger.warning("board proposals not collected: %s", exc)
                pulse_events = await asyncio.to_thread(
                    _turn_pulse_events, cfg.db_dsn, conversation, turn_started
                )
                from pawn_agent.core import skill_proposals as _sp  # noqa: PLC0415

                skill_props = await asyncio.to_thread(
                    _sp.for_conversation, cfg, conversation, turn_t0
                )
                from pawn_server.core.browser import workflows as _wf  # noqa: PLC0415

                wf_actions = await asyncio.to_thread(
                    _wf.for_conversation,
                    cfg,
                    conversation,
                    datetime.fromtimestamp(turn_t0, timezone.utc),
                )
                async for chunk in _answer(
                    strip_tool_trail(data.response or ""),
                    run_id,
                    written,
                    proposals,
                    pulse_events,
                    skill_props,
                    wf_actions,
                ):
                    yield chunk
                # The answer is stored and shown; learning only holds the stream open.
                learning = _learn_from_turn(
                    cfg,
                    message,
                    source=source,
                    conversation=conversation,
                    run_id=run_id,
                    model=data.model,
                    since=datetime.fromtimestamp(turn_t0, timezone.utc),
                    hooks=hooks,
                )
                for _ in range(max(1, int(_LEARN_WAIT / keepalive))):
                    finished, _pending = await asyncio.wait({learning}, timeout=keepalive)
                    if finished:
                        break
                    yield _SSE_KEEPALIVE
                if learning.done() and not learning.cancelled() and learning.result():
                    yield _sse_event("learned", {"facts": learning.result(), "run_id": run_id})
        yield _sse_event("done", {"conversation": conversation, "run_id": run_id})

    # A caller that keeps the chat gets its answer even when nobody is watching.
    return _gen() if hooks is None else _outlive_client(_gen(), conversation)


#: Stored chat turns still running, by task (asyncio keeps only weak references).
_chat_turns: dict[asyncio.Task[None], str] = {}


def chat_turn_running(conversation: str) -> bool:
    """Whether a stored chat turn of *conversation* is still being worked on."""
    return conversation in _chat_turns.values()


def _outlive_client(events: AsyncIterator[str], conversation: str) -> AsyncIterator[str]:
    """Run *events* in its own task and return a stream that follows it.

    Closing the tab only drops the follower: the turn goes on, and its answer
    is stored by the hooks as if someone had been reading.
    """
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def _pump() -> None:
        try:
            async for chunk in events:
                queue.put_nowait(chunk)
        except Exception as exc:  # noqa: BLE001 - reported on the stream
            logger.exception("chat turn failed for %r", conversation)
            queue.put_nowait(_sse_event("error", {"message": str(exc)}))
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(_pump())
    _chat_turns[task] = conversation
    task.add_done_callback(lambda t: _chat_turns.pop(t, None))

    async def _follow() -> AsyncIterator[str]:
        while (chunk := await queue.get()) is not None:
            yield chunk

    return _follow()


# How long a chat stream stays open for the "Learned" chip; past it, the chip
# appears when the chat is opened again.
_LEARN_WAIT = 60.0
_LEARNERS: set[asyncio.Task] = set()


def _learn_from_turn(
    cfg: Any,
    message: str,
    *,
    source: str,
    conversation: str,
    run_id: Optional[str],
    model: Optional[str],
    since: datetime,
    hooks: Any = None,
) -> asyncio.Task:
    """Learn about the user from *message* in its own task (it outlives the stream).

    Its result is every change of the turn, those the agent made with ``about_me``
    included; they are stored on the answer so the chip survives a reload.
    """
    from pawn_agent.core import about_me  # noqa: PLC0415
    from pawn_agent.core.quality import is_system_conversation  # noqa: PLC0415

    async def _run() -> list[dict]:
        if is_system_conversation(conversation):
            return []  # "you always get this wrong" says nothing about the user
        await about_me.learn(
            cfg, message, source=source, conversation=conversation, run_id=run_id, model=model
        )
        try:
            facts = await asyncio.to_thread(about_me.for_conversation, cfg, conversation, since)
            if facts and hooks is not None and hasattr(hooks, "on_learned"):
                await hooks.on_learned(facts)
        except Exception as exc:  # noqa: BLE001 — the chip is optional
            logger.debug("learned facts not collected: %s", exc)
            return []
        return facts

    task = asyncio.create_task(_run())
    _LEARNERS.add(task)
    task.add_done_callback(_LEARNERS.discard)
    return task


def _turn_pulse_events(dsn: str, conversation: str, since: datetime) -> list[dict]:
    """Pulse changes the agent made during this turn (shown as cards under the answer)."""
    try:
        from pawn_server.core.pulses import list_events  # noqa: PLC0415

        events = list_events(dsn, conversation=conversation, since=since, actor="agent")
    except Exception as exc:  # noqa: BLE001 — no pulse tables yet
        logger.debug("pulse events not collected: %s", exc)
        return []
    return [
        {"id": e["id"], "pulse_id": e["pulse_id"], "kind": e["kind"], "text": e["text"]}
        for e in reversed(events)
    ]


def _voice_models(cfg: Any, requested: Optional[str]) -> list[str]:
    """Models a voice turn tries, in order: device pick, voice model, fallbacks.

    An empty first entry means "background default" (``run_agent_turn``
    resolves it). Unknown catalog ids are dropped, duplicates removed.
    """
    from pawn_agent.utils.model_catalog import catalog_model_or_none  # noqa: PLC0415

    devices = getattr(cfg, "devices", None)
    picked = (
        catalog_model_or_none(cfg, requested)
        if bool(getattr(devices, "allow_device_model", True))
        else None
    )
    voice_model = catalog_model_or_none(cfg, getattr(devices, "voice_model", None))
    chain: list[str] = []
    for model in [picked, voice_model, *(getattr(devices, "voice_fallback_models", None) or [])]:
        model = catalog_model_or_none(cfg, model)
        if model and model not in chain:
            chain.append(model)
    return chain or [""]


def _voice_model_label(cfg: Any, model: str) -> str:
    if model:
        return model
    from pawn_agent.utils.model_catalog import get_background_model  # noqa: PLC0415

    return get_background_model(cfg) or ""


@app.post("/v1/pawn/voice/session", dependencies=[Depends(_require_token)])
async def pawn_voice_session(body: VoiceSessionRequest, cfg: Any = Depends(_get_cfg)) -> dict:
    """The device's rolling voice conversation (resumed, or new after idle / ``new``)."""
    from pawn_server.core import voice_threads  # noqa: PLC0415

    devices = getattr(cfg, "devices", None)
    idle_s = float(getattr(devices, "session_idle_hours", 8.0)) * 3600.0
    lang = (body.lang or "it").strip().lower()[:5] or "it"
    try:
        view, resumed = await asyncio.to_thread(
            voice_threads.device_session,
            cfg.db_dsn,
            body.device_id.strip(),
            idle_s=idle_s,
            lang=lang,
            new=body.new,
        )
    except voice_threads.VoiceThreadError as exc:
        raise _voice_error(exc) from exc
    return {
        "conversation": view["conversation"],
        "resumed": resumed,
        "turns": view["turns"],
        "started_at": view["started_at"],
        "last_turn_at": view["last_turn_at"],
        "access": view["access"],
        "model": _voice_model_label(cfg, _voice_models(cfg, None)[0]),
    }


#: Voice turns being written to their thread (asyncio keeps only weak references).
_voice_recorders: set[asyncio.Task[None]] = set()


@app.post("/v1/pawn/voice", dependencies=[Depends(_require_token)])
async def pawn_voice(body: PawnVoiceRequest, cfg: Any = Depends(_get_cfg)) -> StreamingResponse:
    """SSE voice turn: ``progress``, ``answer`` (speakable text), ``error``, ``done``.

    Conversations must be namespaced ``voice:…`` so voice agents (built with a
    restricted tool surface and a spoken-style system prompt) never share an
    in-memory Agent with Obsidian / browser chats.
    """
    from pawn_agent.core.voice_profile import (  # noqa: PLC0415
        VOICE_NUDGE,
        VOICE_TOOL_NUDGE,
        VoiceProfile,
        bare_tool_call,
        parse_access,
        split_voice_reply,
        voice_answer_body,
    )
    from pawn_server.core.progress import stream_turn  # noqa: PLC0415

    conversation = body.conversation.strip()
    message = body.message.strip()
    if not conversation.startswith("voice:") or len(conversation) <= len("voice:"):
        raise HTTPException(status_code=400, detail="conversation must start with 'voice:'")
    if not message:
        raise HTTPException(status_code=422, detail="message is required")
    lang = (body.lang or "it").strip().lower()[:5] or "it"
    voice_devices = getattr(cfg, "devices", None)
    max_sentences = max(1, int(getattr(voice_devices, "voice_max_sentences", 6) or 6))
    max_chars = max(80, int(getattr(voice_devices, "voice_max_chars", 800) or 800))
    voice = VoiceProfile(access=parse_access(body.access), lang=lang, max_sentences=max_sentences)
    loop = asyncio.get_running_loop()
    _schedule_idle_reset(loop, cfg.api_model_idle_timeout_minutes * 60)
    keepalive = float(getattr(cfg.api, "stream_keepalive_seconds", 10.0))

    from pawn_agent.tools import drops_impl  # noqa: PLC0415
    from pawn_server.core import voice_threads  # noqa: PLC0415

    device_id = (body.device_id or "").strip() or None

    async def _gen() -> AsyncIterator[str]:
        if message == _RESET_SENTINEL:
            await _sallm_registry.reset(conversation, cfg.db_dsn)
            await asyncio.to_thread(voice_threads.end_thread, cfg.db_dsn, conversation)
            yield _sse_event("answer", {"content": "Ok."})
            yield _sse_event("done", {"conversation": conversation})
            return

        dropped = drops_impl.parse_voice_drop(message)
        if dropped is not None:
            # "nota: …" saves a quick drop without a model turn, so it also
            # works in locked (chat) access. See docs/plans/QUICK_DROP.md.
            try:
                from pawn_core import vault_config  # noqa: PLC0415

                receipt = await asyncio.to_thread(
                    drops_impl.ingest_drop,
                    cfg,
                    dropped,
                    source="voice",
                    device=device_id,
                    store=vault_config.vault_store_from_config(cfg),
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("pawn voice drop failed for %r: %s", conversation, exc)
                yield _sse_event("error", {"message": f"drop failed: {exc}"})
                yield _sse_event(
                    "done", {"conversation": conversation, "run_id": None, "access": voice.access}
                )
                return
            yield _sse_event(
                "answer",
                {
                    "content": drops_impl.drop_ack(lang, receipt["duplicate"]),
                    "access": voice.access,
                    "controls": [],
                },
            )
            yield _sse_event(
                "done", {"conversation": conversation, "run_id": None, "access": voice.access}
            )
            return

        from pawn_agent.tools import reminder_time  # noqa: PLC0415

        spoken = reminder_time.parse_voice_reminder(message) if dropped is None else None
        if spoken is not None:
            # "ricordami tra due ore di …" saves a reminder drop, no agent turn
            # (the time may still need the background model). docs/QUICK_DROP.md.
            try:
                from pawn_core import vault_config  # noqa: PLC0415

                _receipt, speak = await asyncio.to_thread(
                    drops_impl.ingest_reminder,
                    cfg,
                    spoken.body,
                    when=spoken.when_text,
                    source="voice",
                    device=device_id,
                    lang=lang,
                    store=vault_config.vault_store_from_config(cfg),
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("pawn voice reminder failed for %r: %s", conversation, exc)
                yield _sse_event("error", {"message": f"reminder failed: {exc}"})
                yield _sse_event(
                    "done", {"conversation": conversation, "run_id": None, "access": voice.access}
                )
                return
            yield _sse_event("answer", {"content": speak, "access": voice.access, "controls": []})
            yield _sse_event(
                "done", {"conversation": conversation, "run_id": None, "access": voice.access}
            )
            return

        async def _turn(prompt: str, model: str, on_progress: Any) -> Any:
            return await run_agent_turn(
                cfg=cfg,
                registry=_sallm_registry,
                prompt=prompt,
                session_id=conversation,
                model=model or None,
                source="voice",
                command="run",
                on_progress=on_progress,
                voice=voice,
            )

        async def _run_with(model: str, on_progress: Any) -> Any:
            result = await _turn(message, model, on_progress)
            body_text = voice_answer_body(result.response or "")
            if voice.access == "full" and bare_tool_call(body_text, voice.tools()):
                # The agent wrote the command as prose: nothing ran. Ask once for a run block.
                logger.info(
                    "pawn voice %r: bare tool command in answer, nudging once", conversation
                )
                result = await _turn(
                    VOICE_TOOL_NUDGE.get(lang[:2], VOICE_TOOL_NUDGE["en"]), model, on_progress
                )
            if not voice_answer_body(result.response or ""):
                # The agent stopped on tool results: ask once for the spoken answer.
                logger.info("pawn voice %r: no answer after tools, nudging once", conversation)
                result = await _turn(
                    VOICE_NUDGE.get(lang[:2], VOICE_NUDGE["en"]), model, on_progress
                )
            return result

        async def _run(on_progress: Any) -> Any:
            # Try the voice model, then each fallback. A failure only moves on
            # when nothing was answered yet (the turn raises before a result).
            last: Optional[BaseException] = None
            for idx, model in enumerate(models):
                if idx:
                    on_progress("fallback", {"text": f"Retrying with {model}…"})
                try:
                    result = await _run_with(model, on_progress)
                    used["model"] = _voice_model_label(cfg, model)
                    return result
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    logger.warning(
                        "pawn voice %r: model %r failed: %s",
                        conversation,
                        model or "(background)",
                        exc,
                    )
            assert last is not None
            raise last

        models = _voice_models(cfg, body.model)
        used: dict[str, str] = {"model": ""}
        reply: dict[str, Any] = {}

        async def _record(result: Any) -> None:
            speech, screen, _controls = reply["parts"]
            await asyncio.to_thread(
                voice_threads.record_turn,
                cfg,
                conversation,
                device_id=device_id,
                access=voice.access,
                lang=lang,
                user=message,
                answer=speech,
                display=screen or None,
                run_id=result.run_id,
                model=used["model"] or None,
            )
            if voice.access == "full":
                # Locked voice may be anyone in the room: nothing is learned there.
                from pawn_agent.core import about_me  # noqa: PLC0415

                about_me.learn_later(
                    cfg,
                    message,
                    source="voice",
                    conversation=conversation,
                    run_id=result.run_id,
                    model=result.model,
                )

        async def _run_and_record(on_progress: Any) -> Any:
            # The turn goes on when the assistant hangs up (timeout, lost
            # network), so it is recorded here, not in the stream: the answer
            # and what it did still reach the thread and the portal chat.
            result = await _run(on_progress)
            reply["parts"] = split_voice_reply(
                voice_answer_body(result.response or ""),
                lang[:2],
                max_sentences=max_sentences,
                max_chars=max_chars,
            )
            recorder = asyncio.create_task(_record(result))
            reply["recorder"] = recorder
            _voice_recorders.add(recorder)
            recorder.add_done_callback(_voice_recorders.discard)
            return result

        run_id: Optional[str] = None
        async for event, data in stream_turn(_run_and_record, keepalive_seconds=keepalive):
            if event == "keepalive":
                yield _SSE_KEEPALIVE
            elif event == "progress":
                yield _sse_event("progress", data)
            elif event == "error":
                logger.error("pawn voice error for %r: %s", conversation, data)
                yield _sse_event("error", {"message": data})
            elif event == "result":
                run_id = data.run_id
                logger.info(
                    "pawn voice %r: run %s access=%s model=%s",
                    conversation,
                    run_id,
                    voice.access,
                    used["model"] or "(background)",
                )
                speech, screen, controls = reply["parts"]
                answer: dict[str, Any] = {
                    "content": speech,
                    "access": voice.access,
                    "controls": controls,
                }
                if screen:
                    answer["display"] = screen
                yield _sse_event("answer", answer)
                await asyncio.shield(reply["recorder"])
        done: dict[str, Any] = {
            "conversation": conversation,
            "run_id": run_id,
            "access": voice.access,
        }
        if used["model"]:
            done["model"] = used["model"]
        yield _sse_event("done", done)

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=SSE_HEADERS)


def _voice_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=getattr(exc, "status_code", 422), detail=str(exc))


@app.get("/v1/pawn/voice/active", dependencies=[Depends(_require_token)])
async def pawn_voice_active(
    exclude_device: Optional[str] = None, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Newest voice conversation that another assistant can take over (or null)."""
    from pawn_server.core import voice_threads  # noqa: PLC0415

    window = float(getattr(getattr(cfg, "devices", None), "handoff_window_s", 600.0))
    thread = await asyncio.to_thread(
        voice_threads.active_thread, cfg.db_dsn, exclude_device=exclude_device, window_s=window
    )
    return {"thread": thread}


@app.post("/v1/pawn/voice/{conversation}/claim", dependencies=[Depends(_require_token)])
async def pawn_voice_claim(
    conversation: str, body: VoiceClaimRequest, cfg: Any = Depends(_get_cfg)
) -> dict:
    """Move a voice conversation to *device_id* ("continua qui"); access drops to chat."""
    from pawn_server.core import voice_threads  # noqa: PLC0415

    window = float(getattr(getattr(cfg, "devices", None), "handoff_window_s", 600.0))
    try:
        return await asyncio.to_thread(
            voice_threads.claim_thread, cfg.db_dsn, conversation, body.device_id, window_s=window
        )
    except voice_threads.VoiceThreadError as exc:
        raise _voice_error(exc) from exc


@app.post(
    "/v1/pawn/voice/access-requests",
    status_code=202,
    dependencies=[Depends(_require_token)],
)
async def pawn_voice_access_request(body: AccessRequestBody, cfg: Any = Depends(_get_cfg)) -> dict:
    """Ask the user's phone to approve full access for *device_id* (biometric)."""
    from pawn_server.core import voice_threads  # noqa: PLC0415

    try:
        return await asyncio.to_thread(
            voice_threads.create_access_request,
            cfg,
            body.device_id,
            conversation=body.conversation,
            minutes=body.minutes,
        )
    except voice_threads.VoiceThreadError as exc:
        raise _voice_error(exc) from exc


@app.get("/v1/pawn/voice/access-requests/{request_id}", dependencies=[Depends(_require_token)])
async def pawn_voice_access_status(request_id: str, cfg: Any = Depends(_get_cfg)) -> dict:
    from pawn_server.core import voice_threads  # noqa: PLC0415

    try:
        return await asyncio.to_thread(voice_threads.get_access_request, cfg.db_dsn, request_id)
    except voice_threads.VoiceThreadError as exc:
        raise _voice_error(exc) from exc


# ──────────────────────────────────────────────────────────────────────────────
# App factory
# ──────────────────────────────────────────────────────────────────────────────


def _apply_docs_enabled(enabled: bool) -> None:
    """Register or strip FastAPI docs / OpenAPI routes based on *enabled*."""
    app.router.routes = [
        route for route in app.router.routes if getattr(route, "path", None) not in _DOC_PATHS
    ]
    if enabled:
        app.openapi_url = "/openapi.json"
        app.docs_url = "/docs"
        app.redoc_url = "/redoc"
        app.setup()
    else:
        app.openapi_url = None
        app.docs_url = None
        app.redoc_url = None


def create_app(cfg: Any) -> FastAPI:
    """Initialise the FastAPI app with the given config and return it."""
    global _cfg, _cors_installed, _ip_guard_installed
    _cfg = cfg

    from pawn_server.core.ip_guard import (  # noqa: PLC0415
        IpGuardMiddleware,
        reset_counters,
    )

    reset_counters()
    enable_docs = bool(getattr(getattr(cfg, "api", None), "enable_docs", True))
    _apply_docs_enabled(enable_docs)

    origins = list(getattr(getattr(cfg, "api", None), "cors_origins", None) or [])
    # Always allow browser / Thunderbird extension pages (UUID origin per install).
    # Host permissions *should* bypass CORS, but Gecko still NetworkError's in
    # some builds when Access-Control-Allow-Origin is missing.
    if not _cors_installed:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_origin_regex=r"(?:moz-extension|chrome-extension)://.*",
            allow_methods=["*"],
            allow_headers=["*"],
        )
        _cors_installed = True

    if not _ip_guard_installed:
        app.add_middleware(IpGuardMiddleware, get_cfg=lambda: _cfg)
        _ip_guard_installed = True

    _mount_portal(cfg)
    return app


# The share page is public and shares an origin with the portal (and its token),
# so it may run only its own scripts and load nothing from elsewhere.
_SHARE_PAGES = ("/s", "/portal/share.html")
SHARE_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; media-src 'self'; font-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}


@app.middleware("http")
async def _share_page_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    if request.url.path in _SHARE_PAGES:
        response.headers.update(SHARE_PAGE_HEADERS)
    return response


def _mount_portal(cfg: Any) -> None:
    """Serve the built portal SPA at ``/portal`` (no-op until ``make portal``)."""
    from fastapi.responses import FileResponse  # noqa: PLC0415
    from fastapi.staticfiles import StaticFiles  # noqa: PLC0415

    if any(getattr(route, "path", None) == "/portal" for route in app.routes):
        return
    raw = getattr(getattr(cfg, "api", None), "portal_dir", "") or ""
    path = Path(raw)
    if not raw or not (path / "index.html").is_file():
        return
    share_page = path / "share.html"
    if share_page.is_file() and not any(getattr(r, "path", None) == "/s" for r in app.routes):
        app.add_api_route(
            "/s", lambda: FileResponse(share_page), methods=["GET"], include_in_schema=False
        )
    app.mount("/portal", StaticFiles(directory=str(path), html=True), name="portal")
