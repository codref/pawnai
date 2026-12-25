"""Shared configuration base for pawn_diarize and pawn_agent.

Both apps subclass :class:`PawnConfig` and add their own fields.
All common sections (models, device, s3, rag) are defined here so the
same ``pawnai.yaml`` drives both without duplicated parsing code.

Source priority (highest → lowest):
    1. Constructor kwargs (``AgentConfig(db_dsn=...)`` or ``DiarizeConfig(...)``)
    2. Environment variables (``PAWN_DB_DSN``, ``DATABASE_URL``,
       ``PAWN_MODELS__HF_TOKEN``, ``HF_TOKEN``, …)
    3. ``pawnai.yaml`` / ``pawnai.yml`` / ``.pawn-diarize.yml`` in cwd
    4. Dataclass defaults

Environment variable convention
--------------------------------
The prefix ``PAWN_`` plus double-underscore nesting maps to sections::

    PAWN_DB_DSN                   → db_dsn
    PAWN_MODELS__HF_TOKEN         → models.hf_token
    PAWN_MODELS__TRANSCRIPTION_BACKEND → models.transcription_backend
    PAWN_DEVICE__TYPE             → device.type
    DATABASE_URL                  → db_dsn  (legacy alias)
    HF_TOKEN                      → models.hf_token  (legacy alias, via validator)
"""

from __future__ import annotations

import logging
import os
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource

# ── Section models ─────────────────────────────────────────────────────────────


class ModelsConfig(BaseModel):
    """ML model identifiers and related settings."""

    transcription_model: str = "nvidia/parakeet-tdt-0.6b-v3"
    transcription_backend: Literal["nemo", "whisper"] = "nemo"
    whisper_model: str = "large-v3"
    # Anonymous "who spoke when" backend.  ``nemotron`` needs a recent NeMo
    # with nvidia/Nemotron-3-Diarization; ``pyannote`` is the safe default.
    diarization_backend: Literal["pyannote", "nemotron"] = "pyannote"
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    # Curated gallery voiceprints.  TitaNet is preferred; pyannote/embedding
    # remains available for installs that cannot load NeMo speaker models.
    embedding_model: str = "nvidia/speakerverification_en_titanet_large"
    hf_token: Optional[str] = None
    hf_cache_dir: Optional[str] = None  # override HF_HUB_CACHE; applies to all HF model downloads
    model_idle_timeout_minutes: float = 10.0
    tts_language: str = "en"  # BCP-47 code, e.g. "en", "it", "fr"
    tts_voice: str = "af_heart"  # Kokoro voice ID or OpenAI alias
    # "en": on /v1/audio/speech (the edge assistant's replies), English words
    # in non-English text are said as English (pawn_core.tts_mix). Kokoro only.
    tts_secondary_language: Optional[str] = None
    # Extra words always said in English / kept in the reply language, on top
    # of pawn_core/tts_mix_terms.txt (portal: Speech → word lists).
    tts_secondary_terms: list[str] = Field(default_factory=list)
    tts_native_terms: list[str] = Field(default_factory=list)
    tts_device: Optional[str] = (
        None  # None → fall back to global device.type; use "cpu" if CUDA unavailable
    )
    tts_idle_timeout_minutes: float = 10.0
    # sallama base URL (e.g. http://127.0.0.1:11434). When set,
    # transcription, Kokoro TTS, diarization and voiceprints run there
    # (pawn_core/speech_client.py) and this process loads no speech model.
    speech_server: Optional[str] = None
    # Where sallama runs speech requests (the X-Sallama-Device header):
    # auto (it picks by audio length and free GPU memory, the CPU last), cpu,
    # gpu, CUDA0 or CUDA1. speech_device is for batch work (session
    # transcription, diarization, voiceprints, narration), default cpu;
    # speech_device_interactive for the edge assistant, default auto.
    speech_device: str = "cpu"
    speech_device_interactive: str = "auto"

    @model_validator(mode="after")
    def _propagate_hf_settings(self) -> "ModelsConfig":
        """Mirror hf_token/hf_cache_dir → environment variables read by HF Hub."""
        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token
        elif not self.hf_token:
            # Fall back to env var so the field reflects what pyannote will use
            env_token = os.environ.get("HF_TOKEN")
            if env_token:
                object.__setattr__(self, "hf_token", env_token)
        if self.hf_cache_dir:
            os.environ["HF_HUB_CACHE"] = self.hf_cache_dir
        if self.speech_server:
            os.environ["PAWN_MODELS__SPEECH_SERVER"] = self.speech_server
        os.environ["PAWN_MODELS__SPEECH_DEVICE"] = self.speech_device or "cpu"
        os.environ["PAWN_MODELS__SPEECH_DEVICE_INTERACTIVE"] = self.speech_device_interactive or "auto"
        return self


class SpeakersConfig(BaseModel):
    """Curated Speakers gallery matching and enrollment policy.

    Runtime diarization never writes enrollments.  Training is an explicit
    ``speakers enroll`` step after a human confirms the span is correct.
    """

    # Accept a gallery hit only when cosine similarity clears this floor.
    identify_threshold: float = 0.7
    # A queue job may ask for its own threshold, but never below these floors:
    # under them the gallery names the wrong person, or two people become one.
    min_identify_threshold: float = 0.6
    min_cross_file_threshold: float = 0.45
    # Also require a clear gap vs the runner-up (reduces lookalike collisions).
    identify_margin: float = 0.05
    # Soft cap on approved enrollments per person (quality over quantity).
    max_enrollments_per_speaker: int = 5
    # Reject enrollment spans shorter than this (seconds).
    min_enrollment_seconds: float = 1.5
    # Pairwise cosine floor vs existing enrollments of the same person.
    min_enrollment_pairwise: float = 0.55
    # Ask in the Inbox who a voice is that keeps coming back without a name.
    ask_unknown_voices: bool = True
    # Hard-disabled: unknown speakers stay SPEAKER_XX until enrolled.
    auto_enroll: bool = False


class DeviceConfig(BaseModel):
    """Compute device selection."""

    type: Literal["auto", "cuda", "cpu"] = "auto"

    @property
    def resolved(self) -> str:
        """Return the concrete device string, resolving ``"auto"`` via torch."""
        if self.type != "auto":
            return self.type
        try:
            import torch  # noqa: PLC0415

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


class S3Config(BaseModel):
    """S3 / MinIO connection settings."""

    bucket: str
    endpoint_url: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    region: Optional[str] = None
    prefix: str = ""
    verify_ssl: bool = True
    path_style: bool = True


class VaultS3Config(BaseModel):
    """Dedicated S3 credentials for the Obsidian notes vault.

    Always separate from the top-level ``s3:`` queue/audio bucket. Env:
    ``PAWN_VAULT__S3__BUCKET``, ``PAWN_VAULT__S3__ACCESS_KEY``, etc.
    """

    bucket: str = ""
    endpoint_url: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    region: Optional[str] = None
    prefix: str = ""
    verify_ssl: bool = True
    path_style: bool = True


class VaultConfig(BaseModel):
    """Markdown notes vault on a dedicated S3 bucket (Obsidian Sync Engine)."""

    s3: VaultS3Config = Field(default_factory=VaultS3Config)
    agent_root: str = "Pawn"
    transcript_path_template: str = "{agent_root}/Transcripts/{date} {session_id}.md"
    analysis_path_template: str = "{agent_root}/Analyses/{session_id}.md"
    task_path_template: str = "{agent_root}/Tasks/{id}.md"
    notes_path_template: str = "{agent_root}/Notes/{title}.md"
    daily_note_path: Optional[str] = None
    auto_push_transcript: bool = False
    # When true, transcribe-diarize asks the background model to describe
    # screenshot changes. Set false (PAWN_VAULT__SCREENSHOT_VISION=false) to
    # keep the files and summarize later with session_screenshots --summarize.
    screenshot_vision: bool = True
    obsidian_vault_name: str = ""

    @property
    def bucket(self) -> str:
        """S3 bucket name (shortcut for ``s3.bucket``)."""
        return self.s3.bucket or ""

    @property
    def prefix(self) -> str:
        return self.s3.prefix or ""


class RagConfig(BaseModel):
    """Text embedding / RAG pipeline settings."""

    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dim: int = 1024
    embed_device: str = "cpu"
    embed_local_files_only: bool = True


class LoggingConfig(BaseModel):
    """Console log verbosity settings.

    Set ``level`` to one of: DEBUG, INFO, WARNING, ERROR, CRITICAL.
    """

    level: str = "WARNING"


# ── Shared base ────────────────────────────────────────────────────────────────

_YAML_CANDIDATES = [
    "pawnai.yaml",
    "pawnai.yml",
    ".pawn-diarize.yml",
    ".pawn-diarize.yaml",
]


class PawnConfig(BaseSettings):
    """Base settings shared by pawn_diarize and pawn_agent.

    Subclass this and add app-specific fields::

        class AgentConfig(PawnConfig):
            agent: AgentSection = AgentSection()
    """

    model_config = SettingsConfigDict(
        yaml_file=_YAML_CANDIDATES,
        yaml_file_encoding="utf-8",
        env_prefix="PAWN_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    db_dsn: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5433/pawnai",
        validation_alias=AliasChoices("PAWN_DB_DSN", "DATABASE_URL", "db_dsn"),
    )
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    speakers: SpeakersConfig = Field(default_factory=SpeakersConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    s3: Optional[S3Config] = None
    vault: VaultConfig = Field(default_factory=VaultConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        """Priority: init kwargs > env vars > pawnai.yaml > defaults."""
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
        )
