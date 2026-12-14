"""Configuration management for pawn_diarize.

Delegates to :class:`pawn_core.config.PawnConfig` (pydantic-settings) and
re-exports all names that existing callers depend on so no import sites need
to change.

Existing usage patterns that continue to work
---------------------------------------------
* ``AppConfig()``                         — returns a DiarizeConfig
* ``AppConfig(config_path="/my/cfg.yaml")`` — reads a custom YAML file
* ``from .config import TRANSCRIPTION_MODEL``  — backward-compat constant
* ``from .config import DEFAULT_DB_DSN``       — backward-compat constant
* ``from .config import HUGGINGFACE_TOKEN``    — backward-compat constant
* ``from .config import DEVICE_TYPE``          — backward-compat constant
* ``Config(db_dsn=...)``                  — lightweight DB helper for tests
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, ConfigDict
from pydantic_settings import SettingsConfigDict

from pawn_core.config import (  # noqa: F401
    DeviceConfig,
    ModelsConfig,
    PawnConfig,
    RagConfig,
    S3Config,
)


# ── pawn_diarize-specific section ─────────────────────────────────────────────


class DiarizeQueueConfig(BaseModel):
    """pawn-queue listener configuration for pawn-diarize jobs."""

    model_config = ConfigDict(extra="allow")

    bucket_name: str = "pawn-diarize-queue"


class DiarizeConfig(PawnConfig):
    """Full configuration for the pawn-diarize application."""

    model_config = SettingsConfigDict(
        yaml_file=["pawnai.yaml", "pawnai.yml", ".pawn-diarize.yml", ".pawn-diarize.yaml"],
        yaml_file_encoding="utf-8",
        env_prefix="PAWN_",
        env_nested_delimiter="__",
        extra="ignore",
        populate_by_name=True,
    )

    audio_dir: str = "audio/"
    diarize_queue: Optional[DiarizeQueueConfig] = None

    def get(self, key: str, default: object = None) -> object:
        """Dict-style accessor for backward compat with AppConfig().get(...)."""
        # Map flat legacy keys to nested attributes
        _flat_map = {
            "transcription_model": lambda: self.models.transcription_model,
            "transcription_backend": lambda: self.models.transcription_backend,
            "whisper_model": lambda: self.models.whisper_model,
            "diarization_model": lambda: self.models.diarization_model,
            "diarization_backend": lambda: self.models.diarization_backend,
            "embedding_model": lambda: self.models.embedding_model,
            "hf_token": lambda: self.models.hf_token,
            "model_idle_timeout_minutes": lambda: self.models.model_idle_timeout_minutes,
            "device": lambda: self.device.type,
            "db_dsn": lambda: self.db_dsn,
            "audio_dir": lambda: self.audio_dir,
            "s3": lambda: self.s3.model_dump() if self.s3 else None,
            "queue": lambda: self.diarize_queue.model_dump() if self.diarize_queue else None,
            "rag": lambda: self.rag.model_dump(),
            "speakers": lambda: self.speakers.model_dump(),
        }
        if key in _flat_map:
            value = _flat_map[key]()
            return value if value is not None else default
        return default

    def set(self, key: str, value: object) -> None:
        """No-op stub — pydantic models are immutable after init."""

    def get_s3_config(self) -> Optional[dict]:
        return self.s3.model_dump() if self.s3 else None

    def get_rag_config(self) -> Optional[dict]:
        return self.rag.model_dump()

    def get_queue_config(self) -> Optional[dict]:
        return self.diarize_queue.model_dump() if self.diarize_queue else None


# ── Backward-compat public API ────────────────────────────────────────────────

#: ``models.*`` fields the portal settings panel may change for this process
#: too (pawn-server merges the whole override file; see pawn_agent.utils.config).
PORTAL_SPEECH_FIELDS = ("speech_server", "speech_device", "speech_device_interactive")


def _portal_speech_overrides(config_path: Optional[str]) -> dict:
    """The speech fields set in ``{agent.sallm.state_dir}/settings.override.yaml``."""
    from pathlib import Path  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    def load(path: Path) -> dict:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            return {}
        return data if isinstance(data, dict) else {}

    candidates = [Path(config_path)] if config_path else [
        Path(n) for n in DiarizeConfig.model_config.get("yaml_file") or []
    ]
    raw = next((load(p) for p in candidates if p.is_file()), {})
    state = os.environ.get("PAWN_AGENT__SALLM__STATE_DIR") or (
        ((raw.get("agent") or {}).get("sallm") or {}).get("state_dir") or ".sallm"
    )
    state_dir = Path(str(state)).expanduser()
    if not state_dir.is_absolute():
        state_dir = (Path.cwd() / state_dir).resolve()
    models = load(state_dir / "settings.override.yaml").get("models") or {}
    return {k: models[k] for k in PORTAL_SPEECH_FIELDS if isinstance(models, dict) and k in models}


def _with_portal_overrides(cfg: DiarizeConfig, config_path: Optional[str]) -> DiarizeConfig:
    picked = _portal_speech_overrides(config_path)
    if not picked:
        return cfg
    # Re-validating runs ModelsConfig's validator, which exports the speech
    # settings to the environment that pawn_core.speech_client reads.
    models = ModelsConfig.model_validate({**cfg.models.model_dump(), **picked})
    return cfg.model_copy(update={"models": models})


def AppConfig(config_path: Optional[str] = None) -> DiarizeConfig:  # noqa: N802
    """Factory that mirrors the old ``AppConfig(config_path=...)`` call pattern.

    pydantic-settings accepts ``_yaml_file`` as an init kwarg to override the
    default YAML discovery list. The speech fields set in the portal
    (``models.speech_server`` and the two devices) apply here as well.
    """
    cfg = DiarizeConfig(_yaml_file=config_path) if config_path else DiarizeConfig()
    return _with_portal_overrides(cfg, config_path)


# Module-level constants consumed at import time by diarization.py, embeddings.py,
# queue_listener.py, and migrations/env.py.  Reading them from a singleton ensures
# they reflect the same pawnai.yaml that the rest of the app uses.
_defaults: DiarizeConfig = AppConfig()

DEFAULT_DB_DSN: str = _defaults.db_dsn
DIARIZATION_MODEL: str = _defaults.models.diarization_model
DIARIZATION_BACKEND: str = _defaults.models.diarization_backend
EMBEDDING_MODEL: str = _defaults.models.embedding_model
TRANSCRIPTION_MODEL: str = _defaults.models.transcription_model
TRANSCRIPTION_BACKEND: str = _defaults.models.transcription_backend
WHISPER_MODEL: str = _defaults.models.whisper_model
HUGGINGFACE_TOKEN: Optional[str] = _defaults.models.hf_token or os.getenv("HF_TOKEN")
DEVICE_TYPE: str = _defaults.device.type
HUGGINGFACE_TOKEN_STR: str = HUGGINGFACE_TOKEN or ""

# Legacy alias used by .github/copilot-instructions.md examples
CONFIG_FILE = "pawnai.yaml"


# ── Config helper (used by tests/test_core.py) ────────────────────────────────


class Config:
    """Lightweight database-configuration helper.

    Args:
        db_dsn: PostgreSQL DSN.  Defaults to :data:`DEFAULT_DB_DSN`.
    """

    def __init__(self, db_dsn: str = DEFAULT_DB_DSN) -> None:
        self.db_dsn = db_dsn

    def get_engine(self):
        """Return a SQLAlchemy engine and ensure tables exist."""
        from .database import get_engine, init_db  # noqa: PLC0415

        engine = get_engine(self.db_dsn)
        init_db(engine)
        return engine

    def ensure_paths_exist(self) -> None:
        """Initialise PostgreSQL tables (replaces legacy directory creation)."""
        self.get_engine()
