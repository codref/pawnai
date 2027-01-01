"""Configuration loader for pawn-agent.

Delegates to :class:`pawn_core.config.PawnConfig` (pydantic-settings) and adds
agent-specific sections.  All names exported here keep the same signatures they
had before so no import sites in tools/, core/, or tests need to change.

Config file schema (all keys optional)::

    db_dsn: postgresql+psycopg://postgres:postgres@localhost:5432/pawn_diarize

    models:
      transcription_model: nvidia/parakeet-tdt-0.6b-v3
      transcription_backend: nemo  # nemo | whisper

    agent:
      name: Bob
      anima: anima.md

      # User-owned compiled profiles (outside the repo). Optional.
      profiles_dir: ~/.config/pawn/profiles
      # Catalog id used when a turn does not name a model.
      default: ollama@gemma4:4b
      providers:
        ollama:
          base_url: http://localhost:11434/v1
          api_key: ollama
          models:
            - profile: gemma4-4b.yaml
              vision: true
        opencode:
          base_url: https://opencode.ai/zen/v1
          api_key: sk-...
          user_agent: pawn/1.0
          models:
            - profile: nemotron.yaml

      # Legacy single provider. Used only when ``providers`` is omitted.
      # The first of openai, anthropic, google, groq, mistral wins.
      openai:
        model: gpt-4o
        api_key: sk-...
        base_url: http://localhost:11434/v1

      # Durable sallm harness (SQLite + Lance memory). Chat model and profile
      # come from the catalog above; this section owns memory paths.
      sallm:
        state_dir: .sallm
        # Tool steps per turn. At soft_max_steps the agent is told to wrap
        # up and the user sees a progress note; at max_steps (hard stop) no
        # more tools run and the agent answers with what is done and left.
        soft_max_steps: 25
        max_steps: 60
        # Legacy profile when ``providers`` is omitted. Packaged large.yaml
        # is 10× token budgets. Set "" to use stock sallm ModelProfile limits.
        profile: large.yaml

      copilot:
        model: gpt-4.1

    rag:
      embed_model: Qwen/Qwen3-Embedding-0.6B
      embed_dim: 1024
      embed_device: cpu

    api:
      token: ""
      host: 0.0.0.0
      port: 8000
      model_idle_timeout_minutes: 10.0

    agent_queue:
      topic: pawn-agent-jobs
      consumer_name: pawn-agent-listener
      bucket_name: my-bucket

    diarize_queue:
      topic: audio-chunks
      consumer_name: pawn-diarize-listener
      bucket_name: my-bucket

    queue_producers:
      matrix:
        topic: matrix-jobs
        bucket_name: my-bucket

    matrix_bot:
      enabled: false
      homeserver_url: https://matrix.example.com
      user_id: "@pawn:example.com"
      user_token: "..."
      device_id: PAWNBOT01
      device_name: pawn-matrix
      store_path: .matrix-store
      command_prefix: "!pawn"
      inviters:
        - "@you:example.com"
      progress_updates: true
      progress_reactions: true
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr
from pydantic_settings import SettingsConfigDict

from pawn_core.config import (  # noqa: F401
    LoggingConfig,
    PawnConfig,
    RagConfig,
    S3Config,
    VaultConfig,
)

# ── Agent-specific section models ─────────────────────────────────────────────


class AgentProviderConfig(BaseModel):
    """Legacy single-provider block (``agent.openai`` and the other named keys).

    Ignored when ``agent.providers`` is set. ``fast_model`` is not a field;
    leftover yaml keys are dropped.
    """

    model: str = "gpt-4o"
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class ProviderModelConfig(BaseModel):
    """One compiled profile offered by a provider.

    With ``fetch_models`` on the provider, an entry only overrides what the
    server reports for that model, and ``profile`` may be left out.
    """

    profile: str = ""
    # Wins over the profile ``target_model`` when set.
    model: Optional[str] = None
    # Chat turns may attach images only when this is true.
    vision: bool = False
    # Offer the model sallm's native ``run`` function (provider-side tool calling) instead of
    # describing tools only as text. Turn on for models trained on their own call format
    # (Qwen / Bonsai / Neutrino) that otherwise mix ``<tool_call>`` markup into ```run blocks.
    # None keeps the profile's ``budgets.native_run_tool``.
    native_tools: Optional[bool] = None
    # Optional price per 1M tokens (any currency) for the Usage & analytics page.
    price_input: Optional[float] = None
    price_output: Optional[float] = None


class LlmProviderConfig(BaseModel):
    """OpenAI-compatible endpoint plus the profiles served there."""

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    # Sent as the HTTP User-Agent. OpenCode asks outside clients to use their
    # own name, for example ``pawn/1.0``, instead of a library default.
    user_agent: Optional[str] = None
    # OpenRouter reasoning effort: none, low, medium, or high. Empty keeps the
    # profile default (low for DeepSeek V4.1 Flash).
    reasoning: Optional[str] = None
    # OpenRouter provider route: balanced, nitro, floor, or exacto.
    route: Optional[str] = None
    # Offer every chat model the server has installed (Sallama, Ollama, or any
    # server with /v1/models). ``models`` then only holds per-model overrides.
    fetch_models: bool = False
    # sallm profile for fetched models. Empty uses ``agent.sallm.profile``.
    profile: Optional[str] = None
    models: list[ProviderModelConfig] = Field(default_factory=list)


class CopilotConfig(BaseModel):
    """GitHub Copilot SDK sub-agent settings."""

    model: str = "claude-sonnet-4.6"
    backend: str = "copilot"
    base_url: Optional[str] = None
    api_key: str = "ollama"


class SallmSection(BaseModel):
    """``agent.sallm:`` — durable ReAct harness settings (not the chat model).

    The chat model, credentials, and compiled profile come from the model
    catalog (``agent.providers``). ``profile`` is only the legacy overlay
    used when that catalog is absent. This section owns memory paths and
    optional Tempo metrics.
    """

    # Directory for state.db + vectors/ (relative paths resolve from cwd).
    state_dir: str = ".sallm"
    # Hard stop: tool steps per turn before the agent must answer in plain
    # text (no more tools). Soft stop: after this many steps the agent is
    # nudged to wrap up and the user gets a progress note; 0 disables it.
    max_steps: int = 60
    soft_max_steps: int = 25
    # sallm CompiledProfile path (YAML/JSON). Relative names resolve from cwd
    # then ``pawn_agent/profiles/``. Default ``large.yaml`` = 10× budgets.
    # Empty string disables the overlay (stock ModelProfile limits).
    profile: Optional[str] = "large.yaml"
    # Observability off by default for the server; CLI may enable.
    otlp_endpoint: Optional[str] = None
    metrics_port: int = 0
    # Embedding defaults match sallm (local Ollama). Override when needed.
    embedding_model: str = "ollama/qwen3-embedding:0.6b"
    embedding_api_base: str = "http://localhost:11434"


class AboutMeConfig(BaseModel):
    """``agent.about_me`` — what the agent knows about the user (docs/PERSONA.md)."""

    enabled: bool = True
    # Learn from the user's own chat messages; off keeps the note but adds nothing.
    learn: bool = True
    # Share of the note that enters every prompt (~4 characters per token).
    prompt_chars: int = Field(default=2400, ge=200, le=12000)


class SelfSpaceConfig(BaseModel):
    """``agent.self_space`` — the agent's own note, ``{agent_root}/Self.md``."""

    # Off = paused: nothing is written and the carried part leaves the prompt.
    enabled: bool = True
    carry_chars: int = Field(default=1500, ge=0, le=6000)
    # Past this size older text moves to ``Self/{year-month}.md``.
    max_chars: int = Field(default=24000, ge=2000, le=200000)


class AgentSection(BaseModel):
    """Top-level ``agent:`` section."""

    name: str = "Bob"
    # Persona file; empty = the packaged pawn_agent/persona/core.md.
    anima: Optional[str] = None
    about_me: AboutMeConfig = Field(default_factory=AboutMeConfig)
    self_space: SelfSpaceConfig = Field(default_factory=SelfSpaceConfig)
    strip_thinking: bool = True
    # Directory of user-owned compiled profiles. Relative paths resolve from cwd.
    profiles_dir: Optional[str] = None
    # Catalog id (``provider@model``) for turns that do not name a model.
    default: Optional[str] = None
    providers: dict[str, LlmProviderConfig] = Field(default_factory=dict)
    # Catalog ids left out of the model pickers. They still run when named.
    hidden_models: list[str] = Field(default_factory=list)
    # One-shot model calls a turn starts (chat naming, tool summaries) run on that
    # turn's model instead of the background one, so a local server keeps one loaded.
    side_tasks_use_chat_model: bool = False
    openai: Optional[AgentProviderConfig] = None
    anthropic: Optional[AgentProviderConfig] = None
    google: Optional[AgentProviderConfig] = None
    groq: Optional[AgentProviderConfig] = None
    mistral: Optional[AgentProviderConfig] = None
    sallm: SallmSection = Field(default_factory=SallmSection)
    copilot: CopilotConfig = Field(default_factory=CopilotConfig)


class ApiSection(BaseModel):
    """``api:`` section — HTTP server settings."""

    token: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 8000
    model_idle_timeout_minutes: float = 10.0
    # Browser origins allowed by CORS (Obsidian desktop / mobile webviews).
    # Extension pages (moz-extension:// / chrome-extension://) are allowed via
    # allow_origin_regex in create_app — not listed here (UUID per install).
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "app://obsidian.md",
            "capacitor://localhost",
            "http://localhost",
            "http://127.0.0.1",
        ]
    )
    # Prepend the client's system message (e.g. obsidian-copilot's) as context.
    include_system_prompt: bool = False
    # Stream agent tool steps as ``reasoning_content`` deltas.
    stream_progress: bool = True
    # Seconds between SSE keep-alive comments while the agent works.
    stream_keepalive_seconds: float = 10.0
    # queue_producers target used for audio uploads (transcribe-diarize).
    upload_audio_target: str = "diarize"
    # Key prefix in the main ``s3:`` bucket where uploaded audio is staged.
    upload_s3_prefix: str = "uploads/obsidian"
    # Expose FastAPI /docs, /redoc, and /openapi.json. Disable when the port
    # is reachable from the internet — the schema reveals every endpoint.
    enable_docs: bool = True
    # IPs that skip brute-force tracking and blacklist checks (exact match).
    # IPv4-mapped IPv6 (::ffff:x.x.x.x) is normalised before comparison.
    whitelist_ips: list[str] = Field(default_factory=lambda: ["127.0.0.1", "::1"])
    # Auto-blacklist after repeated 401s or 404s inside a window.
    bruteforce_enabled: bool = True
    auth_fail_threshold: int = 10
    not_found_threshold: int = 40
    bruteforce_window_seconds: int = 300
    # None = permanent until removed via ``pawn-server blacklist``.
    blacklist_ttl_seconds: Optional[int] = None
    # Honour X-Forwarded-For / X-Real-IP only when the TCP peer is listed in
    # ``trusted_proxies``. Leave false when clients connect to pawn directly.
    trust_proxy: bool = False
    trusted_proxies: list[str] = Field(default_factory=lambda: ["127.0.0.1", "::1"])
    # Optional TLS for direct exposure (no reverse proxy). Both paths required.
    # Generate a self-signed pair with ``make ssl-cert`` (see Makefile).
    ssl_certfile: Optional[str] = None
    ssl_keyfile: Optional[str] = None
    # Built portal SPA (``make portal``); mounted at /portal when it exists.
    portal_dir: str = "portal/dist"


class MlflowSection(BaseModel):
    """``mlflow:`` section (top-level in pawnai.yaml)."""

    model_config = ConfigDict(populate_by_name=True)

    enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("PAWN_MLFLOW__ENABLED", "PAWN_AGENT_MLFLOW_ENABLED"),
    )
    tracking_uri: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("PAWN_MLFLOW__TRACKING_URI", "MLFLOW_TRACKING_URI"),
    )
    experiment: str = Field(
        default="pawn-agent",
        validation_alias=AliasChoices("PAWN_MLFLOW__EXPERIMENT", "MLFLOW_EXPERIMENT_NAME"),
    )


class AgentQueueConfig(BaseModel):
    """``agent_queue:`` section — pawn-queue listener for pawn-agent jobs."""

    model_config = ConfigDict(extra="allow")

    topic: str = "pawn-agent-jobs"
    consumer_name: str = "pawn-agent-listener"
    bucket_name: str = "my-bucket"


class AgentSchedulerConfig(BaseModel):
    """``agent_scheduler:`` section — durable pawn-agent run scheduler."""

    enabled: bool = True
    poll_interval_seconds: float = 30.0
    max_due_per_tick: int = 5
    default_timezone: str = "UTC"
    stale_fire_after_seconds: int = 3600
    allow_agent_auto_apply: bool = False


class QueueProducerConfig(BaseModel):
    """Single named producer target for the queue-publishing tool."""

    topic: str
    bucket_name: str
    producer_name: Optional[str] = None
    polling: Optional[dict] = None
    concurrency: Optional[dict] = None


class MatrixBotConfig(BaseModel):
    """``matrix_bot:`` section — inbound Matrix chatbot under ``pawn-server serve``."""

    enabled: bool = False
    homeserver_url: str = ""
    user_id: str = ""
    user_token: Optional[str] = None
    user_password: Optional[str] = None
    device_id: str = "PAWNBOT01"
    device_name: str = "pawn-matrix"
    store_path: str = ".matrix-store"
    command_prefix: str = "!pawn"
    inviters: list[str] = Field(default_factory=list)
    # Live status message edits while the agent ReAct loop runs.
    progress_updates: bool = True
    # Glanceable ⏳ / ✅ / ❌ reactions on the user's prompting message.
    progress_reactions: bool = True
    # Room for outbound ready-for-review alerts (Matrix notifier worker).
    notify_room_id: Optional[str] = None


class VaultWatcherConfig(BaseModel):
    """``vault_watcher:`` — poll vault task notes and enqueue agent runs."""

    enabled: bool = True
    poll_interval_seconds: float = 15.0
    max_claims_per_tick: int = 3
    matrix_target: str = "matrix"


class CoworkerAutonomyConfig(BaseModel):
    """``coworker.autonomy:`` — how far unattended follow-ups may go."""

    mode: str = "suggest_only"  # off | suggest_only | approve_writes | limited_act
    max_self_jobs_per_event: int = 3
    max_self_jobs_per_day: int = 20
    max_depth: int = 2
    # ``people_refresh`` allows unattended People/ note updates under limited_act.
    auto_actions: list[str] = Field(default_factory=lambda: ["research"])


class CoworkerPeopleConfig(BaseModel):
    """``coworker.people:`` — vault bios linked to the Speakers gallery.

    Person notes live under ``people_dir`` (vault root by default). Filename is
    always ``{speaker_id}.md`` so Obsidian wikilinks stay stable across renames.
    Writes go through dedicated people helpers (not free ``note_write``).
    """

    # When True, session_completed also runs speakers_refresh for gallery people.
    refresh_after_session: bool = True
    # After interactive chat turns, propose (never auto-write) durable person facts.
    refresh_after_chat: bool = False
    # Create a stub People/{id}.md when a gallery speaker appears in a session.
    create_stubs: bool = True
    # Allow topical tags on person notes when autonomy allows the write.
    auto_tags: bool = True


class TaskNotesConfig(BaseModel):
    """``tasknotes:`` — TaskNotes notes, pick-lists, and boards.

    Empty directory fields resolve under ``vault.agent_root`` as
    ``TaskNotes/Tasks``, ``TaskNotes/Views``, ``TaskNotes/Projects``, and
    ``TaskNotes/Proposals``. Those paths must stay inside the agent root.

    ``external_tasks_dir`` is read-only. It lets list/dedup see tasks the
    TaskNotes UI created in its own folder. Set it to ``""`` to skip that scan.

    ``display_name`` is how "me" is written on a task. When it is empty, the
    first of ``me`` or ``coworker.me`` is used, then ``Me``.
    ``timezone`` empty means ``coworker.timezone``.
    """

    tasks_dir: str = ""
    views_dir: str = ""
    projects_dir: str = ""
    proposals_dir: str = ""
    external_tasks_dir: str = "TaskNotes/Tasks"
    ident_tag: str = "task"
    default_status: str = "open"
    default_priority: str = "normal"
    timezone: str = ""
    display_name: str = ""
    me: list[str] = Field(default_factory=list)
    week_starts_on: int = 1
    max_items: int = 40


class CoworkerNotifyConfig(BaseModel):
    """``coworker.notify:`` — optional extra push transport (ntfy)."""

    ntfy_url: str = ""
    topic: str = ""
    token: str = ""


class CaptureConfig(BaseModel):
    """``capture:`` — browser research capture inbox and enrich.

    Collections are not declared here. They emerge as folders under
    ``enriched_dir`` when the enrich agent (or the user) files a capture.
    """

    inbox_dir: str = "{agent_root}/Captures/Inbox"
    enriched_dir: str = "{agent_root}/Research"
    entity_path_template: str = "{enriched_dir}/{collection}/{entity}.md"
    model: str = ""
    auto_enrich: bool = True
    auto_file: bool = False
    instructions: str = ""


DEFAULT_TRAIL_DENYLIST = [
    # Banking, payments, mail, sign-in and password pages: never recorded.
    "*bank*",
    "*.paypal.com",
    "paypal.com",
    "accounts.google.com",
    "mail.google.com",
    "outlook.live.com",
    "outlook.office.com",
    "outlook.office365.com",
    "outlook.cloud.microsoft",
    "login.microsoftonline.com",
    "login.live.com",
    "*.okta.com",
    "*.auth0.com",
    "appleid.apple.com",
    "*.1password.com",
    "*.bitwarden.com",
    "*.lastpass.com",
]


class WebTrailConfig(BaseModel):
    """``web_trail:`` — browsing history from the browser companion
    (docs/BROWSER_COMPANION.md#trail)."""

    # Off: the server refuses visits and page text (the extension stops sending).
    enabled: bool = True
    # Seconds on a page before its readable text is sent and indexed.
    dwell_text_s: int = 20
    # Delete visits (and pages left without visits) older than this. 0 = forever.
    retention_days: int = 0
    # Hosts never recorded: exact host, ``*.example.com`` (subdomains) or a glob.
    denylist: list[str] = Field(default_factory=lambda: list(DEFAULT_TRAIL_DENYLIST))
    # Readable text kept per page (and indexed for semantic search).
    max_text_chars: int = 20_000
    # Chunk and embed page text into knowledge_chunks (needs the embedding model).
    index: bool = True


class AnalyticsConfig(BaseModel):
    """``analytics:`` — the usage ledger behind Settings → Usage & analytics
    (docs/PORTAL.md#analytics)."""

    # Off: LLM and tool calls are not recorded (existing rows stay readable).
    enabled: bool = True
    # Delete ledger rows older than this. 0 = forever.
    retention_days: int = 365
    # Keep the conversation key on each row (off: rows carry only run ids).
    store_conversation: bool = True


class QualityConfig(BaseModel):
    """``quality:`` — evidence of agent turns, automatic checks, flags and
    System chats (docs/QUALITY.md)."""

    enabled: bool = True
    # Keep the steps of turns no issue uses for this long. 0 = forever.
    evidence_days: int = 14
    # See pawn_agent/core/quality/checks.py. Empty: only the user's flags.
    checks: list[str] = Field(
        default_factory=lambda: [
            "tool_syntax",
            "malformed",
            "empty",
            "step_limit",
            "tool_failing",
            "run_failed",
        ]
    )
    # System chats carry evidence from your chats and notes: refuse models that
    # do not run on this machine or its private network.
    local_only: bool = True


class SharingConfig(BaseModel):
    """``sharing:`` — expiring public links ("dead drops", docs/SHARING.md)."""

    # Off: no links can be created and every public route answers 404.
    enabled: bool = False
    # Pawn's public address (https://host:4000), used by share links and by the
    # links in notifications. Empty: share links use the portal's own origin and
    # notifications have no links.
    public_url: str = ""
    # Give Matrix notifications a dead drop without a password (inbox items,
    # morning and weekly notes, pulses, vault results), living this long.
    notify_drops: bool = False
    notify_ttl: str = "30d"
    # Lifetimes like ``1h``, ``7d``.
    default_ttl: str = "7d"
    max_ttl: str = "90d"
    allow_no_expiry: bool = False
    # Suggest a generated password for every new share.
    default_password: bool = True
    # Largest image, PDF or audio file one share may expose (MB).
    max_asset_mb: int = 300
    # Delete access-log rows older than this. 0 = forever.
    access_log_days: int = 90


class LibraryConfig(BaseModel):
    """``library:`` — saved web articles, tags, narrations (docs/LIBRARY.md)."""

    enabled: bool = True
    # Vault folder for library notes (one Markdown note per article).
    dir: str = "{agent_root}/Library"
    # Tag and summarise each saved article with the background model.
    auto_enrich: bool = True
    # Model for enrich and narration scripts. Empty uses the background model.
    model: str = ""
    # Narrate every saved article right away (off: on demand with Listen).
    auto_narrate: bool = False
    # Night shift: narrate the most relevant unread articles (relevance ≥ 0.5).
    auto_narrate_relevant: bool = False
    # Narration length in words (about 150 words a minute when spoken).
    narration_min_words: int = 300
    narration_max_words: int = 900
    # Voice per language code (``en``, ``it``, …): ``engine:voice`` such as
    # ``xtts:davide`` or ``kokoro:if_sara``; a plain value is a Kokoro voice.
    voices: dict[str, str] = Field(default_factory=dict)
    # Voice when a language has no entry above (``engine:voice``). Empty: Kokoro.
    default_voice: str = ""
    # Language of Listen narrations (``it``, ``en``, …). ``auto``: the article's
    # own language. Listen can override it per narration.
    narration_language: str = "auto"
    # Language of summaries and key points. ``auto``: the article's own language.
    summary_language: str = "auto"
    # Unread entries older than this many days show on the Stale shelf.
    stale_days: int = 30
    # Days between link checks of saved URLs (0: only on demand).
    check_interval_days: int = 7
    # Lifetime of signed media URLs handed to players and assistants (seconds).
    media_url_ttl_s: int = 43200
    # Largest audio upload accepted into the library (MB).
    max_upload_mb: int = 300


class PodcastIndexConfig(BaseModel):
    """``sources.podcast_index:`` — optional Podcast Index API credentials."""

    key: str = ""
    secret: str = ""


class SpotifyApiConfig(BaseModel):
    """``sources.spotify:`` — optional Spotify Web API app (client credentials).
    Without it the episode page's metadata is read instead."""

    client_id: str = ""
    client_secret: str = ""


class SourcesConfig(BaseModel):
    """``sources:`` — save what a link points to (docs/plans/SOURCES.md).

    A resolver finds the open copy behind a link (a podcast episode's RSS
    enclosure for a Spotify or Apple link) and saves it with its companions
    (show notes, chapters, transcript) into the library."""

    enabled: bool = True
    # Largest file one save downloads (MB). Episodes of 3–4 h are ~200 MB.
    max_download_mb: int = 1024
    # User-Agent for feed and page requests; empty uses Pawn's own (a browser UA
    # gets Spotify's JS shell without the episode's metadata).
    user_agent: str = ""
    # Seconds for one metadata request (pages, feeds, search APIs).
    timeout_s: float = 20.0
    podcast_index: PodcastIndexConfig = Field(default_factory=PodcastIndexConfig)
    spotify: SpotifyApiConfig = Field(default_factory=SpotifyApiConfig)


class XttsConfig(BaseModel):
    """``tts.xtts:`` — XTTS-v2 (coqui-tts), run in a short-lived worker per job."""

    enabled: bool = False
    # Coqui Public Model License (non-commercial). Required before XTTS runs.
    accept_license: bool = False
    # Python interpreter for the worker; empty uses the server's own.
    python: str = ""
    model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    # ``cuda``, ``cuda:1`` (second GPU) or ``cpu``.
    device: str = "cuda"
    # Built-in XTTS speaker used when no cloned voice is given.
    speaker: str = "Ana Florence"
    # Seconds before a worker job is killed.
    timeout_s: float = 1800.0


class TtsConfig(BaseModel):
    """``tts:`` — extra speech engines and cloned voices (docs/TTS.md).

    Kokoro stays configured under ``models.tts_*``."""

    # Cloned voice samples; empty → ``{state_dir}/voices``.
    voices_dir: str = ""
    xtts: XttsConfig = Field(default_factory=XttsConfig)


class LinkPreviewConfig(BaseModel):
    """``portal.link_preview:`` — web links in the portal open in a popup."""

    enabled: bool = True
    # Seconds to fetch a page's headers and metadata.
    timeout_s: float = 8.0
    # Also preview private/LAN addresses (off: the portal cannot probe the LAN).
    allow_private: bool = False


class PortalConfig(BaseModel):
    """``portal:`` — the chat-first web portal served at ``/portal``. See docs/PORTAL.md."""

    # Writable scratchpad root for portal-native notes and saved clips.
    scratch_dir: str = "{agent_root}/Scratch"
    recent_limit: int = 50
    default_chat_sort: str = "updated"
    # Full-text file index (portal search): seconds between vault reconcile
    # passes (0 disables the loop; portal writes still index immediately).
    index_interval_seconds: int = 300
    # Caption images with the background model when it is vision-enabled.
    index_images: bool = True
    # Skip extraction for files larger than this (bytes).
    index_max_bytes: int = 25_000_000
    # Extracting zip archives into the vault: most files, and most MB unpacked.
    unzip_max_files: int = 2000
    unzip_max_mb: int = 500
    # Let the background model name and tag chats (until the user edits them).
    auto_name: bool = True
    # Re-run auto-naming after this many new messages (0: first answer only).
    auto_name_every: int = 6
    # Drops: the background model proposes a thread/parent for each new drop.
    drops_nest: bool = True
    # Seconds between nesting passes (0 disables the loop).
    drops_interval_seconds: int = 20
    # Seconds between reminder checks: due "ricordami …" drops fire on an
    # assistant or the phone (0 disables reminders).
    reminders_interval_seconds: int = 30
    # Clicking a web link shows it in a popup (docs/PORTAL.md#link-preview).
    link_preview: LinkPreviewConfig = Field(default_factory=LinkPreviewConfig)


class SessionsConfig(BaseModel):
    """``sessions:`` — diarization session management (rename, trash)."""

    # Days a trashed session stays restorable before it is purged for good
    # (DB rows, vault transcript note, S3 audio). 0 purges on the next pass.
    trash_days: int = 30
    # Seconds between purge passes in ``pawn-server serve`` (0 disables the loop).
    purge_interval_seconds: int = 3600


class PlannerAlertsConfig(BaseModel):
    """``planner.alerts`` — prep and a ping before each timed event."""

    enabled: bool = True
    # Write ``## Prep`` this long before the start when it is missing. This is
    # one agent run per event; 0 turns it off and keeps the ping.
    prep_minutes: int = Field(default=30, ge=0, le=240)
    # Ping this long before the start (starred events use their focus_before).
    ping_minutes: int = Field(default=10, ge=1, le=120)
    # all timed events | people (with attendees, or starred) | starred
    only: Literal["all", "people", "starred"] = "all"
    # Seconds between checks (0 disables the loop).
    interval_seconds: int = Field(default=60, ge=0, le=600)


class PlannerConfig(BaseModel):
    """``planner:`` — day view event atoms (Outlook clip / manual)."""

    events_dir: str = "{agent_root}/Events"
    alerts: PlannerAlertsConfig = Field(default_factory=PlannerAlertsConfig)


class OutlookConnectorConfig(BaseModel):
    """``connectors.outlook`` — calendar mirror from Outlook on the web."""

    # Days mirrored from today (inclusive) by calendar_sync.
    sync_days: int = Field(default=7, ge=1, le=28)
    # Days (from today) whose meetings also get attendees and the join link
    # (each one is opened in the Outlook tab, so keep it small).
    detail_days: int = Field(default=2, ge=0, le=7)
    # Cron (coworker.timezone) for the background sync inside ``pawn-server
    # serve``; empty turns it off. It only runs while a browser lending the
    # ``connector`` tool is present.
    sync_cron: str = ""


class CopilotConnectorConfig(BaseModel):
    """``connectors.copilot`` — Microsoft 365 Copilot through its web page."""

    # off: copilot_ask refuses. auto: questions go out as the agent asks them
    # (the m365 skill only shares what the user asked to share).
    autonomy: str = "auto"
    # Longest wait for one answer.
    timeout_s: float = Field(default=180.0, ge=20.0, le=600.0)


class ConnectorsConfig(BaseModel):
    """``connectors:`` — typed site connectors run by the Pawn browser extension.

    See docs/CONNECTORS.md. The extension lends the user's own browser (their
    sign-ins) as a device offering the ``connector`` tool.
    """

    enabled: bool = True
    # Which browser runs connectors: auto (freshest extension device), or a
    # device name / id.
    device: str = "auto"
    outlook: OutlookConnectorConfig = Field(default_factory=OutlookConnectorConfig)
    copilot: CopilotConnectorConfig = Field(default_factory=CopilotConnectorConfig)


class DevicesConfig(BaseModel):
    """``devices:`` — phone bridge (pawn-assistant pushes context, runs tools).

    See docs/PHONE_BRIDGE.md.
    """

    # Phone events older than this are pruned (with their knowledge chunks).
    retention_days: int = 90
    # Event kinds whose text is embedded into knowledge_chunks (phone_<kind>).
    index_kinds: list[str] = Field(default_factory=lambda: ["sms", "notification", "call"])
    # Kinds fed to the coworker pipeline (needs coworker.enabled). Only received
    # SMS and missed calls qualify; empty (default) keeps the feature off.
    coworker_kinds: list[str] = Field(default_factory=list)
    # Max events accepted per ingest request.
    max_batch: int = 500
    # Map tiles for places maps (portal and app chats). Any XYZ template; the
    # default is OpenStreetMap's public server (fine for personal use).
    map_tile_url: str = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    map_attribution: str = "© OpenStreetMap contributors"
    # Live phone tool round trip budget (must stay under sallm's 60 s tool timeout).
    command_timeout_s: float = 45.0
    # Assistants (docs/ASSISTANTS.md). A presence report younger than this
    # counts when picking a device with ``--device auto``.
    presence_fresh_s: float = 600.0
    # A voice conversation idle for less than this can be taken over ("continua qui").
    handoff_window_s: float = 600.0
    # How long the phone has to approve a full-access request from another device.
    access_request_timeout_s: float = 60.0
    # Longest full-access grant a phone approval can give.
    access_max_minutes: int = 30
    # Wake-word clips and models; empty → ``{state_dir}/wake``.
    wake_dir: str = ""
    wake_clip_retention_days: int = 90
    wake_clip_max_bytes: int = 1_000_000
    wake_model_max_bytes: int = 20_000_000
    # Mirror voice turns into portal chats (folder ``Voice``).
    mirror_voice_to_portal: bool = True
    # Voice model (catalog id ``provider@model``); empty → background default.
    # Pick something fast: every spoken turn waits on it.
    voice_model: Optional[str] = None
    # Tried in order when a voice turn fails before it produced an answer.
    voice_fallback_models: list[str] = Field(default_factory=list)
    # Honour a ``model`` sent by the assistant (its own Brain setting).
    allow_device_model: bool = True
    # A device's voice session idle longer than this rolls over to a new one.
    session_idle_hours: float = 8.0
    # Spoken-answer budget per voice turn. Longer answers are not cut off: the
    # speech stops at a sentence boundary and the full text goes to the screen.
    voice_max_sentences: int = 6
    voice_max_chars: int = 800


class BrowseServerConfig(BaseModel):
    """``browse.server:`` — Pawn's own headless browser on the server.

    Chromium (Chrome for Testing) with the OpenCode Browse extension, driven by
    the ``browser`` worker in ``pawn-server serve``. Install and pair it once
    with ``pawn-server browser setup``. See docs/BROWSE.md.
    """

    enabled: bool = False
    # Everything the browser needs (Browse, Chromium, profile, logs); empty →
    # ``{state_dir}/browser``.
    dir: str = ""
    # Device name the worker registers; ``--device server`` picks it.
    device_name: str = "server"
    # Offer ``browse_act`` (click, fill, type in tabs opened for it). Off →
    # the server browser only reads.
    act: bool = True
    # Browse relay port; 0 → Browse's default (19988, or the next free one).
    # Set it when another Browse relay runs on this machine.
    relay_port: int = 0
    # ``headless`` (Chromium --headless=new) or an X display such as ``:0``.
    display: str = "headless"
    # Browser window "width,height" (headless defaults to a phone-sized
    # window, and sites then hide search boxes and menus).
    window_size: str = "1366,900"
    # Empty → a normal Chrome user agent for the installed version (headless
    # Chromium otherwise announces itself as HeadlessChrome).
    user_agent: str = ""
    # Extra Chromium flags.
    chrome_args: list[str] = Field(default_factory=list)
    # How often the worker checks for commands.
    poll_s: float = 0.5
    # Portal Browser tab (live view, docs/BROWSE.md "Logging in"):
    # ``on_demand`` restarts Chromium with a localhost-only DevTools port while
    # a viewer is connected and closes it again afterwards; ``always`` keeps
    # the port open (no restarts, tabs survive); ``off`` disables the tab.
    live_view: str = "on_demand"
    # End the live session after this long without input from the viewer.
    live_idle_s: float = 300.0
    # JPEG quality (1-100) of the streamed frames.
    live_quality: int = 70


class BrowseTorConfig(BrowseServerConfig):
    """``browse.tor:`` — a second server browser whose traffic all goes through Tor.

    Own profile, own relay, own device (``tor``); ``.onion`` addresses are
    routed to it. Install it with ``pawn-server browser setup --tor``. See
    docs/BROWSE.md#tor.
    """

    # Empty → ``{state_dir}/browser-tor``. Browse, Chromium and the extension
    # are shared with ``browse.server``.
    device_name: str = "tor"
    relay_port: int = 19998
    # The DevTools port (localhost) stays open: a restart would close Pawn's
    # tabs and take a while over Tor.
    live_view: str = "always"
    live_idle_s: float = 900.0
    # Port of the Tor that Pawn runs, on 127.0.0.1.
    socks_port: int = 19250
    # ``host:port`` of a Tor you run yourself; Pawn then starts none.
    external_socks: str = ""
    # Bridge lines (obfs4, webtunnel, snowflake, …) for networks that block Tor.
    bridges: list[str] = Field(default_factory=list)
    # Round trip budget; onion sites are slow. At most 135 (the tools' limit is 150).
    command_timeout_s: float = 120.0
    # Named onion sites (name → URL) for ``browser_open --site`` and the
    # portal's Tor start page. Only the user edits these.
    sites: dict[str, str] = Field(default_factory=dict)


class BrowseDownloadsConfig(BaseModel):
    """``browse.downloads:`` — files the user downloads in the portal's Browser tab."""

    # Largest file, checked while it arrives.
    max_mb: int = 500
    # A finished download nobody saved is deleted after this long.
    keep_hours: float = 24.0


class BrowsePulsesConfig(BaseModel):
    """``browse.pulses:`` — recipes run on a schedule (docs/BROWSE.md)."""

    # The pulse loop runs inside ``pawn-server serve`` next to the scheduler.
    enabled: bool = True
    poll_s: float = 30.0
    # Budget for one recipe run on the device.
    run_timeout_s: int = 60
    # Shortest interval a pulse may use.
    min_interval_s: int = 300
    # Script rewrites by the background model before giving up.
    max_repairs: int = 2
    # Failed runs in a row before the pulse pauses with an Item.
    pause_after_failures: int = 3
    # Runs in a row without a reachable browser before an Item says so.
    offline_alert_after: int = 6
    # Timezone for cron pulses; empty → agent_scheduler.default_timezone.
    timezone: str = ""
    # Shortest gap between two reactions (agent turns) of one subscription.
    react_min_interval_s: int = 1800


class BrowseConfig(BaseModel):
    """``browse:`` — web browsing through OpenCode Browse (docs/BROWSE.md)."""

    # Device used when a browser tool gets no ``--device``: a device name or id,
    # or ``auto`` (any device offering the tool, by presence).
    default_device: str = "server"
    # Browser round trip budget (must stay under sallm's 60 s tool timeout).
    command_timeout_s: float = 40.0
    # Budget for one page_agent_ask (write a question to a web assistant and
    # wait for its answer). That tool has its own longer tool timeout; at most 175.
    page_agent_timeout_s: float = 150.0
    # Page text returned to the model when the tool does not say otherwise.
    max_chars: int = 12000
    # Research jobs (``/research``, ``/v1/jobs`` kind research): page budget
    # and model (catalog id; empty → the background default).
    research_max_pages: int = 12
    research_model: Optional[str] = None
    server: BrowseServerConfig = Field(default_factory=BrowseServerConfig)
    tor: BrowseTorConfig = Field(default_factory=BrowseTorConfig)
    downloads: BrowseDownloadsConfig = Field(default_factory=BrowseDownloadsConfig)
    pulses: BrowsePulsesConfig = Field(default_factory=BrowsePulsesConfig)


class EdgeConfig(BaseModel):
    """``edge:`` — stateless model calls for desktop assistants (``/v1/pawn/edge/*``).

    The assistant asks here first and runs its own local models only when the
    server cannot answer. See docs/EDGE_PROTOCOL.md.
    """

    # Catalog id (``provider@model``) for intent parsing. Pick a small, fast
    # model that follows a JSON schema. Empty → devices.voice_model → background.
    intent_model: Optional[str] = None
    # Catalog id for streamed reply phrasing. Empty → intent_model chain.
    phrase_model: Optional[str] = None
    # Output cap for one intent reply (a small JSON object).
    intent_max_tokens: int = 96
    # Catalog id (``ollama@…``) of an Ollama decision model (kev, autotrust-jev,
    # nimble, …) for ``/decide``. Empty → refused unless the request names one.
    decide_model: Optional[str] = None
    # Options per Ollama call (its docs: 26 is safe). More are read in groups.
    decide_max_options: int = 26
    # faster-whisper size for command transcription: tiny | base | small | medium.
    asr_model: str = "small"
    asr_device: str = "auto"
    asr_compute_type: str = "int8"
    # Unload an idle edge Whisper model after this many minutes (0 = keep).
    asr_idle_minutes: float = 10.0


class BackupS3Config(BaseModel):
    """``backup.s3:`` — optional off-box copy of each finished archive."""

    bucket: str = ""
    prefix: str = "pawn-backups/"
    endpoint_url: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    region: Optional[str] = None
    verify_ssl: bool = True
    path_style: bool = True


class BackupIncludeConfig(BaseModel):
    """``backup.include:`` — which stores go into an archive."""

    db: bool = True
    vault: bool = True  # vault S3 bucket (notes, library, library media)
    # Podcast episodes saved from feeds (``{library.dir}/podcasts/``): large and
    # re-downloadable from the feed, so left out unless asked for.
    podcast_audio: bool = False
    audio: bool = True  # top-level ``s3:`` bucket (session audio, screenshots)
    state: bool = True  # ``agent.sallm.state_dir`` (chat memory, overrides, voices, wake)
    matrix_store: bool = True  # Matrix E2EE keys (``matrix_bot.store_path``)
    browser: bool = False  # ``{state_dir}/browser`` (Chromium + profile; re-creatable)
    secrets: bool = False  # the loaded pawnai.yaml (contains tokens)


class BackupConfig(BaseModel):
    """``backup:`` — full archives of Pawn's data (docs/BACKUP.md)."""

    # Cron loop inside ``pawn-server serve``. The CLI and the portal button work
    # either way.
    enabled: bool = False
    cron: str = "30 3 * * *"
    # Timezone for ``cron`` (empty falls back to ``agent_scheduler.default_timezone``).
    timezone: str = "UTC"
    # Where archives are written; empty → ``{state_dir}/backups``.
    dir: str = ""
    keep_last: int = 7
    # Remote retention; 0 → same as ``keep_last``.
    remote_keep_last: int = 0
    s3: BackupS3Config = Field(default_factory=BackupS3Config)
    # ``auto`` (pg_dump on PATH, then ``docker:pawn-diarize-postgres``), a path
    # to pg_dump, ``docker:<container>``, or ``copy`` (pure-Python COPY export).
    pg_dump: str = "auto"
    include: BackupIncludeConfig = Field(default_factory=BackupIncludeConfig)
    # Health warns when the last good backup is older than this.
    max_age_hours: int = 36


def _default_ttl_days() -> dict[str, int]:
    return {
        "open_question": 3,
        "decision": 2,
        "block": 5,
        "commitment": 7,
        "pulse": 2,
        "default": 7,
    }


class CoworkerInboxConfig(BaseModel):
    """``coworker.inbox:`` — expiry, resurfacing and the daily budget.

    See docs/COWORKER.md#expiry-and-the-daily-budget.
    """

    # Days an untouched item stays open, per kind (``default`` for the rest).
    # A commitment with an ISO ``due`` date lives until the day after it.
    ttl_days: dict[str, int] = Field(default_factory=_default_ttl_days)
    # Lanes whose items expire. Approvals and the ledger never do.
    expire_lanes: list[str] = Field(default_factory=lambda: ["inbox", "watch", "fold", "feed"])
    # Items admitted to the inbox lane per local day (0 = no cap). Over it, an
    # item goes below the fold unless it outscores the weakest one admitted
    # today, which then moves below the fold instead.
    daily_budget: int = 10
    # A topic mentioned this many times (resurfaced from expired or muted
    # items) is admitted even over budget.
    resurface_admit: int = 3
    # Knowledge-index distance for "the same topic came back" (0 = identical).
    resurface_max_distance: float = 0.3
    # Board view: the Today column turns amber past this many cards (a
    # nudge, not a block).
    today_limit: int = 5
    # Dropping a card on Watch snoozes it this many days (it comes back).
    watch_days: int = 7


class CoworkerConfig(BaseModel):
    """``coworker:`` — goal-driven inbox, briefings, and bounded autonomy."""

    enabled: bool = False
    goals_path: str = "Goals.md"
    items_dir: str = "Pawn/Items"
    # Which items keep a vault note under items_dir: ``all`` (every item, the
    # old behaviour), ``open`` (only open or planned items; a closed item's
    # note is removed and comes back if it reopens) or ``none``.
    item_notes: Literal["all", "open", "none"] = "all"
    threads_dir: str = "Pawn/Threads"
    daily_dir: str = "Pawn/Daily"
    today_path: str = "Pawn/Today.md"
    ideas_dir: str = "Pawn/Ideas"  # unused; kept so existing yaml still loads
    reviews_dir: str = "Pawn/Reviews"
    capture_dir: str = "Pawn/Capture"
    # Vault-root folder for person bios (sibling of Ideas/). See docs/PEOPLE.md.
    people_dir: str = "People"
    briefing_cron: str = "0 8 * * *"
    weekly_cron: str = "0 17 * * 5"
    timezone: str = "UTC"
    matrix_target: str = "matrix"
    watch_folders: list[str] = Field(default_factory=list)
    watch_tags: list[str] = Field(default_factory=list)
    note_quiet_seconds: int = 120
    max_notes_per_tick: int = 5
    capture_audio_dir: str = ""
    me: list[str] = Field(default_factory=list)
    commitment_days: int = 7
    stale_days: int = 14
    embed_dim: int = 1024
    # Related links on item notes (pgvector cosine distance; 0 = identical).
    related_limit: int = 5
    related_max_distance: float = 0.45
    related_fetch_multiplier: int = 6
    # Extraction windows (characters, ~4 per token). Long transcripts are
    # split into overlapping windows, one model call each.
    extract_window_chars: int = 12000
    extract_window_overlap: int = 1500
    people: CoworkerPeopleConfig = Field(default_factory=CoworkerPeopleConfig)
    autonomy: CoworkerAutonomyConfig = Field(default_factory=CoworkerAutonomyConfig)
    inbox: CoworkerInboxConfig = Field(default_factory=CoworkerInboxConfig)
    notify: CoworkerNotifyConfig = Field(default_factory=CoworkerNotifyConfig)


class EmergenceConfig(BaseModel):
    """``emergence:`` — observation layer (docs/plans/EMERGENCE.md).

    When enabled, coworker extraction runs triage + one prompt per
    observation type over each window, stores every observation, and
    projects the actionable ones into Items.
    """

    enabled: bool = False
    # Catalog id for the per-window passes; empty → background default.
    fast_model: str = ""
    window_chars: int = 12000
    window_overlap: int = 1500
    # A type is extracted from a window when triage scores it at least this.
    triage_threshold: float = 0.35
    # Extracted from every window regardless of triage. Triage scores are
    # poorly calibrated (0.2-0.4 on windows with clear commitments), so the
    # kinds that become Items are not left to it.
    always_types: list[str] = Field(default_factory=lambda: ["decision", "commitment", "block"])
    # Observations whose quote matches the window less than this are rejected.
    quote_min_score: float = 0.8
    # Types whose extraction lets the model reason first. Triage never thinks.
    # Thinking costs 2-5k tokens a call; it pays off on the kinds that
    # become Items, less on concerns/facts/predictions.
    think_types: list[str] = Field(default_factory=lambda: ["decision", "commitment", "block"])
    # Retrieved examples from the user's labels in each typed prompt.
    few_shot: bool = True
    few_shot_accept: int = 3
    few_shot_reject: int = 2
    # Relevance ranker trained on labels (numpy logistic regression).
    ranker: bool = True
    ranker_min_labels: int = 30
    # Items scoring below this are stored as observations but not filed.
    # 0 = score only. Applied only once the ranker's cross-validated AUC
    # reaches ranker_min_auc.
    ranker_min_score: float = 0.0
    ranker_min_auc: float = 0.7
    # Bulk deletes (Delete all / multi-select) are recorded but not trained on.
    train_on_bulk: bool = False
    # ── Phase 3+: subjects, night shift, provocations ──
    # Vault root for thread / question / decision / retro notes.
    vault_root: str = "Pawn"
    # Directed pass: one call per window asking about nearby open subjects.
    directed: bool = True
    directed_max_subjects: int = 12
    # Routing an observation to a subject by embedding (cosine distance).
    route_max_distance: float = 0.32
    route_margin: float = 0.04
    route_ambiguous_distance: float = 0.45
    # Emergent threads: clusters of unrouted observations.
    cluster_distance: float = 0.35
    cluster_min_observations: int = 4
    cluster_min_sources: int = 2
    cluster_window_days: int = 30
    proposed_expiry_days: int = 21
    # Ledger.
    decision_review_days: int = 30
    commitment_days: int = 7
    # Night shift.
    night_cron: str = "30 1 * * *"
    night_max_minutes: int = 300
    night_max_calls: int = 400
    night_jobs: list[str] = Field(
        default_factory=lambda: [
            "sync",
            "boards",
            "library",
            "clustering",
            "synthesis",
            "assumptions",
            "commitments",
            "predictions",
            "contradictions",
            "people",
            "dreaming",
            "council",
            "retros",
            "provocations",
            "task_proposals",
            "importance",
            "self_reflection",
        ]
    )
    # Morning brief.
    brief_max_per_day: int = 3
    # Dreaming: pairs examined per night; survivors become hypotheses
    # (at most dream_max_hypotheses a night, so hunches do not crowd the brief).
    dream_pairs: int = 12
    dream_max_hypotheses: int = 2
    # Question boards (portal): the ``boards`` night job and the directed pass.
    board_directed_slots: int = 3  # board questions offered per window beyond the nearest
    board_backfill_days: int = 30  # how far back the night looks for evidence
    board_max_candidates: int = 24  # observations judged per board per night
    board_dream_pairs: int = 6  # pairs dreamt among one board's evidence
    board_dream_max: int = 1  # hunches kept per board per night
    board_max_open_claims: int = 5  # open hunches per board question; dreaming stops there
    board_claim_dedupe_distance: float = 0.3  # a hunch this close to a board's claim is dropped
    hunch_expire_days: int = 14  # proposed hunches with no new evidence expire (0 = never)
    # People notes: tone trend is opt-in.
    people_tone: bool = False
    # Observation types to extract (subset of the built-in list).
    types: list[str] = Field(
        default_factory=lambda: [
            "decision",
            "commitment",
            "question",
            "block",
            "contradiction",
            "prediction",
            "concern",
            "fact",
        ]
    )


# ── AgentConfig ───────────────────────────────────────────────────────────────


class BoardSourcesConfig(BaseModel):
    """Which sites a shift may read. ``open``: anything but ``deny``;
    ``allow_only``: only ``allow``. A host matches itself and its subdomains."""

    mode: Literal["open", "allow_only"] = "open"
    allow: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)


class BoardShiftConfig(BaseModel):
    """Limits for one shift (an intake shift after a drop gets a quarter)."""

    max_llm_calls: int = 60
    max_minutes: float = 20
    # Web reading (phase 4); kept here so per-board overrides have one shape.
    max_steps: int = 80
    max_pages: int = 40
    # Drops within this many seconds join one intake shift.
    drop_debounce_s: float = 20
    # Cards judged per model call when sorting the tray.
    sort_batch: int = 12
    # Recent observations a shift looks at when it searches for evidence.
    investigate_candidates: int = 16
    # Phase 4: read the web on the top gap (a research turn with the browser).
    web: bool = True
    # Model for that turn ("" = browse.research_model, then the background default).
    web_model: str = ""
    # Global site rules; each board adds its own (Sources).
    domains: BoardSourcesConfig = Field(default_factory=BoardSourcesConfig)
    # Saved Library articles a shift may bring in per run.
    library_candidates: int = 6


class BoardDraftConfig(BaseModel):
    """Boards without a question: Pawn sorts them into themes and finds the question."""

    promote_coverage: float = 0.6
    # Placed cards needed before Pawn sets a question on a draft.
    min_cards: int = 4
    max_pages: int = 10


class BoardsConfig(BaseModel):
    """Boards v2: Pawn works boards in shifts (docs/plans/BOARDS_V2.md)."""

    # full: Pawn acts without asking | propose: its changes wait as ghosts | off: no shifts
    autonomy: Literal["full", "propose", "off"] = "full"
    # The boards night job has its own budget, shared by the boards it works.
    night_max_calls: int = 240
    night_max_minutes: float = 90
    cards_per_side: int = 5
    max_open_claims: int = 5
    retire_after_shifts: int = 3
    settle_shifts: int = 2
    stall_shifts: int = 3
    label_after_days: int = 7
    log_keep_days: int = 365
    # Phase 5: what you undo and keep teaches Pawn. The board ranker needs this
    # many labels (both kinds) before it filters candidates.
    learn: bool = True
    learn_min_labels: int = 20
    # Candidates the ranker scores below this are left out of the tray.
    learn_floor: float = 0.25
    shift: BoardShiftConfig = Field(default_factory=BoardShiftConfig)
    draft: BoardDraftConfig = Field(default_factory=BoardDraftConfig)


class AgentConfig(PawnConfig):
    """Full configuration for the pawn-agent application.

    Inherits all shared sections (models, device, s3, rag, db_dsn)
    from :class:`pawn_core.config.PawnConfig` and adds agent-specific ones.

    Flat property aliases preserve the old ``cfg.api_token``, ``cfg.embed_model``,
    etc. so all existing tools, core modules, and tests continue to work.
    """

    model_config = SettingsConfigDict(
        yaml_file=["pawnai.yaml", "pawnai.yml", ".pawn-diarize.yml", ".pawn-diarize.yaml"],
        yaml_file_encoding="utf-8",
        env_prefix="PAWN_",
        env_nested_delimiter="__",
        extra="ignore",
        populate_by_name=True,
    )

    _selection_override: Optional[Any] = PrivateAttr(default=None)
    _catalog_cache: Optional[list] = PrivateAttr(default=None)
    _catalog_revision: int = PrivateAttr(default=-1)

    agent: AgentSection = Field(default_factory=AgentSection)
    api: ApiSection = Field(default_factory=ApiSection)
    mlflow: MlflowSection = Field(default_factory=MlflowSection)
    agent_scheduler: AgentSchedulerConfig = Field(default_factory=AgentSchedulerConfig)
    agent_queue: Optional[AgentQueueConfig] = None
    diarize_queue: Optional[AgentQueueConfig] = None
    queue_producers: Optional[dict[str, QueueProducerConfig]] = None
    matrix_bot: MatrixBotConfig = Field(default_factory=MatrixBotConfig)
    vault_watcher: VaultWatcherConfig = Field(default_factory=VaultWatcherConfig)
    coworker: CoworkerConfig = Field(default_factory=CoworkerConfig)
    emergence: EmergenceConfig = Field(default_factory=EmergenceConfig)
    boards: BoardsConfig = Field(default_factory=BoardsConfig)
    tasknotes: TaskNotesConfig = Field(default_factory=TaskNotesConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)
    sharing: SharingConfig = Field(default_factory=SharingConfig)
    web_trail: WebTrailConfig = Field(default_factory=WebTrailConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    portal: PortalConfig = Field(default_factory=PortalConfig)
    sessions: SessionsConfig = Field(default_factory=SessionsConfig)
    devices: DevicesConfig = Field(default_factory=DevicesConfig)
    browse: BrowseConfig = Field(default_factory=BrowseConfig)
    connectors: ConnectorsConfig = Field(default_factory=ConnectorsConfig)
    edge: EdgeConfig = Field(default_factory=EdgeConfig)
    backup: BackupConfig = Field(default_factory=BackupConfig)

    # ── Flat property aliases (old flat-field names used throughout pawn_agent) ─

    @property
    def agent_name(self) -> str:
        return self.agent.name

    @property
    def anima_path(self) -> Optional[str]:
        return self.agent.anima

    @property
    def strip_thinking(self) -> bool:
        return self.agent.strip_thinking

    @property
    def api_token(self) -> Optional[str]:
        return self.api.token

    @property
    def api_host(self) -> str:
        return self.api.host

    @property
    def api_port(self) -> int:
        return self.api.port

    @property
    def api_model_idle_timeout_minutes(self) -> float:
        return self.api.model_idle_timeout_minutes

    @property
    def embed_model(self) -> str:
        return self.rag.embed_model

    @property
    def embed_dim(self) -> int:
        return self.rag.embed_dim

    @property
    def embed_device(self) -> str:
        return self.rag.embed_device

    @property
    def embed_local_files_only(self) -> bool:
        return self.rag.embed_local_files_only

    @property
    def mlflow_enabled(self) -> bool:
        return self.mlflow.enabled

    @property
    def mlflow_tracking_uri(self) -> Optional[str]:
        return self.mlflow.tracking_uri

    @property
    def mlflow_experiment(self) -> Optional[str]:
        return self.mlflow.experiment

    # Transcription (consumed by api_server.py transcription endpoint)
    @property
    def transcription_model(self) -> str:
        return self.models.transcription_model

    @property
    def transcription_backend(self) -> str:
        return self.models.transcription_backend

    @property
    def transcription_device(self) -> str:
        return self.device.resolved

    # TTS (consumed by api_server.py speech endpoint)
    @property
    def tts_language(self) -> str:
        return self.models.tts_language

    @property
    def tts_voice(self) -> str:
        return self.models.tts_voice

    @property
    def tts_secondary_language(self) -> str:
        return self.models.tts_secondary_language or ""

    @property
    def tts_secondary_terms(self) -> list[str]:
        return list(self.models.tts_secondary_terms or [])

    @property
    def tts_native_terms(self) -> list[str]:
        return list(self.models.tts_native_terms or [])

    @property
    def tts_device(self) -> str:
        return self.models.tts_device or self.device.resolved

    @property
    def tts_idle_timeout_minutes(self) -> float:
        return self.models.tts_idle_timeout_minutes

    @property
    def model_selection(self) -> Any:
        """Active chat selection (catalog id, LiteLLM model, credentials, profile)."""
        from pawn_agent.utils.model_catalog import active_selection  # noqa: PLC0415

        return active_selection(self)

    @property
    def chat_model_id(self) -> str:
        """Catalog id recorded on agent runs, or a legacy override string."""
        return str(self.model_selection.catalog_id)

    @property
    def sallm(self) -> SallmSection:
        """Shortcut to ``agent.sallm`` memory / harness settings."""
        return self.agent.sallm

    @property
    def litellm_model(self) -> str:
        """LiteLLM model id for the active selection (``openai/{model}``)."""
        return str(self.model_selection.litellm_model)

    # Copilot sub-agent flat attrs
    @property
    def model(self) -> str:
        return self.agent.copilot.model

    @property
    def backend(self) -> str:
        return self.agent.copilot.backend

    @property
    def openai_base_url(self) -> Optional[str]:
        return self.agent.copilot.base_url

    @property
    def openai_api_key(self) -> str:
        return self.agent.copilot.api_key

    # S3 / queue as raw dicts (used by queue_listener)
    @property
    def s3_config(self) -> Optional[dict]:
        return self.s3.model_dump() if self.s3 else None

    @property
    def queue_config(self) -> Optional[dict]:
        return self.agent_queue.model_dump() if self.agent_queue else None

    @property
    def vault_bucket(self) -> str:
        return self.vault.s3.bucket

    @property
    def vault_agent_root(self) -> str:
        return self.vault.agent_root

    @property
    def vault_auto_push_transcript(self) -> bool:
        return self.vault.auto_push_transcript

    @property
    def vault_s3_config(self) -> dict:
        """Dedicated Obsidian vault S3 credentials as a plain dict."""
        return self.vault.s3.model_dump()


# ── Public factory (keeps load_config() signature unchanged) ──────────────────


OVERRIDE_FILE = "settings.override.yaml"
_loaded_config_file: Optional[str] = None
_loaded_explicit = False


def state_dir_of(cfg: Any) -> Path:
    """Absolute ``agent.sallm.state_dir`` (same rule as ``sallm_factory``)."""
    raw = Path(cfg.agent.sallm.state_dir).expanduser()
    return raw if raw.is_absolute() else (Path.cwd() / raw).resolve()


def override_path(cfg: Any) -> Path:
    """``{state_dir}/settings.override.yaml`` — portal settings overrides."""
    return state_dir_of(cfg) / OVERRIDE_FILE


def read_overrides(cfg: Any) -> dict[str, Any]:
    """The override mapping, or ``{}`` when the file is missing or unreadable."""
    path = override_path(cfg)
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        logging.getLogger(__name__).warning("Ignoring unreadable %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def write_overrides(cfg: Any, data: dict[str, Any]) -> Path:
    """Write the override file atomically (temp file + rename). Empty removes it."""
    path = override_path(cfg)
    if not data:
        path.unlink(missing_ok=True)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        "# Written by the Pawn portal settings panel. pawnai.yaml is never edited;\n"
        "# delete a key (or reset it in the portal) to fall back to the yaml value.\n"
        + yaml.safe_dump(data, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; *over* wins, nested mappings merge key by key."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def discovered_config_file() -> Optional[str]:
    """The yaml file ``AgentConfig()`` auto-discovers in the cwd, if any."""
    for name in AgentConfig.model_config.get("yaml_file") or []:
        if Path(name).is_file():
            return str(Path(name).resolve())
    return None


def loaded_config_file() -> Optional[str]:
    """The yaml file the last :func:`load_config` call used (None: defaults/env)."""
    return _loaded_config_file


def loaded_config_explicit() -> bool:
    """True when the last load used an explicit path (yaml then beats env)."""
    return _loaded_explicit


def raw_yaml() -> dict[str, Any]:
    """The loaded yaml file as a plain mapping (``{}`` when none)."""
    if not _loaded_config_file:
        return {}
    try:
        data = yaml.safe_load(Path(_loaded_config_file).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def build_config(overrides: Optional[dict[str, Any]] = None) -> AgentConfig:
    """Rebuild a config the way the last :func:`load_config` did, with *overrides*.

    Used by the settings API to validate a candidate and to find the value a
    field falls back to once its override is removed. No side effects.
    """
    over = overrides or {}
    if _loaded_explicit and _loaded_config_file:
        yaml_path = _loaded_config_file

        class ExplicitAgentConfig(AgentConfig):
            model_config = {**AgentConfig.model_config, "yaml_file": [yaml_path]}

        return ExplicitAgentConfig(**deep_merge(raw_yaml(), over))
    return AgentConfig(**over)


def load_config(config_path: Optional[str] = None) -> AgentConfig:
    """Load :class:`AgentConfig` from YAML + environment variables.

    File priority (highest → lowest):
    1. ``config_path`` argument
    2. ``PAWN_AGENT_CONFIG`` environment variable
    3. ``pawnai.yaml`` / ``pawnai.yml`` / ``.pawn-diarize.yml`` in cwd
    4. Dataclass defaults / environment variables

    Portal overrides in ``{state_dir}/settings.override.yaml`` are merged on
    top, so value precedence is: overrides > env > yaml > defaults (with an
    explicit path the yaml is passed as init kwargs and also beats env).
    """
    global _loaded_config_file, _loaded_explicit
    yaml_file = config_path or os.environ.get("PAWN_AGENT_CONFIG")
    if yaml_file and Path(yaml_file).exists():
        _loaded_config_file = str(Path(yaml_file).resolve())
        _loaded_explicit = True
    else:
        _loaded_config_file = discovered_config_file()
        _loaded_explicit = False
    cfg = build_config()
    overrides = read_overrides(cfg)
    if overrides:
        # Init kwargs beat env and yaml; pydantic-settings deep-merges them.
        cfg = build_config(overrides)
    from pawn_agent.utils.model_catalog import catalog_entries  # noqa: PLC0415

    if any(p.fetch_models for p in cfg.agent.providers.values()):
        from pawn_agent.utils.model_discovery import refresh  # noqa: PLC0415

        # A CliTool inside a turn reuses the list its parent process fetched.
        in_turn = bool(os.environ.get("PAWN_PARENT_RUN_ID"))
        refresh(cfg, max_age=float("inf") if in_turn else 600.0)
    catalog_entries(cfg)
    logging.basicConfig(
        level=cfg.logging.level.upper(),
        format="%(levelname)s %(name)s: %(message)s",
    )
    return cfg
