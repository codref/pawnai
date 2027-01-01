"""Allowlist of ``pawnai.yaml`` fields the portal settings panel may read/write.

Only paths listed here are exposed by ``/v1/portal/settings``; everything else
(credentials, providers, buckets, …) stays yaml/env-only. ``apply`` says when a
change takes effect:

- ``live``: read on every call, so patching the running config is enough.
- ``new_chats``: baked into an agent session when it is built; open chats keep
  the old value until they are reset or the server restarts.
- ``restart``: read once when a worker starts (crons, enable flags, loops).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

GROUPS: list[tuple[str, str]] = [
    ("models", "Models"),
    ("agent", "Agent"),
    ("coworker", "Coworker"),
    ("emergence", "Emergence"),
    ("boards", "Boards"),
    ("capture", "Capture & research"),
    ("vault", "Vault"),
    ("scheduler", "Scheduler"),
    ("matrix", "Matrix bot"),
    ("assistants", "Assistants"),
    ("phone", "Phone & places"),
    ("library", "Library"),
    ("browser", "Browser history"),
    ("tor", "Tor"),
    ("speech", "Speech"),
    ("portal", "Portal"),
    ("sharing", "Sharing"),
    ("backup", "Backup"),
]

from pawn_core.tts_engines import XTTS_SPEAKERS  # noqa: E402

#: Narration language codes (Kokoro ∪ XTTS-v2).
NARRATION_LANGS = [
    "en", "it", "fr", "es", "pt", "de", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "ja", "hu",
    "ko", "hi",
]  # fmt: skip

#: sallama's X-Sallama-Device values, the CPU first.
SPEECH_DEVICES = ["cpu", "auto", "gpu", "CUDA0", "CUDA1"]

AUTONOMY_MODES = ["off", "suggest_only", "approve_writes", "limited_act"]

# A virtual field: the background model lives in ``{state_dir}/background_model``
# (shared with the ``/model`` chat command), not in the override file.
BACKGROUND_MODEL = "agent.default"


@dataclass(frozen=True)
class SettingField:
    path: str
    label: str
    group: str
    type: str  # bool | int | float | str | text | enum | list | map | cron | tz | model | voice
    help: str = ""
    apply: str = "live"  # live | new_chats | restart
    secret: bool = False
    choices: Optional[list[str]] = None
    nullable: bool = False
    tz_path: Optional[str] = None  # cron fields: which field holds the timezone
    min: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)


FIELDS: list[SettingField] = [
    # ── models ──
    SettingField(
        BACKGROUND_MODEL,
        "Default model",
        "models",
        "model",
        "Default for new chats and the model picker, and used by autonomous work (scheduler, "
        "coworker, Matrix, vault watcher) and when a turn names no model. Same setting as "
        "the /model chat command.",
    ),
    SettingField(
        "agent.side_tasks_use_chat_model",
        "Side tasks use the chat's model",
        "models",
        "bool",
        "Small model calls started by a chat (naming it, summaries made by tools) run on that "
        "chat's model instead of the default one, so a local server does not load a second model.",
    ),
    SettingField(
        "capture.model",
        "Research capture model",
        "models",
        "model",
        "Model for capture_enrich jobs. Empty uses the background model.",
        nullable=True,
    ),
    SettingField(
        "library.model",
        "Library model",
        "models",
        "model",
        "Model for library tagging and narration scripts. Empty uses the background model.",
        nullable=True,
    ),
    SettingField(
        "devices.voice_model",
        "Voice model",
        "models",
        "model",
        "Model for spoken turns from the assistants (phone, desktop). Pick a fast one. "
        "Empty uses the background model.",
        nullable=True,
        apply="new_chats",
    ),
    SettingField(
        "devices.voice_fallback_models",
        "Voice fallback models",
        "models",
        "list",
        "Catalog ids tried in order when the voice model fails before answering.",
        extra={"items": "model"},
    ),
    SettingField(
        "edge.intent_model",
        "Desktop intent model",
        "models",
        "model",
        "Model desktop assistants use to understand commands (JSON output, called on "
        "every command). Pick a small, fast one. Empty uses the voice model.",
        nullable=True,
    ),
    SettingField(
        "edge.phrase_model",
        "Desktop reply model",
        "models",
        "model",
        "Model desktop assistants use to word short spoken replies. Empty uses the "
        "desktop intent model.",
        nullable=True,
    ),
    # ── assistants ──
    SettingField(
        "devices.allow_device_model",
        "Let assistants pick a model",
        "assistants",
        "bool",
        "Honour the model an assistant chose in its own Brain setting.",
    ),
    SettingField(
        "devices.session_idle_hours",
        "Voice session idle hours",
        "assistants",
        "float",
        "A device keeps one rolling voice conversation; after this many idle hours the "
        "next wake starts a new one.",
        min=0,
    ),
    SettingField(
        "devices.voice_max_sentences",
        "Spoken answer sentences",
        "assistants",
        "int",
        "Most sentences an assistant says aloud per answer. Anything longer is shown in "
        "full on the assistant's screen instead of being cut.",
        min=1,
        apply="new_chats",
    ),
    SettingField(
        "devices.voice_max_chars",
        "Spoken answer characters",
        "assistants",
        "int",
        "Character cap on the spoken part of an answer (the rest goes to the screen).",
        min=80,
    ),
    SettingField(
        "devices.mirror_voice_to_portal",
        "Mirror voice to portal",
        "assistants",
        "bool",
        "Copy every voice turn into a portal chat in the Voice folder.",
    ),
    # ── phone & places ──
    SettingField(
        "devices.retention_days",
        "Keep phone events (days)",
        "phone",
        "int",
        "Calls, messages, notifications, positions, movement and places the phones sent are "
        "deleted after this many days, with their search index. 0 keeps them forever.",
        min=0,
    ),
    SettingField(
        "devices.index_kinds",
        "Searchable event kinds",
        "phone",
        "list",
        "Kinds whose text goes into knowledge search (phone_<kind>). Add place to find "
        "parking spots and named places by address, trace for movement summaries.",
        choices=["call", "sms", "notification", "location", "status", "trace", "place"],
    ),
    SettingField(
        "devices.coworker_kinds",
        "Follow-ups from the phone",
        "phone",
        "list",
        "Received SMS and missed calls of these kinds go to the coworker, which files "
        "follow-ups in Items. Needs the coworker on.",
        choices=["sms", "call"],
    ),
    SettingField(
        "devices.map_tile_url",
        "Map tiles",
        "phone",
        "str",
        "XYZ tile URL for places maps in chats and on the phone's page, with {z}, {x}, {y}. "
        "OpenStreetMap's public tiles are for light personal use.",
    ),
    SettingField(
        "devices.map_attribution",
        "Map attribution",
        "phone",
        "str",
        "Credit shown in the corner of every map (the tile provider asks for it).",
    ),
    # ── agent ──
    SettingField(
        "agent.name", "Agent name", "agent", "str", "How Pawn calls itself.", apply="new_chats"
    ),
    SettingField(
        "agent.anima",
        "Anima file",
        "agent",
        "str",
        "Path to your own persona file. Empty uses Pawn's built-in one (docs/PERSONA.md).",
        nullable=True,
    ),
    SettingField(
        "agent.about_me.enabled",
        "Use About me",
        "agent",
        "bool",
        "Pawn/About me.md is part of every chat, except locked voice and rooms with other people.",
    ),
    SettingField(
        "agent.about_me.learn",
        "Learn about me from chats",
        "agent",
        "bool",
        "Saves lasting facts you say about yourself, shown under the answer with Undo. Uses one "
        "short model call when a message looks personal.",
    ),
    SettingField(
        "agent.about_me.prompt_chars",
        "About me: characters in the prompt",
        "agent",
        "int",
        "How much of the note, from the top, goes into each chat (about 4 characters a token).",
        min=200,
    ),
    SettingField(
        "agent.self_space.enabled",
        "Pawn's own space",
        "agent",
        "bool",
        "Pawn keeps notes for itself in Pawn/Self.md and carries a few lines into every chat. You "
        "can read them. Off pauses it: nothing is written and nothing is carried.",
    ),
    SettingField(
        "agent.self_space.carry_chars",
        "Own space: characters carried",
        "agent",
        "int",
        "The most Pawn may carry from its own notes into each chat.",
        min=0,
    ),
    SettingField(
        "agent.strip_thinking",
        "Strip thinking",
        "agent",
        "bool",
        "Remove <think> blocks from answers.",
        apply="new_chats",
    ),
    SettingField(
        "agent.sallm.max_steps",
        "Max tool steps (hard stop)",
        "agent",
        "int",
        "Tool steps per turn; at this limit no more tools run and the agent "
        "answers with what is done and what is left.",
        apply="new_chats",
        min=1,
    ),
    SettingField(
        "agent.sallm.soft_max_steps",
        "Tool steps before wrap-up (soft stop)",
        "agent",
        "int",
        "After this many tool steps the agent is told to wrap up and the chat "
        "shows a notice; the turn continues up to the hard stop. 0 turns it off.",
        apply="new_chats",
        min=0,
    ),
    # ── coworker ──
    SettingField(
        "coworker.enabled",
        "Coworker enabled",
        "coworker",
        "bool",
        "Extract items after sessions and run the morning and weekly crons.",
        apply="restart",
    ),
    SettingField(
        "coworker.timezone",
        "Timezone",
        "coworker",
        "tz",
        "Day boundaries and cron times. The cron worker picks it up on restart.",
        apply="restart",
    ),
    SettingField(
        "coworker.briefing_cron",
        "Morning briefing",
        "coworker",
        "cron",
        "Cron for the Today.md briefing.",
        apply="restart",
        tz_path="coworker.timezone",
    ),
    SettingField(
        "coworker.weekly_cron",
        "Weekly review",
        "coworker",
        "cron",
        "Cron for the weekly review note.",
        apply="restart",
        tz_path="coworker.timezone",
    ),
    SettingField(
        "coworker.me",
        "Me",
        "coworker",
        "list",
        "Names and speaker labels that mean you (owner matching).",
    ),
    SettingField(
        "coworker.commitment_days",
        "Commitment age (days)",
        "coworker",
        "int",
        "An open commitment older than this is flagged.",
        min=1,
    ),
    SettingField(
        "coworker.stale_days",
        "Stale after (days)",
        "coworker",
        "int",
        "Threads with no movement for this long are stale.",
        min=1,
    ),
    SettingField(
        "coworker.item_notes",
        "Item notes in the vault",
        "coworker",
        "enum",
        "Which inbox items keep a note under Pawn/Items: all, only open ones "
        "(closed notes are removed) or none.",
        choices=["all", "open", "none"],
    ),
    SettingField(
        "coworker.inbox.daily_budget",
        "Daily inbox budget",
        "coworker",
        "int",
        "Session items admitted to your inbox per day (0 = no cap). Over it, "
        "weaker items go below the fold.",
        min=0,
    ),
    SettingField(
        "coworker.inbox.resurface_admit",
        "Admit after N mentions",
        "coworker",
        "int",
        "A topic that came back this many times gets into the inbox even over budget.",
        min=1,
    ),
    SettingField(
        "coworker.inbox.today_limit",
        "Today column limit",
        "coworker",
        "int",
        "Board view: the Today column turns amber past this many cards.",
        min=1,
    ),
    SettingField(
        "coworker.inbox.watch_days",
        "Watch snooze (days)",
        "coworker",
        "int",
        "Board view: a card dropped on Watch comes back after this many days.",
        min=1,
    ),
    SettingField(
        "coworker.autonomy.mode",
        "Autonomy",
        "coworker",
        "enum",
        "How far the coworker may act on its own.",
        choices=AUTONOMY_MODES,
    ),
    SettingField(
        "coworker.people.refresh_after_session",
        "Refresh People after sessions",
        "coworker",
        "bool",
        "Append Appearances and propose Facts on People notes after diarization.",
    ),
    SettingField(
        "coworker.notify.ntfy_url", "ntfy URL", "coworker", "str", "ntfy server for push alerts."
    ),
    SettingField("coworker.notify.topic", "ntfy topic", "coworker", "str"),
    SettingField(
        "coworker.notify.token",
        "ntfy token",
        "coworker",
        "str",
        "Write-only. Leave empty to keep the current token.",
        secret=True,
    ),
    # ── emergence ──
    SettingField(
        "emergence.enabled",
        "Emergence enabled",
        "emergence",
        "bool",
        "Run the observation layer during coworker extraction and the night shift. "
        "Needs the coworker loop for the night cron.",
        apply="restart",
    ),
    SettingField(
        "emergence.fast_model",
        "Per-window model",
        "emergence",
        "model",
        "Model for triage and typed extraction over each window. Empty uses the "
        "background model.",
        nullable=True,
    ),
    SettingField(
        "emergence.types",
        "Observation types",
        "emergence",
        "list",
        "Types to extract: decision, commitment, question, block, contradiction, "
        "prediction, concern, fact.",
    ),
    SettingField(
        "emergence.always_types",
        "Always-extract types",
        "emergence",
        "list",
        "Extracted from every window whatever triage says.",
    ),
    SettingField(
        "emergence.think_types",
        "Thinking types",
        "emergence",
        "list",
        "Types whose extraction lets the model reason first (2-5k tokens a call).",
    ),
    SettingField(
        "emergence.triage_threshold",
        "Triage threshold",
        "emergence",
        "float",
        "A type is extracted from a window when triage scores it at least this (0-1).",
        min=0,
    ),
    SettingField(
        "emergence.quote_min_score",
        "Quote match minimum",
        "emergence",
        "float",
        "Observations whose quote matches the window less than this are rejected (0-1).",
        min=0,
    ),
    SettingField(
        "emergence.window_chars",
        "Window size (chars)",
        "emergence",
        "int",
        "Characters per extraction window (~4 per token).",
        min=1000,
    ),
    SettingField(
        "emergence.window_overlap",
        "Window overlap (chars)",
        "emergence",
        "int",
        "Characters shared between consecutive windows.",
        min=0,
    ),
    SettingField(
        "emergence.few_shot",
        "Few-shot from labels",
        "emergence",
        "bool",
        "Add retrieved examples from your verdicts to each typed prompt.",
    ),
    SettingField(
        "emergence.ranker",
        "Relevance ranker",
        "emergence",
        "bool",
        "Score observations with the ranker trained on your labels.",
    ),
    SettingField(
        "emergence.ranker_min_score",
        "Ranker filing threshold",
        "emergence",
        "float",
        "Items scoring below this are kept as observations but not filed. 0 scores only. "
        "Applies once the ranker reaches its minimum AUC.",
        min=0,
    ),
    SettingField(
        "emergence.directed",
        "Directed pass",
        "emergence",
        "bool",
        "Ask each window about nearby open subjects (threads, questions, boards).",
    ),
    SettingField(
        "emergence.night_cron",
        "Night shift",
        "emergence",
        "cron",
        "Cron for the night jobs, run inside the coworker loop.",
        apply="restart",
        tz_path="coworker.timezone",
    ),
    SettingField(
        "emergence.night_jobs",
        "Night jobs",
        "emergence",
        "list",
        "Jobs the night shift runs, in priority order.",
    ),
    SettingField(
        "emergence.night_max_minutes",
        "Night budget (minutes)",
        "emergence",
        "int",
        "Wall-clock budget for one night shift.",
        min=1,
    ),
    SettingField(
        "emergence.night_max_calls",
        "Night budget (model calls)",
        "emergence",
        "int",
        "Model calls one night shift may make.",
        min=1,
    ),
    SettingField(
        "emergence.brief_max_per_day",
        "Provocations per morning",
        "emergence",
        "int",
        "Provocations at the head of the morning brief.",
        min=0,
    ),
    SettingField(
        "emergence.dream_max_hypotheses",
        "Hunches per night",
        "emergence",
        "int",
        "Dreaming hypotheses kept per night.",
        min=0,
    ),
    SettingField(
        "emergence.people_tone",
        "People tone trend",
        "emergence",
        "bool",
        "Track a tone trend on People notes (opt-in).",
    ),
    # ── boards (docs/plans/BOARDS_V2.md) ──
    SettingField(
        "boards.autonomy",
        "Pawn's autonomy on boards",
        "boards",
        "enum",
        "Default for boards that do not set their own: full (Pawn acts and logs it), propose (its placements wait as ghosts), off (no shifts).",
        choices=["full", "propose", "off"],
    ),
    SettingField(
        "boards.night_max_calls",
        "Night budget: model calls",
        "boards",
        "int",
        "Model calls the boards night job may spend, shared by all boards.",
        min=0,
    ),
    SettingField(
        "boards.night_max_minutes",
        "Night budget: minutes",
        "boards",
        "float",
        "Wall time for the boards night job.",
        min=1,
    ),
    SettingField(
        "boards.shift.max_llm_calls",
        "Shift: model calls",
        "boards",
        "int",
        "Model calls one shift may spend (an intake shift after a drop gets a quarter).",
        min=3,
    ),
    SettingField(
        "boards.shift.max_minutes",
        "Shift: minutes",
        "boards",
        "float",
        "Wall time for one shift.",
        min=1,
    ),
    SettingField(
        "boards.shift.drop_debounce_s",
        "Drop debounce (seconds)",
        "boards",
        "float",
        "Drops within this many seconds join one intake shift.",
        min=0,
    ),
    SettingField(
        "boards.max_open_claims",
        "Open claims per board",
        "boards",
        "int",
        "Pawn keeps at most this many claims open on a board.",
        min=1,
    ),
    SettingField(
        "boards.cards_per_side",
        "Cards per side",
        "boards",
        "int",
        "Case view: facts shown per claim side before the rest fold.",
        min=1,
    ),
    SettingField(
        "boards.retire_after_shifts",
        "Retire idle claims after",
        "boards",
        "int",
        "Shifts a claim may go without any evidence before Pawn retires it.",
        min=1,
    ),
    SettingField(
        "boards.settle_shifts",
        "Conclude after quiet shifts",
        "boards",
        "int",
        "With high confidence, shifts with nothing that tells the claims apart before Pawn concludes the board.",
        min=1,
    ),
    SettingField(
        "boards.draft.promote_coverage",
        "Draft: question coverage",
        "boards",
        "float",
        "Share of a draft's cards a candidate question must cover before Pawn sets it.",
        min=0,
    ),
    SettingField(
        "boards.stall_shifts",
        "Stall after unchanged shifts",
        "boards",
        "int",
        "Shifts with no change before Pawn reshapes the question (narrows or splits it), and then, if nothing moves again, stalls the board and asks you.",
        min=1,
    ),
    SettingField(
        "boards.shift.web",
        "Shifts read the web",
        "boards",
        "bool",
        "A full shift runs one research turn on the board's top gap; cited pages become web cards and the brief goes under Reads/.",
    ),
    SettingField(
        "boards.shift.max_pages",
        "Shift: web pages",
        "boards",
        "int",
        "Pages one shift may read (boards can lower or raise it for themselves). 0 turns the web off.",
        min=0,
    ),
    SettingField(
        "boards.draft.max_pages",
        "Draft: web pages",
        "boards",
        "int",
        "Pages a shift on a draft may read on its best candidate question.",
        min=0,
    ),
    SettingField(
        "boards.shift.web_model",
        "Shift web model",
        "boards",
        "model",
        "Model for the shift's research turn (empty: Browse's research model, then the background default).",
    ),
    SettingField(
        "boards.shift.domains.mode",
        "Web sources",
        "boards",
        "enum",
        "open: any site but the blocked ones; allow_only: only the allowed sites. Each board adds its own rules.",
        choices=["open", "allow_only"],
    ),
    SettingField(
        "boards.shift.domains.allow",
        "Allowed sites",
        "boards",
        "list",
        "Hosts shifts may read in allow_only mode (a host covers its subdomains).",
    ),
    SettingField(
        "boards.shift.domains.deny",
        "Blocked sites",
        "boards",
        "list",
        "Hosts no shift may use, on any board.",
    ),
    SettingField(
        "boards.shift.library_candidates",
        "Library articles per shift",
        "boards",
        "int",
        "Saved articles a shift may bring into the tray.",
        min=0,
    ),
    SettingField(
        "boards.learn",
        "Learn from your undos",
        "boards",
        "bool",
        "Undoing or overruling Pawn's board work is a reject label; work left standing becomes an accept after the days below.",
    ),
    SettingField(
        "boards.label_after_days",
        "Quiet accept after (days)",
        "boards",
        "int",
        "Shift work nobody undid in this many days counts as accepted.",
        min=0,
    ),
    SettingField(
        "boards.learn_floor",
        "Leave out candidates below",
        "boards",
        "float",
        "Once trained, the board ranker leaves out found cards it scores below this (0 to 1).",
        min=0,
    ),
    # ── library ──
    SettingField(
        "library.auto_enrich",
        "Auto-tag saved articles",
        "library",
        "bool",
        "Tag and summarise each saved article with the background model.",
    ),
    SettingField(
        "library.auto_narrate",
        "Narrate on save",
        "library",
        "bool",
        "Write and speak a narration for every saved article (off: on demand with Listen).",
    ),
    SettingField(
        "library.narration_language",
        "Narration language",
        "library",
        "enum",
        "Language Listen writes and speaks in. auto: the article's own language "
        "(Listen can still pick one per narration).",
        choices=["auto", *NARRATION_LANGS],
    ),
    SettingField(
        "library.summary_language",
        "Summary language",
        "library",
        "enum",
        "Language of summaries and key points. auto: the article's own language.",
        choices=["auto", *NARRATION_LANGS],
    ),
    SettingField(
        "library.narration_min_words",
        "Narration minimum words",
        "library",
        "int",
        "Shortest narration script (about 150 words a minute spoken).",
    ),
    SettingField(
        "library.narration_max_words",
        "Narration maximum words",
        "library",
        "int",
        "Longest narration script; long articles are retold, never read in full.",
    ),
    SettingField(
        "library.stale_days",
        "Stale after (days)",
        "library",
        "int",
        "Unread articles older than this show on the Stale shelf.",
    ),
    SettingField(
        "library.auto_narrate_relevant",
        "Night narrations",
        "library",
        "bool",
        "Night shift narrates the most relevant unread articles (relevance ≥ 0.5).",
    ),
    SettingField(
        "library.check_interval_days",
        "Link check every (days)",
        "library",
        "int",
        "Days between link checks of saved URLs (0: only on demand).",
        min=0,
    ),
    SettingField(
        "sources.max_download_mb",
        "Largest episode download (MB)",
        "library",
        "int",
        "Saving a podcast episode stops past this size (a 4 h episode is about 200 MB).",
        min=1,
    ),
    SettingField(
        "library.dir",
        "Library folder",
        "library",
        "str",
        "Vault folder for library notes and narration audio.",
        apply="restart",
    ),
    # ── browser history (Trail) ──
    SettingField(
        "web_trail.enabled",
        "Record browsing history",
        "browser",
        "bool",
        "Accept visits and page text from the browser companion (Trail). Off: nothing new is "
        "stored and the extension stops sending; each browser can also pause with its own "
        "Recording switch.",
    ),
    SettingField(
        "web_trail.dwell_text_s",
        "Keep page text after (seconds)",
        "browser",
        "int",
        "Seconds a page must stay in front before its readable text is kept and indexed for "
        "search by meaning.",
        min=5,
    ),
    SettingField(
        "web_trail.retention_days",
        "Keep history for (days)",
        "browser",
        "int",
        "Delete visits older than this, with pages left without visits. 0: keep forever.",
        min=0,
    ),
    SettingField(
        "web_trail.denylist",
        "Never record",
        "browser",
        "list",
        "Hosts never recorded: an exact host, *.example.com (the domain and its subdomains) or "
        "a glob like *bank*. Checked by the extension and again by the server.",
    ),
    SettingField(
        "web_trail.max_text_chars",
        "Text kept per page (characters)",
        "browser",
        "int",
        "Longest readable text kept for one page.",
        min=1000,
    ),
    SettingField(
        "web_trail.index",
        "Search history by meaning",
        "browser",
        "bool",
        "Chunk and embed page text (embedding model) so Trail search finds pages by what "
        "they were about, not only by their words.",
    ),
    # ── Tor browser ──
    SettingField(
        "browse.tor.enabled",
        "Tor browser",
        "tor",
        "bool",
        "Run a second server browser behind Tor: Pawn opens .onion pages in it, and so can you "
        "in the Browser tab. Install it first with pawn-server browser setup --tor.",
        apply="restart",
    ),
    SettingField(
        "browse.tor.sites",
        "Named onion sites",
        "tor",
        "map",
        "A name for each onion address you use, so you can say it aloud and find it on the Tor "
        "start page. Only you can change this list; Pawn cannot.",
        extra={"values": "onion"},
    ),
    SettingField(
        "browse.tor.act",
        "Pawn may click and type over Tor",
        "tor",
        "bool",
        "Off: Pawn only reads onion pages. You can always browse them yourself.",
        apply="restart",
    ),
    # ── speech ──
    SettingField(
        "library.default_voice",
        "Narration voice",
        "speech",
        "voice",
        "Voice for languages with no entry below, as engine:voice (xtts:davide, "
        "xtts:@Ana Florence, kokoro:af_heart). Empty: Kokoro's voice for the language.",
    ),
    SettingField(
        "library.voices",
        "Voice per language",
        "speech",
        "map",
        "Narration voice for each language. A voice whose engine is off is skipped.",
        extra={"keys": NARRATION_LANGS, "values": "voice"},
    ),
    SettingField(
        "models.speech_server",
        "Speech server (sallama)",
        "speech",
        "str",
        "sallama URL, e.g. http://127.0.0.1:11434. When set, transcription, "
        "diarization, voiceprints, Kokoro and XTTS run there and pawn-server / "
        "pawn-diarize load no speech model. Empty: they load in-process.",
        nullable=True,
        apply="restart",
    ),
    SettingField(
        "models.speech_device",
        "Speech device (batch)",
        "speech",
        "enum",
        "Where sallama runs session transcription, diarization, voiceprints "
        "and narration. cpu keeps long audio off the GPUs; auto picks by audio "
        "length and free GPU memory.",
        choices=SPEECH_DEVICES,
        apply="restart",
    ),
    SettingField(
        "models.speech_device_interactive",
        "Speech device (edge assistant)",
        "speech",
        "enum",
        "Where sallama runs the edge assistant's voice commands and spoken "
        "replies (a few seconds of audio).",
        choices=SPEECH_DEVICES,
        apply="restart",
    ),
    SettingField(
        "tts.xtts.enabled",
        "XTTS-v2 engine",
        "speech",
        "bool",
        "Offer XTTS-v2 (more natural outside English, voice cloning). Needs "
        "uv sync --extra xtts and the licence below. Each job runs in its own "
        "process and frees the GPU when done.",
    ),
    SettingField(
        "tts.xtts.accept_license",
        "XTTS-v2 licence",
        "speech",
        "bool",
        "XTTS-v2 weights are under the Coqui Public Model License (non-commercial). "
        "XTTS does not run until it is accepted.",
        extra={"licence": "cpml"},
    ),
    SettingField(
        "tts.xtts.device",
        "XTTS device",
        "speech",
        "str",
        "cuda, cuda:1 (second GPU) or cpu. Read by each job.",
    ),
    SettingField(
        "tts.xtts.speaker",
        "XTTS built-in voice",
        "speech",
        "enum",
        "Built-in XTTS speaker when no cloned voice is picked.",
        choices=list(XTTS_SPEAKERS),
    ),
    SettingField(
        "tts.xtts.timeout_s",
        "XTTS job timeout (s)",
        "speech",
        "float",
        "A narration job is killed after this many seconds.",
        min=30,
    ),
    SettingField(
        "tts.xtts.model",
        "XTTS model",
        "speech",
        "str",
        "coqui-tts model id or name.",
    ),
    SettingField(
        "tts.xtts.python",
        "XTTS Python",
        "speech",
        "str",
        "Interpreter for the XTTS worker (another venv). Empty: the server's own.",
    ),
    SettingField(
        "tts.voices_dir",
        "Cloned voices folder",
        "speech",
        "str",
        "Where pawn-server tts voices add keeps samples. Empty: {state_dir}/voices.",
    ),
    SettingField(
        "models.tts_voice",
        "Kokoro default voice",
        "speech",
        "str",
        "Kokoro voice for /v1/audio/speech and for narrations in tts_language "
        "(af_heart, if_sara, …).",
        apply="restart",
    ),
    SettingField(
        "models.tts_language",
        "Kokoro default language",
        "speech",
        "enum",
        "Default language for Kokoro and the fallback narration language.",
        choices=["en", "it", "fr", "es", "pt", "hi", "ja", "zh"],
        apply="restart",
    ),
    SettingField(
        "models.tts_secondary_language",
        "English words in replies",
        "speech",
        "enum",
        "en: on /v1/audio/speech (the assistant's replies) Kokoro says English words "
        "inside Italian (or other) text as English, e.g. deploy, timeout. About 750 "
        "IT, dev and office words are known already; add yours below. Empty: off.",
        choices=["", "en"],
        nullable=True,
    ),
    SettingField(
        "models.tts_secondary_terms",
        "Words said in English",
        "speech",
        "list",
        "Always said in English when English words in replies is on, e.g. words that "
        "are also Italian (file, code, data, case). Wins over the shipped list.",
    ),
    SettingField(
        "models.tts_native_terms",
        "Words kept in the reply language",
        "speech",
        "list",
        "Never said in English, even when they look English or are in the shipped "
        "list (e.g. a name, or a word you say the Italian way).",
    ),
    SettingField(
        "models.tts_device",
        "Kokoro device",
        "speech",
        "str",
        "cpu or cuda. Empty: the global device.",
        nullable=True,
        apply="restart",
    ),
    SettingField(
        "models.tts_idle_timeout_minutes",
        "Kokoro unload after (min)",
        "speech",
        "float",
        "Kokoro leaves memory after this many idle minutes.",
        min=1,
        apply="restart",
    ),
    # ── capture ──
    SettingField(
        "capture.auto_enrich",
        "Auto-enrich research captures",
        "capture",
        "bool",
        "Queue a capture_enrich job for each research snippet.",
    ),
    SettingField(
        "capture.auto_file",
        "Auto-file enriched captures",
        "capture",
        "bool",
        "File atoms into their proposed collection without asking.",
    ),
    SettingField(
        "capture.instructions",
        "Research instructions",
        "capture",
        "text",
        "Extra guidance for the research_capture skill.",
    ),
    # ── vault ──
    SettingField(
        "vault.auto_push_transcript",
        "Auto-push transcripts",
        "vault",
        "bool",
        "Write the session note to the vault after each diarized chunk.",
    ),
    SettingField(
        "vault.screenshot_vision",
        "Describe screenshots",
        "vault",
        "bool",
        "Caption screenshot changes with the background vision model.",
    ),
    SettingField(
        "vault.agent_root",
        "Agent root",
        "vault",
        "str",
        "Vault folder Pawn writes under. Changing it moves nothing.",
        apply="restart",
    ),
    # ── scheduler ──
    SettingField(
        "agent_scheduler.enabled",
        "Scheduler enabled",
        "scheduler",
        "bool",
        "Run durable schedules inside pawn-server serve.",
        apply="restart",
    ),
    SettingField(
        "agent_scheduler.default_timezone",
        "Default timezone",
        "scheduler",
        "tz",
        "Timezone for schedules that do not name one.",
    ),
    # ── matrix ──
    SettingField(
        "matrix_bot.enabled",
        "Matrix bot enabled",
        "matrix",
        "bool",
        "Start the Matrix chat bot with pawn-server serve.",
        apply="restart",
    ),
    SettingField(
        "matrix_bot.command_prefix",
        "Room command prefix",
        "matrix",
        "str",
        "Messages in group rooms must start with this.",
        apply="restart",
    ),
    SettingField(
        "matrix_bot.notify_room_id",
        "Notify room",
        "matrix",
        "str",
        "Room id for outbound ready-for-review alerts.",
        apply="restart",
        nullable=True,
    ),
    # ── backup ──
    SettingField(
        "backup.enabled",
        "Scheduled backups",
        "backup",
        "bool",
        "Write a full archive on the cron below inside pawn-server serve. The CLI "
        "(pawn-server backup run) and Diagnostics → Backups work either way.",
        apply="restart",
    ),
    SettingField(
        "backup.cron",
        "Backup cron",
        "backup",
        "cron",
        "When the scheduled backup runs.",
        apply="restart",
        tz_path="backup.timezone",
    ),
    SettingField(
        "backup.timezone",
        "Backup timezone",
        "backup",
        "tz",
        "Timezone for the backup cron.",
        apply="restart",
    ),
    SettingField(
        "backup.dir",
        "Backup folder",
        "backup",
        "str",
        "Where archives are written on the server. Empty → {state_dir}/backups.",
    ),
    SettingField(
        "backup.keep_last",
        "Keep last",
        "backup",
        "int",
        "Archives kept locally; older ones are deleted after each backup. 0 keeps all. "
        "Every archive is a full copy, audio included.",
        min=0,
    ),
    SettingField(
        "backup.remote_keep_last",
        "Keep last (remote)",
        "backup",
        "int",
        "Archives kept in the backup bucket. 0 uses Keep last.",
        min=0,
    ),
    SettingField(
        "backup.pg_dump",
        "Database dump",
        "backup",
        "str",
        "auto (pg_dump on PATH, then docker:pawn-diarize-postgres, then Python COPY), "
        "a pg_dump path, docker:<container>, or copy.",
    ),
    SettingField("backup.include.db", "Include database", "backup", "bool"),
    SettingField(
        "backup.include.vault",
        "Include vault bucket",
        "backup",
        "bool",
        "Notes, library articles and library media.",
    ),
    SettingField(
        "backup.include.podcast_audio",
        "Include podcast episodes",
        "backup",
        "bool",
        "Episodes saved from podcast feeds (library podcasts/ folder). Large, and the "
        "feed can give them again, so off by default.",
    ),
    SettingField(
        "backup.include.audio",
        "Include audio bucket",
        "backup",
        "bool",
        "Session audio and screenshots (usually the largest part).",
    ),
    SettingField(
        "backup.include.state",
        "Include state dir",
        "backup",
        "bool",
        "Chat memory (SQLite + Lance), settings overrides, voices, wake models.",
    ),
    SettingField(
        "backup.include.matrix_store",
        "Include Matrix store",
        "backup",
        "bool",
        "The bot's end-to-end encryption keys.",
    ),
    SettingField(
        "backup.include.browser",
        "Include server browser",
        "backup",
        "bool",
        "Chromium, Browse and the browser profile. Re-creatable with pawn-server browser setup.",
    ),
    SettingField(
        "backup.include.secrets",
        "Include pawnai.yaml",
        "backup",
        "bool",
        "The loaded config file, tokens included. Keep archives somewhere safe if on.",
    ),
    SettingField(
        "backup.max_age_hours",
        "Warn after (hours)",
        "backup",
        "int",
        "Storage & health warns when the last good backup is older than this.",
        min=1,
    ),
    # ── portal ──
    SettingField(
        "portal.auto_name",
        "Auto-name chats",
        "portal",
        "bool",
        "Let a model title and tag chats until you edit them. It is the background model, or "
        "the chat's own with Side tasks use the chat's model (Models).",
    ),
    SettingField(
        "portal.auto_name_every",
        "Re-name every N messages",
        "portal",
        "int",
        "0 names a chat after its first answer only.",
        min=0,
    ),
    SettingField(
        "sharing.enabled",
        "Allow sharing",
        "sharing",
        "bool",
        "Public read-only links (dead drops). Off: existing links stop working.",
    ),
    SettingField(
        "sharing.public_url",
        "Public address",
        "sharing",
        "str",
        "Base URL for new links and for the links in notifications, e.g. https://host:4000. "
        "Empty: the address you are on, and no links in notifications.",
    ),
    SettingField(
        "sharing.notify_drops",
        "Dead drops in notifications",
        "sharing",
        "bool",
        "Matrix messages about inbox items, morning and weekly notes, pulses and vault results "
        "get a read-only link without a password. Anyone in the room can open it.",
    ),
    SettingField(
        "sharing.notify_ttl",
        "Notification link lifetime",
        "sharing",
        "str",
        "1h, 24h, 7d, 30d … Never longer than the longest lifetime.",
    ),
    SettingField("sharing.default_ttl", "Default lifetime", "sharing", "str", "1h, 24h, 7d, 30d …"),
    SettingField("sharing.max_ttl", "Longest lifetime", "sharing", "str", "No link lives longer."),
    SettingField(
        "sharing.allow_no_expiry",
        "Allow links that never expire",
        "sharing",
        "bool",
        "Not recommended.",
    ),
    SettingField(
        "sharing.default_password",
        "Password by default",
        "sharing",
        "bool",
        "Suggest a generated password for every new link.",
    ),
    SettingField(
        "sharing.access_log_days",
        "Keep access log (days)",
        "sharing",
        "int",
        "0 keeps it forever.",
        min=0,
    ),
    SettingField(
        "portal.drops_nest",
        "Propose nesting for drops",
        "portal",
        "bool",
        "Let the background model suggest a thread for each new drop. You accept or reject.",
    ),
    SettingField(
        "portal.drops_interval_seconds",
        "Drops nesting interval (s)",
        "portal",
        "int",
        "Seconds between nesting passes. 0 disables the loop.",
        apply="restart",
        min=0,
    ),
    SettingField(
        "portal.reminders_interval_seconds",
        "Reminders check interval (s)",
        "portal",
        "int",
        "Seconds between checks for due reminder drops. 0 disables reminders.",
        apply="restart",
        min=0,
    ),
    SettingField(
        "portal.index_images",
        "Caption images for search",
        "portal",
        "bool",
        "Index vault images by a caption from the vision background model.",
    ),
    SettingField(
        "portal.index_interval_seconds",
        "Index reconcile interval (s)",
        "portal",
        "int",
        "Seconds between vault index passes. 0 disables the loop.",
        apply="restart",
        min=0,
    ),
    SettingField(
        "analytics.enabled",
        "Record usage",
        "portal",
        "bool",
        "Keep a ledger of every LLM call (tokens, model, latency) and tool call for Diagnostics "
        "→ Usage & analytics. Off: nothing new is recorded; past rows stay readable.",
        apply="restart",
    ),
    SettingField(
        "analytics.retention_days",
        "Keep usage for (days)",
        "portal",
        "int",
        "Delete usage rows older than this, once a day. 0: keep forever.",
        apply="restart",
        min=0,
    ),
    SettingField(
        "analytics.store_conversation",
        "Usage: keep conversation keys",
        "portal",
        "bool",
        "Store which conversation each call belongs to, for the top-conversations table. Off: "
        "rows carry only the run id.",
        apply="restart",
    ),
    SettingField(
        "quality.enabled",
        "Watch answer quality",
        "portal",
        "bool",
        "Keep the steps of each agent turn, check it for broken answers and list what goes wrong "
        "under System in the chat sidebar. Off: nothing new is kept.",
    ),
    SettingField(
        "quality.evidence_days",
        "Keep turn evidence for (days)",
        "portal",
        "int",
        "Steps of turns that belong to no issue are deleted after this. 0: keep forever.",
        min=0,
    ),
    SettingField(
        "quality.local_only",
        "System chats: local models only",
        "portal",
        "bool",
        "System chats carry text from your chats and notes. On: models outside this machine and "
        "its private network are refused there.",
    ),
    SettingField(
        "sessions.trash_days",
        "Session trash retention (days)",
        "portal",
        "int",
        "Days a trashed session stays restorable before it is deleted for good "
        "(transcript, analyses, items, vault note and audio). 0 purges on the next pass.",
        min=0,
    ),
    SettingField(
        "sessions.purge_interval_seconds",
        "Session trash purge interval (s)",
        "portal",
        "int",
        "Seconds between purge passes of the session trash. 0 disables the loop.",
        apply="restart",
        min=0,
    ),
]

BY_PATH: dict[str, SettingField] = {f.path: f for f in FIELDS}


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def nested(path: str, value: Any) -> dict[str, Any]:
    """``"a.b.c", v`` → ``{"a": {"b": {"c": v}}}``."""
    out: Any = value
    for part in reversed(path.split(".")):
        out = {part: out}
    return out


def dict_get(data: dict[str, Any], path: str) -> tuple[bool, Any]:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def dict_pop(data: dict[str, Any], path: str) -> bool:
    """Remove *path* and prune parents left empty. True when it existed."""
    parts = path.split(".")
    chain: list[dict[str, Any]] = [data]
    cur: Any = data
    for part in parts[:-1]:
        if not isinstance(cur, dict) or not isinstance(cur.get(part), dict):
            return False
        cur = cur[part]
        chain.append(cur)
    if parts[-1] not in cur:
        return False
    del cur[parts[-1]]
    for depth in range(len(parts) - 1, 0, -1):
        if not chain[depth]:
            del chain[depth - 1][parts[depth - 1]]
    return True


def env_name(path: str) -> str:
    return "PAWN_" + path.upper().replace(".", "__")
