# AGENTS.md

Compact operating notes for future Codex/OpenCode sessions in PawnAI.

## Repo Shape

Python monolith with three console scripts from `pyproject.toml`:
- `pawn-diarize`: diarization/transcription/embeddings and queue publishing.
- `pawn-agent`: sallm conversational agent (ReAct + skills + CliTools) and domain tools.
- `pawn-server`: FastAPI OpenAI-compatible API, S3 queue listener, durable scheduler, optional Matrix bot.

Packages:
- `pawn_core/`: shared config, DB base, transcription, TTS, S3 vault store.
- `pawn_diarize/`: CLI and audio business logic. Real transcription engine is `pawn_core/transcription.py`; `pawn_diarize/core/transcription.py` is only a compatibility re-export.
- `pawn_agent/`: CLI, sallm harness, scheduler, domain tool impls + CliTool CLIs, agent DB models.
- `pawn_server/`: HTTP API, queue listener, Matrix bot, vault watcher, scheduler CLI/server runner.
- `portal/`: Pawn Portal web UI (Vue 3 + Quasar), the primary way to use Pawn; backend `pawn_server/core/portal_api.py`, `inbox_api.py`, `settings_api.py`. See `docs/PORTAL.md`.
- `obsidian-plugin/pawn/`: Obsidian desktop/mobile plugin (Copilot-style chat pane, prompt commands, background jobs, uploads). **Frozen**: bug fixes only, no new features; new UI work goes into `portal/`. It will be removed once the portal covers its workflows. MIT, written from scratch; do not copy obsidian-copilot (AGPL) code into it.
- `browser-extension/pawn/`: **Pawn Companion** MV3 extension (Chrome/Edge/Firefox): select text → bar with Note (`N`, first-class) / Task (`T`, Day check with `payload.source {url,title,quote}`) / Ask (`A`, portal chat `origin.kind: web` with the page `html`, portal focused on `#/chat/{id}?draft=`) / Library (`L`, save with page `html`) / Clip (`C`); notes are portal annotations `target_kind: web` re-painted on revisit; side-panel rail (This page, Recent, Trail; ⚙ overlay with Setup / Activity / Metrics and a light/dark theme switch; Lend browser for connectors). No chat. See `docs/BROWSER_COMPANION.md` (plan for browsing history: `docs/plans/BROWSER_COMPANION.md`).
- `thunderbird-extension/pawn/`: MV3 MailExtension (TB 128+) companion-window tray that captures messages/selections/image attachments into the same `/v1/captures` API. See `docs/THUNDERBIRD_CAPTURE.md`.

## Setup / Commands

Use `uv sync --extra dev` from `uv.lock` when possible. Pip fallback: `pip install -e ".[dev]"`.
For the Matrix bot: `uv sync --extra matrix` (pulls `matrix-nio[e2e]`).
For XTTS-v2 narrations: `uv sync --extra xtts` (pulls `coqui-tts`; keeps torch/transformers).

`sallm-agent` is pulled as an editable path dependency (`../sallm-agent` via `[tool.uv.sources]`). Alternative: `uv add git+https://github.com/codref/sallm-agent.git`.

DB/deps:
```bash
docker compose -f docker/docker-compose.yml up -d postgres
alembic upgrade head
```

Local embeddings (sallm default) need Ollama:
```bash
ollama pull qwen3-embedding:0.6b
```

Quality checks:
```bash
black pawn_diarize pawn_agent tests
isort pawn_diarize pawn_agent tests
flake8 pawn_diarize pawn_agent tests
mypy pawn_diarize pawn_agent
pytest --no-cov
pytest
```

Notes: pytest defaults to `--cov=pawn_diarize --cov-report=term-missing`; pass `--no-cov` for faster targeted runs. Mypy config intentionally checks only `pawn_diarize pawn_agent` unless paths are added explicitly. Requires Python `>=3.12` (sallm).

## Runtime Architecture

- `pawn-server` always routes chat completions through the embedded **sallm** agent. The OpenAI `model` field is accepted for compatibility but ignored by the API server. Queue/scheduler runs can still pass model overrides through `run_agent_turn`.
- Harness modules: `sallm_factory.py` (build Agent), `sallm_session.py` (async façade), `sallm_registry.py` (session pool), `sallm_skills.py`, `sallm_tools.py`.
- Durable chat memory lives in SQLite + Lance under `agent.sallm.state_dir` (default `.sallm/`). PostgreSQL still holds transcripts, analyses, `agent_runs`, and schedules. `langgraph_session_state` is unused leftover schema (not dropped in v1).
- Conversation keys: queue/scheduler use the diarization session name; API uses OpenAI `user` (or message hash); Matrix bot uses `matrix:{room_id}`; vault tasks/chat use `note:{path}`. Tools must discover diarization ids via `sessions_list` when the chat key is not a session name.
- Queue listener (`pawn_server/core/queue_listener.py`) expects `{"command": "run"|"vault_run", "prompt": ..., "session_id": ..., "model": ...}` (vault_run is usually started by the vault watcher / HTTP API, not the queue).
- Matrix bot (`pawn_server/core/matrix_bot.py`) is an optional `serve` worker: in-process `run_agent_turn` with `source="matrix"` (same tools/skills as CLI chat). When `matrix_bot.notify_room_id` is set, it also consumes `queue_producers.matrix` for outbound alerts. See `docs/MATRIX_BOT.md`.
- Obsidian (`docs/OBSIDIAN_AGENT.md`): Sync Engine keeps devices ↔ S3 in sync; Pawn reads/writes the bucket via `pawn_core/vault.py`. Three modes:
  - Plugin chat: `POST /v1/pawn/chat` (SSE `progress`/`answer`/`job`/`error`/`done`; prompt built server-side in `pawn_server/core/chat_context.py`).
  - Background jobs: `POST /v1/jobs` (+ `/upload`, `/events` SSE, `/approve`, `/cancel`, `/dismiss`). Always 202, no sync/async race. Logic in `pawn_server/core/jobs.py`; rows in `vault_tasks` (`kind` = ask | push_note | upload | capture_enrich, `payload`, `result_text`). `ask` jobs mirror to `Pawn/Tasks/{id}.md`. Offline plugin writes `todo` task notes for `vault_watcher`. Status events: `pawn_server/core/job_events.py` (in-process only).
  - Stock obsidian-copilot → `/v1/chat/completions` + `/v1/models` (list content parts, CORS, `X-Pawn-Conversation`, streamed keep-alives/`reasoning_content` progress via `pawn_server/core/progress.py`).
  - `/v1/vault/tasks*` are deprecated aliases. Approve indexes into sallm memory. Session keys `note:{path}` / `chat:{uuid}`.
- Extension updates (`docs/BROWSER_COMPANION.md#updates-from-the-portal`): installs report to `POST /v1/extension/hello` every 30 s (version + file hash); portal Settings → Diagnostics → **Browser extension** (`ExtensionView.vue`, `/v1/portal/extension*`, `pawn_server/core/extension_dist.py`) downloads the zip from this checkout, flags outdated installs and asks one to `chrome.runtime.reload()`; each report carries the tail of the extension's activity log (`pawnLog`, rail ⚙ overlay → Activity; the overlay also has Setup and Metrics tabs and an Auto/Light/Dark theme switch, `pawnTheme`), shown per install.
- Site connectors (`docs/CONNECTORS.md`, plan `docs/plans/CONNECTORS.md`, `connectors:` config): with **Lend this browser to Pawn** on, the extension registers as a device (desktop, platform `pawn-extension`, capability `connector`) and runs `connector` device commands `{connector, op, args}` in the user's own browser. MAIN-world page scripts (`browser-extension/pawn/connectors/outlook.main.js`, `copilot.main.js`) wrap the `MessageEvent.data` getter: Outlook's data-worker replies (`calendarEvents`, `fullCalendarEvent`; fields copied from an allowlist, the port also carries the bearer token) and Copilot's SignalR hub frames; `connectors/device.js` (service worker) holds the command stream, opens tabs and posts results. Server: `pawn_server/core/connectors/` (validation, `pick_device` needs fresh presence, `outlook.py` normalization, `calendar_sync.py` mirror into `planner.events_dir` keyed by `outlook_key`, never touching prep/focus/session, missing events → `cancelled: true` only on days read, Copilot is always asked in Chat mode (never Cowork), `copilot.py` per-chat thread binding in `{state_dir}/connectors/copilot_threads.json`, fenced answers); CliTools `copilot_ask` (conversation-bound), `outlook_calendar`, `calendar_sync`, `connectors_status`; skill `m365`; `POST /v1/planner/sync`; cron loop `connectors.outlook.sync_cron` in `serve`.
- Browser companion (`docs/BROWSER_COMPANION.md`): `content/companion.js` shows a selection bar (Note / Clip) in a Shadow DOM, anchors with the portal's `lib/anchoring.ts` (copied to `content/anchoring.js` by `scripts/sync-anchoring.mjs`; `make browser-extension` fails when stale) on `document.body.textContent`, and paints notes with the CSS Custom Highlight API. Notes go through `/v1/web/*` (listed in the portal's **Web notes** tool tab, `panels/WebNotesPanel.vue`, `g n`) (`pawn_server/core/web_api.py`, `web_notes.py`): `portal_annotations` rows with `target_kind: web`, `target_ref` = `reader.canonical_url`, `anchor.page = {url, title}`; clip images under `Pawn/Captures/assets/web-*`. Content scripts and the rail call the server only through named `OPS` in `background.js`. Library save uses `POST /v1/portal/library`. Connectors (`connectors/*.main.js` MAIN world + `device.js` via `importScripts`) are wired in the Chrome manifest only. **Trail** (browsing history, `docs/BROWSER_COMPANION.md#trail`, `web_trail:` config): `trail.js` in the extension records visits (dwell while in front, not idle; never incognito, the Pawn server, or `web_trail.denylist`) to `POST /v1/web/visits` and, past `dwell_text_s`, the page HTML to `/v1/web/pages/text`; `pawn_server/core/web_trail.py` keeps `web_pages` / `web_visits` (migration 0055), indexes text as `knowledge_chunks` `web_page`, and serves `/v1/web/search|visits|pages/{id}|forget`; rail TRAIL tab + Recording switch; portal **Trail** tab (`TrailPanel.vue`, `g h`) and Settings → Browser history; CliTools `web_history_search` / `web_page_show`. Tests: `tests/test_web_trail.py`.
- Snippet capture API (`docs/BROWSER_CAPTURE.md`; client: Thunderbird add-on): `GET/POST /v1/captures` and `GET /v1/sessions`. Default note is `Pawn/Captures/{date} {title}.md`; session attach splices into transcript `## Annotations` when mapped. Images under `Pawn/Captures/assets/`. **Research** target (`kind: research`) writes one inbox atom per snippet under `capture.inbox_dir`, optionally enqueues `capture_enrich` (sallm ReAct, skill `research_capture`) using `capture.model` or the background default; collections emerge under `capture.enriched_dir`. Obsidian Inbox **Captures** chip files/ignores via `POST /v1/captures/file`. `/v1/captures/anchors` is deprecated (no client). Config: `capture:` on `AgentConfig`. Logic in `pawn_server/core/captures.py` + `capture_enrich.py`.
- Portal (`portal/`, Vue 3 + Quasar, served at `/portal`; API `pawn_server/core/portal_api.py` under `/v1/portal/*`): resizable chat/vault sidebars on a flat `TreeList` (vault docks right, as a left column or as a left tab, docked/overlay-with-handle/hidden, remembered per browser in `lib/sidebarLayout.ts`; `VaultFlyout.vue`), global search in the header centre (`GlobalSearch.vue`, `stores/search.ts`, Ctrl K), VS Code-style tabs (`stores/tabs.ts`; one italic preview tab, pinned on send/edit/double-click; persisted via `/v1/portal/workspace`). Search covers chats, messages, clips, annotations and vault files via `portal_file_index` (`pawn_server/core/file_index.py`: md/text, PDF via pypdf, DOCX, image captions from the vision background model; reconciled every `portal.index_interval_seconds` by `pawn-server serve`, `POST /v1/portal/files/reindex` forces it) plus diarization sessions by title and summary; `#tag` in a query filters by tag. File tags go to frontmatter for writable notes, else `portal_file_tags`. After the first answer (and every `portal.auto_name_every` messages) the background model names/tags the chat (SSE `chat`) until the user edits title/tags (`title_auto`/`tags_auto`). Annotations (highlight + note on messages, files, clips; `/v1/portal/annotations`, batched by repeated `target_ref`) reuse the text-quote anchor from `lib/targets.ts`; `lib/anchoring.ts` re-anchors (exact → whitespace-normalized → prefix/suffix bridge → offset hint → orphaned, never dropped) on the `data-pawn-anchor-root` element, and `lib/highlights.ts` paints them with the CSS Custom Highlight API (no DOM wrapping). An annotation's side chat is `side_chat_id` plus `origin.annotation_id`. Inbox tab (`inbox_api.py`, `/v1/portal/inbox/*`): Items over `/v1/items`, Ideas, Captures, header counts. Settings tab (`settings_registry.py` allowlist, `settings_api.py`, `/v1/portal/settings`) writes `{state_dir}/settings.override.yaml`, never `pawnai.yaml`; live fields apply in place, others report `restart_required`; it has search across groups and an Emergence group; a **Speech** group holds narration voices (`voice` / `map` field types), XTTS and Kokoro, and fields with `extra.licence` (`pawn_server/core/licences.py`) show the licence and save only after *I accept*. Diagnostics adds Scheduler activity (`/v1/portal/settings/scheduler`: loop heartbeats from `pawn_agent/core/worker_status.py`, coworker crons, schedules, fires, background runs) and Configuration (`/v1/portal/settings/config`: running config, credentials masked), both in `pawn_server/core/diagnostics.py`. **Usage & analytics** (`/v1/portal/settings/analytics[/calls]`, `pawn_server/core/analytics.py`, `AnalyticsView.vue`, `docs/PORTAL.md#analytics`) reads the usage ledger (`usage_llm_calls` / `usage_tool_calls`, migration 0056, `analytics:` config) plus `agent_runs`, `vault_tasks`, `device_commands`, pulse/workflow runs and the Trail; `pawn_agent/core/usage.py` records every LLM call through the `sallm.llm.set_usage_hook` hook, tagged by `usage_scope` (a ContextVar; `run_agent_turn` opens one per turn, CliTools fall back to `PAWN_PARENT_RUN_ID`), and tool calls from each turn's steps; buffered, never fails a turn; `PAWN_USAGE_DISABLED=1` (set by `tests/conftest.py`) turns it off; optional `price_input`/`price_output` per catalog model. `pawn-server portal import` (`portal_import.py`) mirrors pre-portal sallm chats (`chat:`/`matrix:` by default) into `portal_chats`/`portal_messages`, keeping the sallm key and splitting injected vault context off user turns; idempotent. Sessions, Day and Speakers are tool tabs (session transcript and items, planner day/week grid, speakers gallery with merge and People notes). **Brainmap** (`#/brainmap/{board}`, `portal/src/lib/brainmap/` engine + `components/brainmap/`) is a cyberpunk corkboard visualization: the built-in board `items` pins open Items and their emergence web (subjects, people, tapes) joined by red string, opened only from an item's **Show web** (`?web=`, 2 hops, ≤25 cards, `brainmap.ego`); strings carry `em_links.why` (migration 0048) shown on strings and evidence cards, and restated scraps fold into stacks at build time (`board_stack.py`); new user boards default to `spec.expand: false`; the Boards v2 plan is `docs/plans/BOARDS_V2.md`; tie/cut/ghost-string/lasso/accept/burn gestures write `em_labels` (surface `brainmap`); API `/v1/portal/brainmaps/{board}*` (see `docs/PORTAL.md#brainmap`). **User boards** (`pawn_server/core/boards.py`, `boards_api.py` under `/v1/portal/boards*`, migration 0034): lens / manual / question boards in the sidebar's Boards section; membership is a ledger (`board_ledger.py`, migration 0049: `portal_board_entries` tray|placed|discarded, `portal_board_log` with undo; every drop and a lens's new matches go to the tray, the desk (`BoardDesk.vue`, key T) sorts them and shows the activity log; boards without a question are `state: draft`; views Case | Matrix | Web (`CaseFile.vue`, `MatrixView.vue`, `lib/brainmap/case.ts`, remembered in `portal_boards.view`; `POST …/question` gives a draft its question, `POST …/claims` adds a claim); shifts (`pawn_server/core/board_shift.py`, migration 0050: `portal_board_shifts`, `portal_board_ratings`, entry state `merged`; job kind `board_shift`; run after a drop (debounced), on **Work this board** (`ShiftBar.vue`) and from the `boards` night job; autonomy full|propose|off per board or `boards.autonomy`; conclude/stall/reopen; Undo shift in the desk's Shifts tab; config `agent.boards`); phases 4-5: a full shift reads the web on the top gap (`board_web.py`, `portal_board_reads` migration 0051, cards `read:{id}`, brief under `Pawn/Reads/`) and brings in Library articles (`lib:{id}`), per-board Sources (`board_sources.py`, `portal_boards.sources`, checked after the fact) and `budget`; a stuck board narrows or splits its question before stalling; undo/overrule/standing work become `em_labels` `target_kind: board_shift` and train a board ranker (`board_learn.py`); the case wall is `#/brainmap/wall` (`CaseWall.vue`, `GET /v1/portal/boards/wall`)) plus note cards; each has a docked board chat (`origin.kind: board`) whose every turn carries a board snapshot and runs with `BoardProfile` (`pawn_agent/core/board_profile.py`); `board_propose` writes `portal_board_proposals` shown as ghosts, accepted through the gesture code (labels surface `board_chat`). Cards go to a board through one picker (`BoardPicker.vue`, `boards.openPicker`/`sendToBoard`; by default with their strings via `webFor`) or by dragging a card onto the brainmap's board tray, a sidebar `BoardRow`, or an Inbox item's send button; an open item pinned to a live user board is *filed* off the Items board (`boards.filed_item_ids`, `?show_filed=true`). Question boards are `em_subjects` with `fields.board`, worked by the `boards` night job (`pawn_agent/core/emergence/board_night.py`). A plain click on a web link in rendered Markdown opens a link preview popup (iframe when `GET /v1/portal/link-preview` says the site can be framed, else a card with Open in browser and Read with Pawn, a reader view from the server browser via `POST /v1/portal/link-preview/read`; Pin moves it into a `web` tab; `pawn_server/core/link_preview.py`, SSRF-guarded, `portal.link_preview`). **Appearance** (`portal_styles.py`, `/v1/portal/styles*`, migration 0042: `portal_entry_styles`, `portal_tag_styles`) gives chats, boards, folders and files a custom icon, a tint and a solid or gradient header (sidebar stripe + tab banner), and gives tags palette colours shown as dots and inherited by sub-tags; values are palette keys from `portal/src/lib/palette.ts`, never raw CSS (see `docs/PORTAL.md#appearance`). **Chat resources** (`docs/PORTAL.md#chat-resources`): every vault write during an agent run goes to `agent_run_writes` (migration 0057, `pawn_agent/core/run_writes.py`, fed by `pawn_core.vault` write listeners; ContextVar in the server, `PAWN_PARENT_RUN_ID` in CliTools) and so to the Wrote chips; `ResourceDock.vue` lists them under the chat header (`GET /v1/portal/chats/{id}/resources`, `chat_resources.py`); screen turns get `VAULT_LINKS_RULE` and bare paths in answers are linked by `lib/pathLinks.ts`. **Message archive** (`docs/PORTAL.md#archiving-messages`): `/archive <YYYY-MM-DD|30d>` / `/unarchive` in the composer (`lib/archive.ts`, no model turn) set `portal_messages.archived_at` (migration 0058) via `POST /v1/portal/chats/{id}/archive|unarchive`; archived messages are hidden unless `?include_archived=true` but stay in search. **Notes** (`docs/PORTAL.md#notes`): the editor autosaves through a browser journal (`lib/draftEngine.ts`, `draftJournal.ts`, `stores/drafts.ts`; never keep note drafts in a component); `files_write` stamps `id/title/created/updated/source` (`note_meta.py`) and records `portal_doc_edits` (migration 0062, `note_store.py`; `DocsMenu.vue`, `g e` / `g r` / `Ctrl+Alt+N`). **Encrypted notes** are `*.md.enc` envelopes made in the browser (`lib/noteCrypto.ts`, `stores/noteKey.ts`; check value in `portal_note_crypto`); the server never sees text or key, so any new code that reads, indexes, quotes or shares vault files must skip `vault.is_encrypted_key`. A `pawn: transcript` note opens the session; a `pawn: event` note opens that event on Day; an inbox item from a session opens the session's Items section. Full doc: `docs/PORTAL.md`.
- Agent run persistence is centralized in `pawn_agent/core/agent_runner.py`.
- Coworker loop (`coworker:` in config, off by default): after diarization, `chain_agent.command: session_completed` extracts items, scores them against `Goals.md`, writes `Pawn/Items` and `Pawn/Today.md`, and notifies only on an active-thread interrupt. Chunked recorders send `chain_agent: false` on intermediate uploads and only finalize with `{"command": "session_completed"}` on stop (re-publish of the last chunk URI is a no-op for already-processed audio). Duplicate finalize for the same segment count is skipped. `transcribe-diarize` may carry `kind: ambient` (always-on recorder): stored in `session_state.kind` (migration 0037), forwarded on the chain, and `session_completed` then skips extraction (speakers refresh only); `GET /v1/sessions?kind=` filters. Triage is `check|done|file|task|delete|ignore|mute|unmute` (plus Matrix `later`; `todo` is an alias of `check`). A check (`pawn_agent/core/coworker/checks.py`) is an item with status `planned` + `payload.check_day` shown on the Day checklist and carried over until `done`/moved/muted; `POST /v1/planner/checks` adds a free-form one, `check_update` is the agent's CliTool; **Task** in the portal is a guided side chat (`origin.kind: item_task`, `ItemTaskProfile`, skill `item_task`) whose `task_commit` writes an emergence commitment/decision linked to the item (`pawn_agent/core/coworker/tasks.py`); the `task` action no longer starts an ask job. Night jobs `task_proposals` (Inbox `task_proposal` items) and `importance` (accept vs `background` labels → `payload.importance_score`, `pawn_agent/core/emergence/importance.py`). Lens boards take `include_muted`, `board_read --include-muted`; mute is "not important" (reversible, label `background`, never trained on), and a source mute (`/v1/sources/mute`, `pawn_agent/core/coworker/mute.py`, table `coworker_source_mutes`, migration 0036) mutes a session's items, live observations and orphaned subjects and skips its re-extraction from the plugin Inbox timeline, item-note frontmatter, `GET/POST /v1/items`, or chat. `/idea` writes one note under `Ideas/` (`status: inbox`) and does not start a model turn. The plugin Inbox is open Items (time-grouped; Add TODO / File / Delete; multi-select and delete-all); the Ideas chip lists idea notes (Keep / Goal / Task / Drop); the Captures chip lists research inbox atoms (`status: inbox|proposed`) with File / Ignore. Idea notes are not extracted. `/goal` and `/park` write `Goals.md`, and a normal prompt only drafts `Pawn/Reviews/goal-proposal.md` until `/goal apply`. Morning and weekly crons live in `pawn_server/core/coworker_worker.py`. Items carry a `lane` (`inbox|approvals|watch|ledger|feed`, migration 0046) set at insert by `pawn_agent/core/coworker/admission.py` from kind, owner vs `coworker.me`, and whether it names the user or sits on a goal thread; only `inbox`/`approvals` interrupt or show in Today.md and `/inbox`; `pawn-server coworker route [--apply]` backfills; the coworker loop closes stale schedule-proposal items and a repeated proposal supersedes the older one. Items in `coworker.inbox.expire_lanes` get `expires_at` (migration 0047, `ttl_days` per kind) and become `expired` (no label) when untouched; `reopen`/`promote` actions, `POST /v1/items/expire` (bankruptcy), `pawn-server coworker expire [--apply]`; a repeat of an expired/muted item gets `payload.mentions`; `coworker.inbox.daily_budget` sends over-budget session items to lane `fold` unless they outscore today's weakest. The portal Inbox opens on a board (`GET /v1/portal/inbox/board`, `pawn_server/core/inbox_board.py`; `components/inbox/InboxBoard.vue`): session cards, Today/This week from checks, Watch by person; every drop is an existing action. Impact actions `remind` / `track` / `not_mine` (`admission.learned_lane` stops Watch for owners marked not-mine twice); the weekly review and People notes' `## Commitments to you` come from `pawn_agent/core/coworker/impact.py`. Triage actions only update the row and label; note rewrites, thread appends and label embeddings are effects (`pawn_agent/core/coworker/effects.py`) queued in `coworker_item_effects` (migration 0045) and worked by `run_effects_loop` in `serve` (inline elsewhere); `coworker.item_notes` (`all` | `open` | `none`) decides which items keep a vault note, and the vault watcher only re-reads open items' notes whose ETag changed. See `docs/COWORKER.md`.
- Voice assistants (`docs/ASSISTANTS.md`, protocol `docs/VOICE_PROTOCOL.md`): Linux `pawnai-assistant` and Android `pawnai-assistant-android` share `devices` (`kind` phone|desktop, `presence`). Desktops take commands over `GET /v1/devices/{id}/commands/stream` (SSE, DB-polled); phones over UnifiedPush. `resolve_device(..., "auto", tool=)` picks by fresh presence; `assistant_speak` / `assistant_timer` default to auto, `phone_*` stay on phones. `/v1/pawn/voice` takes `device_id` and an optional `model`; each turn upserts `voice_threads` and mirrors into portal chats (folder `Voice`, `devices.mirror_voice_to_portal`). Registered devices keep one rolling session from `POST /v1/pawn/voice/session` (`devices.session_idle_hours`; `new: true` / `/reset` end it, the `end` control only releases the floor). Voice turns run on request `model` → `devices.voice_model` → `devices.voice_fallback_models` (retry with `progress kind: fallback`). Clients order their own reply backends (local LLM / pawn) with a circuit breaker; local skills never reach the server. Hand-off: `GET /v1/pawn/voice/active` + `POST …/{conversation}/claim` (access drops to chat). Phone-approved full access: `POST /v1/pawn/voice/access-requests` queues `access_approve` (action) on the phone; poll `GET …/{id}`. Wake training: `/v1/assistants/wake/clips|models` (files under `devices.wake_dir`, default `{state_dir}/wake`). Logic: `voice_threads.py`, `wake_store.py`, `assistants_api.py` (also `/v1/portal/assistants` for the portal Assistants tab). Golden SSE + shared utterances live in `contracts/`; `scripts/sync-contracts.sh` copies them into both client repos (never edit the copies).
- Emergence layer (`docs/plans/EMERGENCE.md`, `emergence:` config, off by default): when enabled, coworker extraction runs `pawn_agent/core/emergence/` (per-window triage → one versioned prompt per observation type → quote verification) and stores `em_sources` / `em_windows` / `em_observations`; actionable observations become Items. `pawn-server coworker compare --session ID` writes a side-by-side review note; `coworker observations` lists a run. Verdicts become `em_labels` (triage actions, ticked compare notes via `coworker labels import`, `POST /v1/emergence/labels`); they feed few-shot examples and a numpy ranker (`coworker ranker`). Phases 3-7 (`docs/EMERGENCE.md`): after each source `route.after_observe` creates ledger subjects (decision/commitment/prediction), routes observations to threads/questions (`em_subjects`, `em_links`, `em_subject_events`, migration 0032) and runs the directed pass; `pawn-server emergence night` (also `emergence.night_cron` inside the coworker loop) runs sync, clustering, synthesis, assumption watch, commitments, predictions, contradictions, people, dreaming, council and retros under a budget; provocations (`em_provocations`) head the morning brief and take `useful|wrong|not now <pid>` in chat/Matrix. Notes under `Pawn/` are the UI (frontmatter `status`, `council: true`).
- Web browsing (`docs/BROWSE.md`, plan `docs/plans/BROWSE.md`, `browse:` config): Pawn's own headless Chromium (Chrome for Testing) plus OpenCode Browse, installed and paired without a screen by `pawn-server browser setup` (extension unpacked with the Web Store key so the relay accepts it; pairing typed in over DevTools). The `browser` worker in `pawn-server serve` (`browse.server.enabled`, `--no-browser` / `--browser-only`) supervises relay and Chromium, registers device `server` (kind desktop, capability `browse_read`) and answers device commands straight from the DB. Tools `browser_open` / `browser_read` / `browser_close` (skill `browse`) queue `browse_read` commands (ops open/text/snapshot/close; JSON args via `ToolSpec.json_args`, 200 kB results via `ToolSpec.result_max`); `browser_open --interactive` + `browser_act` queue `browse_act` (open/click/fill/type/press/select/scroll/goto/back/wait, each returning the new outline; off with `browse.server.act: false`). Read tabs are read-only (Browse refuses input); every tab is limited to the page's host plus `--allow`, in group `pawn`. `/research <question|URL>` and `/v1/jobs` kind `research` run a background browse turn (`pawn_server/core/research.py`) whose brief the job writes to `Pawn/Reads/{date} {title}.md` with a "Pages opened" list from the device command log. Recipes (`Pawn/Recipes/{slug}.md`, `pawn_server/core/browser/recipes.py`) are Browse scripts with a hash over script + start_url + origins + read_only; `browse_run` runs one in a tab locked to its origins and refuses unapproved hashes unless `dry_run`. Pulses (`browse_pulses`, migration 0038, `pawn_server/core/pulses.py`, `pawn-server pulses …`) run a recipe on interval/cron from a loop next to the scheduler, check output against the recipe's inferred `schema`, diff the JSON in code (baseline first), alert on `new|changed|code|llm` as Items (kind `pulse`, `--interrupt` notifies, the rest are listed in the morning note; triage writes `em_labels` `target_kind: pulse` that `llm` conditions read back as examples), auto-repair read-only recipes with the background model, and wait for approval as `pulse_proposal` Items (approve/reject in the inbox). A pulse belongs to the chat that proposed it (`origin_conversation`, migration 0039; pulse tools get a fixed `--conversation` via `bind_conversation` in `sallm_tools.py`): the agent there changes it with `pulse_update` (applied at once, Undo on the card, never approves), every turn starts with a "Pulses from this chat" brief (`conversation_brief`, injected in `run_agent_turn`), and alerts/repairs/pauses/requested runs post cards into the portal chat; everything goes to `browse_pulse_events`. Every good run also fills the pulse's **feed** (`pulse_feed.py`, migration 0040: `browse_pulse_entries` with read/saved state and numeric history, `browse_pulse_runs`, `browse_pulses.display` render spec) read by `pulse_feed` / `pulse_mark`; **subscriptions** (`pulse_subs.py`, `browse_pulse_subscriptions`; `pulse_subscribe`) deliver alerts or cron digests to other chats and boards, optionally with a reaction turn (board: `BoardProfile`, proposals only); subscribed boards show entries as `wire:` cards. Portal **Pulses** tab: `pulses_api.py` under `/v1/portal/pulses`, `PulsesPanel.vue`, `PulseCard.vue`; feeds render with reusable blocks (`components/blocks/`, `pawn-block` fences in Markdown) and chats get a `PulseDock.vue`. Approvals live in the DB, never in notes. `--device` / `runs_on` take `server`, `my-browser` (a desktop pawnai-assistant offering the tool, fresh presence), `any`, `auto` or a name (`browser/routing.py`); desktops fetch recipes from `GET /v1/devices/{id}/recipes/{slug}` and re-hash them; contract in `contracts/browse/` (`tests/test_browse_contract.py`). Logic in `pawn_server/core/browser/`. **Browser tab** (log the server profile into sites): `BrowserPanel.vue` (`g b`) streams the server Chromium over `WS /v1/portal/browser/live` (first message `{"type":"auth","token"}`, else 4401; `GET /v1/portal/browser/status`), DevTools screencast + `Input.dispatch*` in `pawn_server/core/browser/live.py`, route in `browser_api.py`; the worker restarts Chromium with a 127.0.0.1 DevTools port only while a viewer's heartbeat is fresh (`browse.server.live_view: on_demand|always|off`, `live_idle_s`; handshake files `{browser dir}/live/want.json|port.json`, works with `--browser-only`); pulses that land on a sign-in page or bot check stop with `needs_human` (`commands.login_wall`) and write an Item with `payload.needs_human` + `url`, whose **Log in** button opens the tab there. Tests: `tests/test_browser_live.py`.
- Reader + Library (`docs/LIBRARY.md`): portal links open **reader first**: `link_preview.read_page` has the server browser return rendered HTML (`browse_read html: true`; plain fetch fallback) and `pawn_server/core/reader.py` (trafilatura) keeps the article as Markdown + metadata. Reader toolbar: Reader|Page, Save, Ask (docked side chat, origin `web`, grounded by `_web_origin` in `portal_api.py`), Listen. `POST /v1/portal/library` and a `web` chat origin also take the page `html`/`page_text` from the browser companion (`link_preview.read_supplied`, no fetch). Saved articles are vault notes under `library.dir` (`pawn: library`, managed `<!-- pawn:summary|listen|article -->` sections, user-owned `## Notes`) indexed by `library_items`/`library_collections` (migration 0041); `library.enrich` tags from the existing vocabulary (rejections remembered), summarises and scores against Goals; the vault scanner skips library notes. Listen (`narration.py`) writes a 2–6 min spoken retelling and speaks it with Kokoro into `{dir}/audio/{id}.mp3`, in the language picked on Listen (`ListenButton.vue` menu), else `library.narration_language`, else the article's; summaries follow `library.summary_language` (both `auto` by default, both in Settings). Voices are `engine:voice` (`library.voices`, `default_voice`, or the menu pick): Kokoro in-process, or XTTS-v2 (`tts.xtts`, uv extra `xtts`, licence opt-in) in a short-lived `pawn_core.tts_worker` process per job that exits to free the GPU; cloned voices live under `tts.voices_dir` (`pawn_server/core/voices.py`, `pawn-server tts voices add --from FILE | --session ID --speaker NAME`). See `docs/TTS.md`. Library console tab (`panels/LibraryPanel.vue`, `components/library/`, API `library_api.py` under `/v1/portal/library`): shelves, collections, dense table, inspector, bulk ops with undo, duplicate resolver, tag hygiene, link checks, keyboard. **Podcasts** (docs/LIBRARY.md#podcasts, plan `docs/plans/SOURCES.md`): `pawn_server/core/sources/` resolves a Spotify / Apple / Pocket Casts / Overcast / feed link to the show's public RSS enclosure (never Spotify's stream; Spotify-only shows come back `unavailable`), and job kind `source_save` streams it into a `kind: audio` item with `media_meta.podcast` under `{library.dir}/podcasts/` (skipped by backups unless `backup.include.podcast_audio`), with show notes, chapters and transcript as note sections; API `/v1/portal/sources/*` (`sources_api.py`), CLI `pawn-server sources resolve|save`, `library_save` routes podcast links, portal `SourceCard.vue` (in the link preview and the Library's **Add from link** dialog `library/AddFromLink.vue`, key `a`; follows the job's progress) and a Podcasts shelf; config `sources:`; tests `tests/test_sources_podcast.py`. **Player** (docs/LIBRARY.md#player, #playlists, #listening-view): one floating **Deck** (`components/deck/`, `stores/deck.ts`, `g m`) over a server-side shared queue (`player_queue`, migration 0060; `pawn_server/core/player.py`, `/v1/portal/player` + SSE); one holder (browser tab or `device:{id}`) makes sound, `rev` guards queue edits, `command_seq` marks transport commands. Playlists are DB-only (migration 0059, `playlists.py`, CliTool `library_playlist`); Music/Podcasts/playlists use the listening view (`components/library/listen/`); covers via `pawn-server library covers`. Never create a second `<audio>` for library items: go through the deck store. Night job `library` (`emergence/library_night.py`) links new articles to open subjects (`library_link` provocations); the morning note gets "From your library". **Audio items** (`kind: audio`, migration 0043: `kind`, `media_meta`, `play_position_s`, `played_at`, `devices.media_state`) are uploaded tracks (`POST /v1/portal/library/upload`, stored under `{dir}/media/`, never transcribed; shelf Music; `PATCH` of title/artist/album renames the note and the file, `filename` sets it). **Voice playback** (`pawn_server/core/media.py`, docs/LIBRARY.md#voice-playback): signed Range-served `/v1/media/{id}?exp=&sig=`, `POST /v1/devices/{id}/media/resolve|progress` for the assistant's model-free fast path, device tools `media_play` / `media_control`, CliTools `media_*` (allowed in locked `chat` voice turns via `voice_profile.CHAT_TOOLS`; device from the `voice:{device_id}:` key), and narrate-then-play through the `pending_play` marker worked by `run_media_loop` in `serve`.
- Sharing / "dead drops" (`docs/SHARING.md`, `sharing:` config, off by default): expiring, password-protected read-only links to a chat, vault file, library item or session. `pawn_server/core/share_docs.py` holds one **allowlist builder** per kind (copy only named fields; never add a source field without a leak test), `shares.py` the token (sha256 only, link `/s#token`), scrypt, grants, lockout, revoke and purge loop, `shares_api.py` public `/v1/share/*` (no bearer; 403/410/423, unknown 404) and owner `/v1/portal/shares`; migration 0061; frozen assets under `{state_dir}/shares/`. Public page is its own bundle (`portal/share.html`, `portal/src/share/`; no portal imports beyond `lib/markdown` block parsing, raw HTML off, strict CSP from `api_server.py`). Deleting, moving or trashing a source calls `shares.revoke_source`. No agent tool creates shares. Portal: `ShareDialog.vue`, **Dead drops** tab (`SharesPanel.vue`, `g x`); CLI `pawn-server shares list|revoke|revoke-all`. Tests: `tests/test_shares.py`.
- Backups (`docs/BACKUP.md`, `backup:` config, cron off by default): `pawn_server/core/backup/` writes one full tar per run (`pawn-backup-{ts}.tar`, manifest with per-member sha256 last, `.partial` until complete, sidecar `.json`): Postgres via `pg_dump -Fc` (PATH, then `docker exec pawn-diarize-postgres`, then a Python `COPY` export; `backup.pg_dump`), the vault and audio S3 buckets in full (queue topics skipped), `state_dir` (SQLite through the online backup API; `browser/` off), the Matrix store, TLS files, and `pawnai.yaml` only with `include.secrets`. Archives go to `backup.dir` (default `{state_dir}/backups`), optionally to `backup.s3`, pruned to `keep_last`. One at a time (`{dir}/.lock`); attempts are `backup_runs` rows (migration 0044). Triggers: `pawn-server backup run|list|verify|restore|prune`, the `backup.cron` loop in `serve` (`--no-backup`), and Diagnostics → Backups (`/v1/portal/settings/backups`). Restore is CLI-only and refuses a non-empty DB or a running serve without `--force`. Diagnostics → **Storage & health** (`/v1/portal/settings/storage`, `pawn_server/core/storage_health.py`) shows live health checks plus DB/bucket/disk sizes (cached an hour in `{state_dir}/diagnostics/storage.json`).
- People bios (`docs/PEOPLE.md`): vault notes `People/{speaker_id}.md` linked to the Speakers gallery. After `session_completed`, `speakers_refresh` appends Appearances and proposes or applies Facts under autonomy `people_refresh`. Transcript Speakers tables wikilink into People notes. Tools: `people_show` / `people_ensure` / `people_append`. One-off CLI: `pawn-server coworker people-refresh --session ID` (does not create Items; use `coworker process` for Items only).

## Agent Tools / Skills

Domain logic stays in `pawn_agent/tools/*_impl`. Production path uses **CliTools** under `pawn_agent/tools/cli/` registered in `sallm_tools.py`.

Migrated CliTools: `sessions_list`, `session_transcript`, `session_analyze`,
`session_screenshots`, `session_delete`, `session_relabel`, `speakers_list`,
`speakers_show`, `speakers_update`, `speaker_enroll`, `session_reidentify`,
`people_show`, `people_ensure`, `people_append`, `session_rename`, `note_read`, `note_search`,
`note_write`, `note_append`, `capture_update`, `event_prep_update`,
`event_upsert`, `planner_day`, `check_update`, `task_commit`, `day_plan_update`, `task_update`,
`schedule_propose`,
`queue_push`, `goal_propose`, `skill_propose`, `skills_list`, `skill_show`, `board_read`, `board_propose`, `assistant_speak`, `assistant_timer`,
`browser_open`, `browser_read`, `browser_act`, `browser_close`, `recipe_propose`,
`recipe_run`, `pulse_propose`, `pulses_list`, `pulse_show`, `pulse_update`,
`pulse_feed`, `pulse_mark`, `pulse_subscribe`, `library_search`,
`library_read`, `library_save`, `library_playlist`, `media_play`, `media_find`, `media_control`,
`media_now`, `workflow_propose`, `workflows_list`, `workflow_run`,
`workflow_open`, `slot_write`, `slot_click`, `slot_read`, `workflow_close`,
`copilot_ask`, `outlook_calendar`, `calendar_sync`, `connectors_status`,
`page_agent_ask`, `web_history_search`, `web_page_show`.

`session_analyze --save` / `note_write`: prefer `--save` for analysis Markdown
under `Pawn/Analyses/`. Free-form notes use `note_write --content-file @note`
plus a ```file note` block. Do not paste long bodies into `--content`. Notes
skill includes `sessions_list` so analyze+save can resolve a diarization id;
never dump tool errors into vault notes.

`note_read` / `note_append` / `task_update`: vault tools for the task loop
(skill `vault_tasks`). Write guards: free write under `Pawn/`; outside that
root only with `pawn: editable`; never `.obsidian/`.

`session_delete` moves one session to the trash (soft delete: `session_meta`,
migration 0052, hidden from every list built on `list_session_candidates_impl`,
items muted through a source mute); `--permanent` purges it now. After
`sessions.trash_days` (default 30) the `session_trash` loop in `serve` purges it
for good: DB rows, coworker items, emergence rows, knowledge chunks, the vault
transcript note and S3 audio no other session uses
(`pawn_agent/core/session_lifecycle.py`). It always requires `--confirm` to
exactly match `--session-id`; the agent must ask the user in chat before calling.
`session_rename` sets the display title (`session_meta.title`, wins over the
analysis title; the id never changes). Portal: rename / trash / Trash view in the
Sessions tab; API `PATCH|DELETE /v1/sessions/{id}`, `/restore`, `/purge?confirm=`,
`GET|POST /v1/sessions/trash`, `POST /v1/sessions/trash/empty`; CLI
`pawn-server sessions rename|trash …`. Tests: `tests/test_session_lifecycle.py`.

`session_relabel` renames a speaker across one session (`--from SPEAKER_00
--to Davide` or a wrong display name). Updates transcript labels,
`speaker_names`, `session_speaker_map`, and `session_state` prior-speaker
keys. Same core as `pawn-diarize session-relabel`. For lasting voice
identity use the curated Speakers gallery (`docs/SPEAKERS.md`):
`speakers create/enroll`, then `reidentify` / `session_reidentify`.
Runtime diarization never auto-enrolls voiceprints.

`pawn-diarize rediarize --session X --confirm` re-runs diarization labels
only (keeps ASR text). `pawn-diarize retranscribe --session X --confirm`
repairs/downloads the session's stored S3 audio, wipes segments/state, and
runs a full transcribe-diarize overwrite — use this when transcript text
is missing or wrong.

Vault diary transcripts (diarize, not agent): `pawn-diarize push-vault`
creates/updates a stable session note (Speakers, Transcript, and Screenshots
managed; Annotations preserved). Optional `annotations` and `screenshots` on
`transcribe-diarize` are stored in `session_captures` before transcription.
Opt-in auto-push after each chunk via `vault.auto_push_transcript`.
`vault.screenshot_vision` (default true) describes screenshot changes with the
background vision model; `session_screenshots --summarize` can do that later.
Mapping table: `vault_notes`.

Skills (modes): `converse`, `sessions`, `notes`, `scheduling`, `ops`,
`vault_tasks`, `tasknotes`, `coworker`, `day_plan`, `research_capture`,
`meeting_prep`, `board`, `item_task`, `library`, `m365`, `skill_builder` — see `sallm_skills.py`
(`builtin_skills()`; `build_pawn_skills()` merges user skills).

User skills (`docs/SKILLS.md`): vault notes `{agent_root}/Skills/{name}.md`
(`pawn: skill`, `description`, `slash`, `auto_select`, `tools`, `autonomy`,
`voice`; body = instructions), live only while their hash equals
`agent_user_skills.sha256_approved` (migration 0053) and enabled; the same table
toggles built-ins (`origin: builtin`). `pawn_agent/core/user_skills.py` parses,
hashes and caches the overlay (refreshed per turn by
`SallmChatSession.refresh_skills`, which hot-swaps the registry). `/name …` or
the `slash:` alias pins the turn to the skill (`ChatResolution.skill` →
`run_agent_turn(pin_skill=)` → sallm `Agent.ask(pin_skill=)`); `/skills` lists
them. API `pawn_server/core/skills_api.py` (`/v1/portal/skills*`,
`/v1/portal/slash`); portal Settings → Agent → Skills (`SkillsView.vue`) and the
composer `/` menu (`lib/slash.ts`). Templates in `pawn_agent/skills_templates/`.
Pawn proposes skills through the built-in `skill_builder` skill:
`skill_propose` writes a draft `{agent_root}/Skills/Proposals/{name}.md` plus a
`skill_proposal` item (lane approvals); approve (Inbox, chat card from
`context.skill_proposals` / SSE `skills`, Settings) checks the reviewed hash and
copies the draft over the live note (`pawn_agent/core/skill_proposals.py`).
Tests: `tests/test_user_skills.py`. **Browser workflows** (docs/SKILLS.md#browser-workflows):
recipe notes with `kind: workflow` plus `params`, `slots` (named page areas:
selector + role write|read|click|ready) and `run` steps, all in the hash; the
setup script sees a frozen `params` object; the agent names slots, never
selectors. Approval/autonomy in `browse_workflows`, every action in
`browse_workflow_runs` (migration 0054); sends wait as `workflow_action` items +
chat cards (SSE `workflows`) unless set to auto; device tool `browse_flow`
(`pawn_server/core/browser/workflows.py`, gated by `browse.server.act`). A user
skill listing `workflows:` gets the workflow tools. Tests: `tests/test_workflows.py`.
**Watch me** (docs/SKILLS.md#watch-me): Settings → Skills → Workflows records a
Browse `demonstrate` on the server browser (Browser tab in a split) or my-browser
via device tool `browse_demonstrate` (record|pick|close, run beside the worker
loop, progress via `POST /v1/devices/{id}/commands/{cid}/progress`), marks page
areas with Pawn's picker, drafts the workflow (`pawn_server/core/browser/demonstrate.py`,
API `workflows_api.py`, `WorkflowEditor.vue`), saves/approves, dry-runs and
makes it a skill. Samples in `contracts/browse/demonstrate/`; tests
`tests/test_demonstrate.py`. **Page agents** (docs/SKILLS.md#page-agents):
workflows with `kind: page_agent` (in the hash) and slots `input` (write) +
`answer` (read), optional `ready` / `new_chat`; `page_agent_ask` (`browse_flow`
op `ask`, `_ask` + fixed `answer_code` in `workflows.py`) reuses the chat's tab,
submits the question, waits until the answer is stable and returns only the new
text, fenced as untrusted; it sends, so it follows confirm/auto, and `--run ID`
reads an answer approved later. Budget `browse.page_agent_timeout_s`; template
skill `m365_copilot` (`/copilot`).
Day planner (events + Outlook clip +
LLM prep + interactive `day_plan`): `docs/PLANNER.md`.

`tasknotes` writes TaskNotes-compatible notes under `{agent_root}/TaskNotes/`
(tasks, project stubs, `.base` boards, and a checklist proposal). The user
picks from the checklist, or asks Pawn to create the list directly. Same
title and assignee are not duplicated. `task_update` remains the vault-job
tool and is not used for these notes.

`coworker` drafts goal threads (`goal_propose`). It does not write `Goals.md`
and it does not capture ideas. `/idea` writes the idea note directly. `/goal`,
`/park`, and `/goal apply` are the chat commands that write `Goals.md`.

Session memory is owned by sallm (SQLite + Lance + `Agent.remember`). Old memorize/recall/vectorize tools were removed.

`pawn-agent tools` lists CliTools from `sallm_tools.py`.

Current scheduling tool: `schedule_propose` only creates proposals. Approvals stay on `pawn-server schedules`.

## Scheduler

Durable schedules are in `pawn_agent/core/scheduler.py` and DB models in `pawn_agent/utils/db.py`:
- Tables include `agent_schedules`, `agent_schedule_proposals`, `agent_schedule_fires`, `agent_runs`, `vault_notes`, and `vault_tasks`.
- Supported kinds: `once`, `interval`, `cron` (`croniter` dependency).
- `AgentSchedulerConfig` defaults: enabled, 30s poll, max 5 due per tick, timezone `UTC`, stale fire 3600s.
- `pawn-server serve` starts API/queue/scheduler/Matrix/vault-watcher according to config and flags; `--scheduler-only` / `--matrix-only` / `--vault-watcher-only` run a single worker.
- CLI management is under `pawn-server schedules`: `list`, `show`, `proposals`, `approve`, `reject`, `pause`, `resume`, `cancel`.
- Portal maintenance is under `pawn-server portal`: `import` (`--dry-run`, `--prefix`, `--all`, `--folder`, `--tag`, `--limit`).
- Sessions are under `pawn-server sessions`: `rename ID [TITLE]`, `trash list|add|restore|purge` (`pawn_server/cli/sessions_commands.py`).
- Backups are under `pawn-server backup`: `run [--dry-run|--only|--include-secrets|--no-upload]`, `list`, `verify`, `restore --confirm`, `prune` (`pawn_server/cli/backup_commands.py`, docs/BACKUP.md).
- Speech is under `pawn-server tts`: `check [--load]`, `say`, `voices list|show|add|try|remove` (`pawn_server/cli/tts_commands.py`, docs/TTS.md).
- Queue admin is under `pawn-server queue`: `stats`, `pause`, `resume`, `empty`.
  Discovers `agent_queue`, `diarize_queue`, and `queue_producers` from config.
  `stats` lists all by default; mutating commands take `--name` / `--topic` / `--all`.
  Pause writes `{topic}/.paused` in the queue bucket; agent and diarize listeners
  stop claiming new messages until `resume`.
- API IP blacklist is under `pawn-server blacklist`: `list`, `add`, `remove`, `clear`.
  Auto-ban heuristics (auth 401 / path-scan 404) and `api.whitelist_ips` /
  `api.enable_docs` live on `ApiSection` — disable docs when exposing port 8000.
  Behind a reverse proxy set `api.trust_proxy` + `api.trusted_proxies` so
  X-Real-IP / X-Forwarded-For are used (off by default).
  Direct TLS: `api.ssl_certfile` + `api.ssl_keyfile` (or `--ssl-*` flags);
  `make ssl-cert` writes a self-signed pair under `certs/`.

## Matrix bot

Inbound chatbot under `pawn-server serve` (not a separate console script):
- Config: `matrix_bot:` (`enabled` default false). Env: `PAWN_MATRIX_BOT__*`.
- Flags: `--no-matrix`, `--matrix-only` (mutually exclusive with `--scheduler-only` / `--vault-watcher-only`).
- Rooms need `command_prefix` (default `!pawn`); DMs are free-speak; `/reset` clears the room conversation; `/stats` shows sallm session metrics (also on `pawn-agent chat`).
- Keep `device_id` + `store_path` stable for E2EE. Do not confuse with `queue_producers.matrix` (outbound notifications only).

## Config

`pawnai.yaml` / `pawnai.yml` are auto-discovered and gitignored. Do not stage them; this working copy may contain real tokens.

Precedence (highest first): portal overrides in `{state_dir}/settings.override.yaml`, then env vars, then YAML, then defaults. With an explicit config path (`--config` / `PAWN_AGENT_CONFIG`) the YAML is passed as init kwargs and beats env vars. See `load_config` in `pawn_agent/utils/config.py`. Env vars use `PAWN_` plus `__` nesting:
- `PAWN_DB_DSN`, legacy `DATABASE_URL`
- `PAWN_MODELS__HF_TOKEN`, legacy `HF_TOKEN`
- `PAWN_AGENT__OPENAI__API_KEY`, `PAWN_AGENT__OPENAI__FAST_MODEL`, etc.
- `PAWN_AGENT__SALLM__STATE_DIR`, `PAWN_AGENT__SALLM__MAX_STEPS`, `PAWN_AGENT__SALLM__SOFT_MAX_STEPS`, `PAWN_AGENT__SALLM__PROFILE`, `PAWN_AGENT__SALLM__OTLP_ENDPOINT`
- `PAWN_MATRIX_BOT__ENABLED`, `PAWN_MATRIX_BOT__HOMESERVER_URL`, `PAWN_MATRIX_BOT__USER_TOKEN`, etc.
- `PAWN_VAULT__S3__BUCKET`, `PAWN_VAULT__S3__ACCESS_KEY`, `PAWN_VAULT__S3__SECRET_KEY`, `PAWN_VAULT__S3__ENDPOINT_URL`, etc.
- `PAWN_MATRIX_BOT__NOTIFY_ROOM_ID` for outbound ready-for-review alerts
- `api.cors_origins`, `api.include_system_prompt`, `api.stream_progress`, `api.upload_audio_target`
  (queue_producers name for audio uploads), `api.enable_docs`, `api.whitelist_ips`,
  `api.bruteforce_*` / thresholds — see `ApiSection` in `pawn_agent/utils/config.py`

Chat models are a catalog under `agent.providers`. Each entry pairs an OpenAI-compatible provider (`base_url`, `api_key`) with a sallm compiled profile. The selectable id is `provider@model` (for example `ollama@gemma4:4b`). LiteLLM always sees `openai/{model}` plus that provider’s URL and key. `agent.profiles_dir` is a folder outside the repo; relative profile names also fall back to `pawn_agent/profiles/` (`large.yaml`, 10× token budgets). `agent.default` is the background model. `/model <id>` changes it at runtime and writes `{state_dir}/background_model`; `/model reset` restores the yaml default. Set `native_tools: true` on a catalog model trained on its own call format (Qwen / Bonsai on Ollama) so ReAct steps offer sallm's native `run` function and the provider parses its tool calls; otherwise it mixes `<tool_call>` markup into ```run blocks. Whatever the model writes, sallm's `read_calls` (`sallm/tools/calls.py`) repairs it, and the prompt view replays past calls only in canonical form. Set `vision: true` on a catalog model to let Matrix and Obsidian chat attach images; `/v1/pawn/models` exposes that flag. Each image is captioned once per conversation unless the user re-reads it. Interactive chat and UI jobs send the composer’s id; autonomous work (scheduler, coworker, Matrix, vault watcher, queue without `model`) uses the background default. A legacy `agent.openai` (or anthropic/google/groq/mistral) block still boots when `providers` is omitted. `agent.sallm` is harness settings only (`state_dir`, `max_steps`, `soft_max_steps`, embeddings). Step limits: at `soft_max_steps` (default 25, 0 = off) the agent is nudged to wrap up and clients get a `step_limit` progress event while the turn continues; at `max_steps` (hard stop, default 60) no more tools run, the agent answers in plain text (tool fences stripped) with what is done and left, and non-voice answers get a "Stopped at the step limit" notice (`step_limit_notice` in `sallm_session.py`). Optional Tempo: `agent.sallm.otlp_endpoint` / `metrics_port` (off by default for the server).

Default DB uses PostgreSQL on port `5433` and requires `pgvector`.

## Testing Pointers

- `tests/conftest.py` has minimal audio/DB fixtures.
- Scheduler coverage: `tests/test_agent_scheduler.py`.
- Sallm harness: `tests/test_sallm_registry.py`, `tests/test_sallm_cli_tools.py`, `tests/test_pawn_agent_cli.py`, `tests/test_push_queue_message.py`.
- Queue listener coverage: `tests/test_agent_queue_listener.py`.
- Matrix bot helpers: `tests/test_matrix_bot.py`.
- Vault: `tests/test_vault_store.py`, `tests/test_vault_transcript.py`, `tests/test_vault_tasks.py`, `tests/test_vault_watcher.py`.
- HTTP API: `tests/test_api_chat_compat.py` (OpenAI/Copilot compat), `tests/test_api_jobs.py` (jobs + `/v1/pawn/chat`).
- Connectors: `tests/test_connectors.py` (call validation, browser choice, command round trip, Outlook normalization, calendar mirror, Copilot threads).
- Browser: `tests/test_browser.py` (browse_read/act args, CRX keying, worker round trip with a fake Browse, CliTools, research), `tests/test_pulses.py` (recipes, hashes, browse_run checks, conditions, firing, repair, inbox approval, chat edits/undo/brief/cards), `tests/test_portal_pulses.py` (Pulses tab API, chat pulse cards), `tests/test_pulse_feed.py` (feed ingest, display spec, subscriptions, reactions, digests, wire cards, feed tools).
- Assistants: `tests/test_assistants.py`, `tests/test_voice_contract.py`, `tests/test_devices_api.py`, `tests/test_device_commands.py`.
- Coworker extraction / emergence: `tests/test_coworker_extract.py`, `tests/test_coworker_extract_windows.py`, `tests/test_emergence_observations.py`, `tests/test_emergence_labels.py`, `tests/test_emergence_subjects.py`; `tests/test_emergence_db.py` runs the full loop on Postgres when `EMERGENCE_TEST_DSN` points at a migrated, empty database.
- Triage outbox (effects, bulk, `item_notes`, watcher scan): `tests/test_item_effects.py`; lanes, backfill, proposal dedupe: `tests/test_inbox_admission.py`; expiry, budget, resurfacing: `tests/test_inbox_expiry.py`; board, impact actions, review/People sections: `tests/test_inbox_board.py`.
- Source mute / item mute / checks: `tests/test_source_mute.py`; guided tasks, task proposals, include-muted, importance: `tests/test_item_task.py`.
- Usage & analytics: `tests/test_usage_ledger.py` (hook, scopes, buffer, prune), `tests/test_analytics.py` (aggregation, routes).
- Portal backend: `tests/test_portal_api.py`, `tests/test_portal_inbox.py`, `tests/test_portal_settings.py`, `tests/test_portal_import.py`, `tests/test_file_index.py`, `tests/test_sessions_api.py`, `tests/test_planner.py`, `tests/test_speakers_api.py`, `tests/test_brainmap.py`, `tests/test_boards.py`, `tests/test_board_case.py`, `tests/test_board_shift.py`, `tests/test_board_web.py`, `tests/test_board_chat.py` (user boards; night job: `tests/test_emergence_boards.py`), `tests/test_link_preview.py`, `tests/test_portal_styles.py`, `tests/test_portal_notes.py` (saves, metadata, recent edits, encrypted notes; portal side: `draftEngine.test.ts`, `noteCrypto.test.ts`).
- Backups / storage diagnostics: `tests/test_backup.py` (archive, run, verify, prune, restore, pg plans with a fake S3), `tests/test_storage_health.py` (bucket stats, health levels, cache, routes).
- Player / playlists: `tests/test_playlists.py`, `portal/src/lib/queue.test.ts`.
- Library / reader / narration: `tests/test_library.py`, `tests/test_narration.py`, `tests/test_media.py` (audio items, signed media, resolver, playback devices), `tests/test_tts_worker.py` (worker protocol with the `fake` engine, voice store), reader cases in `tests/test_link_preview.py`.
- Portal: `make portal` (vue-tsc + Vite build), `make portal-test` (vitest + jsdom: `portal/src/**/*.test.ts`, anchoring). `VITE_PAWN_MOCK=1 make portal-dev` runs against the in-browser mock (`portal/src/api/mock.ts`).
- Plugin (frozen): `cd obsidian-plugin/pawn && npm run build` (bumps the `manifest.json` patch version, then `tsc -noEmit`); no JS test runner. CI sets `CI=true`, which skips the bump so an `obsidian-plugin-v*` tag still matches the manifest. `make dist` in that directory (or `make obsidian-plugin-dist` from the repo root) writes `pawn.zip` (`pawn/main.js`, `manifest.json`, `styles.css`). `.github/workflows/obsidian-plugin.yml` uploads that zip as the `pawn-obsidian-plugin` artifact and, on an `obsidian-plugin-v*` tag whose version matches `manifest.json`, publishes it on the GitHub release.
- Browser companion extension: plain MV3 JS (no bundler). `make browser-extension` verifies files, the generated `content/anchoring.js` and JS syntax; `make browser-extension-dist` writes `pawn-capture.zip` (Chrome `service_worker`) and `pawn-capture-firefox.zip` (`background.scripts` + sidebar). API tests: `tests/test_web_notes.py`. See `docs/BROWSER_COMPANION.md`.
- Thunderbird capture add-on: plain MV3 JS (no compile). `make thunderbird-extension` verifies files; `make thunderbird-extension-dist` writes `pawn-capture-thunderbird.xpi`. Companion window (no docked sidebar API). See `docs/THUNDERBIRD_CAPTURE.md`.
- No CI workflows are present in `.github/workflows/`.

## Constraints / Gotchas

- `pawn_diarize/core/__init__.py` lazy-loads heavy ML modules via `__getattr__`; keep lightweight commands from importing pyannote/NeMo accidentally.
- `pawn_core.database.Base` is the shared SQLAlchemy declarative base. Package-specific models must inherit from it.
- `alembic.ini` intentionally omits `sqlalchemy.url`; `migrations/env.py` reads `PawnConfig().db_dsn`.
- Prefer structured DB/API helpers over parsing human-readable tool output. Only parse rendered output where compatibility requires it.
- Keep secrets out of commits, especially `pawnai.yaml`.
- CliTool subprocesses inherit the parent environment and discover `pawnai.yaml` / `PAWN_*` the same way as the host process.
- Vault Sync Engine: asymmetric storage and client-side encryption must stay off so Pawn can read/write plain Markdown keys.
