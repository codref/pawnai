# Voice protocol

The contract between pawn-server and the voice assistants: the Linux
`pawnai-assistant` (Python) and the Android `pawnai-assistant-android`
(Kotlin). Both clients implement it by hand, so this page and the golden
files in [`contracts/`](../contracts) are the source of truth.

- `contracts/voice/*.sse`: golden SSE transcripts.
- `contracts/voice/cases.json`: what a client must make of each transcript.
- `contracts/utterances/shared.fixtures`: phrases both clients route to the
  same local intent. `linux-aliases.txt` maps the Android intent names to the
  Linux ones. `misheard.fixtures` measures intent models instead (EDGE_PROTOCOL.md).

`tests/test_voice_contract.py` checks that the server still produces the
golden files. Each client replays them in its own tests. After changing the
protocol, update `contracts/`, then run:

```bash
scripts/sync-contracts.sh          # copy into ../pawnai-assistant and ../pawnai-assistant-android
scripts/sync-contracts.sh --check  # fail when a copy is stale
```

The copies land in `tests/contracts/` (Linux) and
`skill-testkit/src/main/resources/contracts/` (Android). Never edit them
there.

Device registration, presence, commands and wake-word training are in
[ASSISTANTS.md](ASSISTANTS.md).

## Voice turn: `POST /v1/pawn/voice`

Auth: `Authorization: Bearer <api token>`.
Request: `Accept: text/event-stream`, a JSON body:

| field | type | notes |
|---|---|---|
| `conversation` | string | Required and must start with `voice:`. Registered devices get it from `POST /v1/pawn/voice/session` (below). Unregistered clients make their own (`voice:` + a random id). |
| `message` | string | Required. `/reset` clears the conversation and ends its thread. |
| `access` | `chat` \| `full` | `chat` exposes no tools. `full` is the stock pawn surface. The client picks the level after an unlock. |
| `lang` | string | `it` (default) or `en`. Shapes the spoken style. |
| `device_id` | string? | The registered assistant sending the turn. Links the conversation to it for hand-off and the portal mirror. |
| `model` | string? | Catalog id (`provider@model`, from `GET /v1/pawn/models`) the assistant picked in its Brain setting. See [Voice model](#voice-model-and-fallback). |

Errors before the stream starts:
- `400`: the conversation does not start with `voice:`.
- `422`: the message is empty.
- `401`: the token is wrong.

### Events

Events arrive in order, as `event: <name>` plus one `data:` JSON line.
Lines starting with `:` are keep-alives, sent while the agent works; ignore
them.

| event | data | client action |
|---|---|---|
| `progress` | `{kind, text}` | Optional status line ("Ran planner_day"). Never speak it. |
| `answer` | `{content, access, controls[], display?}` | `content` is spoken: at most `devices.voice_max_sentences` (default 6) / `voice_max_chars` (800). `display` is Markdown for the screen only, never spoken. When the answer was longer than that, `content` stops at a sentence and ends with "Il resto è sullo schermo." and `display` holds the complete text: show it. |
| `error` | `{message}` | Say a short failure line. The turn has no answer. |
| `done` | `{conversation, run_id?, access?, model?}` | Always last. `run_id` matches `agent_runs`. `model` is the catalog id that answered. |

`controls` lists actions the agent asked the client to take:
- `end`: release the floor (stop listening for follow-ups). The session
  stays open: the next wake word continues it.
- `lock`: drop back to `chat` access now.

`progress` with `kind: "fallback"` means the voice model failed and the
server is retrying the turn on the next model; clients may show it.
Golden: `contracts/voice/fallback.sse`.

Ignore unknown controls and unknown fields; the server may add new ones.

The stream sends `X-Accel-Buffering: no`, so nginx passes progress and
keep-alives on at once. A client's read timeout therefore only has to outlast
the keep-alive interval (`api.stream_keepalive_seconds`), not the whole turn.
When the client hangs up, the turn still runs to its end and is recorded: its
answer is in the portal chat and in the conversation's next turn.

### Quick drops by voice

A message that starts with `nota:`, `nota,`, `note:`, `drop:`, `appunta:`,
`annota:` or `segna:` (colon or comma required) is saved as a quick drop and
never reaches the model, so it works in locked `chat` access. The reply is one
`answer` (`content` is `Annotato.` / `Noted.`, `Già annotato.` for a repeat,
`controls: []`) and `done` with `run_id: null`. Golden: `contracts/voice/drop.sse`.
A leading `!task` also extracts tasks. Clients that match the intent locally
(`note.drop`) can call `POST /v1/assistants/drops` instead and skip the round
trip through a conversation. See `docs/plans/QUICK_DROP.md`.

## Rolling session: `POST /v1/pawn/voice/session`

A registered assistant keeps one rolling conversation, so pawn remembers
what was said at the last wake word instead of starting from zero each time.

Request: `{device_id, lang?, new?}`. Response (golden
`contracts/voice/session.json`):

| field | notes |
|---|---|
| `conversation` | The key to send on every turn: `voice:{device_id}:{stamp}`. |
| `resumed` | `true` when an existing session was continued. |
| `turns`, `started_at`, `last_turn_at` | For the client's status line. |
| `access` | Always `chat`: an unlock never survives a new wake. |
| `model` | The voice model the server will use when the turn sends none. |

Rules:
- The newest `active` session of the device is resumed while its last turn
  is younger than `devices.session_idle_hours` (default 8). Otherwise, or
  with `new: true` ("nuova conversazione", intent `pawn.new`), older sessions
  of the device are ended and a new one is opened.
- Only `/reset` and `new: true` end a session. The `end` control does not.
- Clients call it when a conversation starts (wake word) and may cache the
  key until their own idle timer says it could have rolled over.
- `404`: unknown device; fall back to a local `voice:<random>` key.
- A session with no turns yet is not offered for hand-off.

## Voice model and fallback

Turns run on, in order, keeping only catalog ids and dropping repeats:

1. the request `model`, when `devices.allow_device_model` is true (default);
2. `devices.voice_model` (empty: the background model);
3. each of `devices.voice_fallback_models`.

When a model raises before it produced an answer, the server emits
`progress {kind: "fallback"}` and runs the same turn on the next one. When
all fail, the usual `error` event is sent. The conversation history is kept
across a model switch. `voice_model`, `voice_fallback_models` and
`session_idle_hours` are editable in the portal Settings tab.

## Assistant LLM chain

Each assistant orders its own reply backends, like its TTS engines:

- **Local**: an on-device model (Gemma on Android, llama.cpp on Linux).
- **Pawn**: this server, through `/v1/pawn/voice`.

Local skills always run first and never reach the server. Only a phrase no
local skill matched walks the chain: the first backend that is available
and does not decline answers. A Pawn backend that fails trips a circuit
breaker, so the next phrase goes straight to Local until it recovers.

## Hand-off: "continua qui"

A conversation follows the user from the laptop to the phone and back.

1. `GET /v1/pawn/voice/active?exclude_device=<my id>` returns
   `{thread: {...} | null}`: the newest thread that is `active` and had a
   turn within `devices.handoff_window_s` (default 600 s). Threads held by
   the asking device are skipped.
2. `POST /v1/pawn/voice/{conversation}/claim {device_id}` moves the thread.
   - Returns the thread plus `from_device`.
   - `access` is always `chat` again: an unlock never travels with a
     conversation.
   - `404`: unknown conversation. `409`: the conversation ended or is too old.
3. The client keeps that `conversation` for its next turns. It should say a
   short "Riprendo." and may read back the start of `last_answer`.

## Full access approved on the phone

The laptop cannot do a biometric check, so it asks the phone:

1. Laptop: `POST /v1/pawn/voice/access-requests {device_id, conversation?, minutes}`
   returns `202` with `{id, status: "pending", approver_name, expires_at, …}`.
   - `minutes` is capped at `devices.access_max_minutes` (30).
   - `409`: no phone offers `access_approve`.
2. The server queues the `access_approve` command (an action) on the phone
   and sends it a UnifiedPush wake-up.
3. Phone: shows "Allow *laptop* full access for N min?" and asks for a
   fingerprint or screen lock, then posts `ok` or `denied` as the command
   result. After the prompt it checks `expires_at` again.
4. Laptop: polls `GET /v1/pawn/voice/access-requests/{id}` about every
   second. The `status` becomes `approved` (with `access_until`), `denied`,
   `expired` or `error`.
5. On `approved`, the laptop sends `access: "full"` until `access_until`.

The keypad unlock on the laptop still works as a fallback.

## Device command stream (desktops)

Phones are woken over UnifiedPush and then pull commands. A desktop holds
`GET /v1/devices/{id}/commands/stream` open instead, authenticated with the
device token.

- `event: ready` with `{device_id}`: sent once.
- `event: cmd` with `{commands: [...]}`: the same shape as `…/commands/pending`.
  These rows are now `delivered`.
- `: keep-alive` comments.

For each command, the client runs it and then posts
`POST /v1/devices/{id}/commands/{cid}/result {status: ok|denied|error, result?, message?}`.

- Skip any command whose `expires_at` has passed.
- If the stream drops, reconnect with a backoff, then drain
  `GET …/commands/pending` once.

Tools an assistant may declare in `capabilities`:

| tool | args | notes |
|---|---|---|
| `speak` | `text` | Say it aloud (queue it behind current speech). |
| `notify` | `text`, `title?` | Show it (desktop: a HUD window plus speech). |
| `timer_set` | `seconds`, `label?` | Start a local countdown. All args are strings. |
| `media_play` | JSON `{mode: replace\|append, queue: [{item_id, title, url, kind?, collection?, artist?, seconds?, start_s?}], say?}` | Play library audio. `url` is a signed `/v1/media/…` path: join it to the server URL; no token needed. Speak `say` (queued). |
| `media_control` | JSON `{op: pause\|resume\|stop\|next\|prev\|seek, seconds?}` | `seconds` for `seek`: absolute, or `+N` / `-N`. |
| `access_approve` | `requester`, `minutes`, `request_id?` | Phone only. Biometric confirmation first. |
| `location_now`, `status_now`, `sms_send` | see PHONE_BRIDGE.md | Phone only. |

## Library playback

Direct media commands skip the voice turn (see LIBRARY.md#voice-playback):

- `POST /v1/devices/{id}/media/resolve {target, lang, narrate?}` → `{say,
  queue, pending, items, what}`. Golden: `contracts/voice/media_resolve.json`.
- `POST /v1/devices/{id}/media/progress {item_id, position_s, state,
  seconds?, title?}`, with `state` one of `playing|paused|stopped|finished`.
- `GET /v1/media/{id}?exp=&sig=`: the audio, with HTTP Range.
- `GET /v1/devices/{id}/media/library` and `GET /v1/devices/{id}/media/items?collection=|shelf=|q=&limit=&offset=`:
  read-only browsing (LIBRARY.md#browsing-from-devices). Golden:
  `contracts/voice/media_library.json`.

Golden command stream: `contracts/voice/media_stream.sse` (`cases.json` →
`media_stream`). Fast-path utterances: `contracts/utterances/media.fixtures`,
kept out of `shared.fixtures` until the Android client has a media skill.
