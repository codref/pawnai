# Matrix bot

Inbound Matrix chatbot as a `pawn-server serve` worker. Agent turns run **in-process**
(same CliTools / skills / sallm memory as `pawn-agent chat`) — the bot does not call
the HTTP API.

## Install

```bash
uv sync --extra matrix
```

Optional E2EE support comes from `matrix-nio[e2e]`.

## Config

Add a `matrix_bot:` block to `pawnai.yaml` (see `pawnai.example.yaml`):

```yaml
matrix_bot:
  enabled: true
  homeserver_url: https://matrix.example.com
  user_id: "@pawn:example.com"
  user_token: "syt_..."       # prefer token; or set user_password
  device_id: PAWNBOT01        # keep stable with store_path
  device_name: pawn-matrix
  store_path: .matrix-store
  command_prefix: "!pawn"
  inviters:
    - "@you:example.com"
```

Env vars use `PAWN_MATRIX_BOT__*` (e.g. `PAWN_MATRIX_BOT__ENABLED=true`).

`queue_producers.matrix` is the outbound notification path for `queue_push`.
When `matrix_bot.notify_room_id` is set, the inbound bot also starts a shared
consumer that posts those alerts into that room (no second Matrix login).

```yaml
matrix_bot:
  notify_room_id: "!room:matrix.example.com"
```

Alerts link to the portal at `sharing.public_url`, and to a dead drop with
`sharing.notify_drops`: see [SHARING.md](SHARING.md#notifications).

## Run

```bash
# With API / queue / scheduler as configured
pawn-server serve

# Bot only (no HTTP)
pawn-server serve --matrix-only

# Force off even if enabled in YAML
pawn-server serve --no-matrix
```

`--matrix-only` and `--scheduler-only` cannot be combined.

## Chat behaviour

| Context | Behaviour |
|---------|-----------|
| DM (≤2 members) | Free-speak; every text message is a turn |
| Group room | Message must start with `command_prefix` |
| `/reset` | Clears sallm conversation for that room |
| `/stats` | Session stats (skill, messages, memory, last-turn tokens) |
| `/vision` | Whether the background model is vision-ready |
| `/vision refresh` | The next image in this room is captioned again |
| Image in a DM | Starts a turn when the background model has `vision: true` |
| Image in a room | Same prefix rule as text. A filename-only image is ignored |
| Session key | `matrix:{room_id}` (chat memory, not diarization id) |

Discover diarization sessions with the `sessions_list` tool, same as CLI/API chat.

A vision model is a catalog entry with `vision: true`. Dropping an image in a DM (or a prefixed image in a room) sends those bytes as the question. Follow-up text keeps using the same room session, so the picture stays in view without a second caption. `/vision refresh` forces the next image to be read again. Encrypted media is decrypted after download; a message the bot cannot decrypt still gets the usual verification reply.

## Progress while the agent works

Long ReAct turns can exceed Matrix’s ~30s typing timeout. When enabled (defaults):

1. The bot reacts `⏳` on your message and posts a short **Working…** status.
2. As control/tool Tracer events fire, that status message is **edited** in place
   (e.g. `Skill: sessions…`, `Ran sessions_list…`, `Thinking…`).
3. Typing is refreshed every ~20s until the turn ends.
4. The status event is edited into the final answer (extra chunks send as new
   messages if the reply is huge). The reaction becomes `✅` or `❌`.

Config knobs under `matrix_bot:`:

```yaml
progress_updates: true    # live status message edits
progress_reactions: true  # ⏳ / ✅ / ❌ on the user event
```

Set either to `false` to disable that channel. Slash commands (`/reset`, `/stats`)
skip progress UI and still clear typing afterward.

## Notes

- Reuse the same `device_id` and `store_path` across restarts; a new device id in
  encrypted rooms often causes silent drops until verification.
- Invites are accepted only from `inviters` when that list is non-empty.
- Runs are persisted in `agent_runs` with `source=matrix`.
- Sync uses `set_presence=online` and reconnects with backoff on transport
  failures so Element presence stays green while the worker is up. Transient
  nio `next_batch` validation warnings usually mean a bad `/sync` body (proxy
  timeout / homeserver blip); the bot logs them and re-asserts online.

## Device verification (Element red shield)

matrix-nio 0.26 has Element interop bugs (hex commitment, MAC v1/v2 mismatch).
The bot patches these on startup.

1. Dismiss any stuck Element verify dialog.
2. Restart `pawn-server serve --matrix-only` — log must include
   `Patched matrix-nio SAS for Element (commitment + MAC v2)`.
3. Element (as the bot) → Sessions → `pawn-matrix` → Verify.
4. When emojis appear (same as bot log), click **They match**.
5. Success log: `Marked device verified` and ideally
   `Device verification MAC exchanged`.
