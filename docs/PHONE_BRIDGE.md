# Phone bridge

pawn-assistant (the Android app) can share opt-in context from the phone with
pawn-server, and pawn-agent can read it through tools. Every category is off
by default and is switched on per phone in the app (Settings → Phone bridge).

Status: push half (registration, ingest, purge, read tools) and the server
side of live phone tools (command queue + UnifiedPush wake-up) are
implemented. Migrations `0024` and `0025`.

Laptops register in the same registry (`kind: desktop`) and take commands
over an SSE stream instead of UnifiedPush. Presence, hand-off, phone-approved
access and wake-word training are in [ASSISTANTS.md](ASSISTANTS.md); the
voice protocol is in [VOICE_PROTOCOL.md](VOICE_PROTOCOL.md).

## Data flow

```
phone collectors → outbox → POST /v1/devices/{id}/events → phone_events
                                                        └→ knowledge_chunks (phone_<kind>)
pawn-agent ← phone_events / phone_devices / knowledge_search --kind phone_sms
```

## Setup

1. `alembic upgrade head` (migrations `0024`, `0025`).
2. Optional `devices:` section in `pawnai.yaml` (see `pawnai.example.yaml`).
3. In the app: set the server URL + API token, open **Phone bridge**,
   **Register this phone**, then enable the categories to share.

## API

| Method | Path | Auth | Notes |
|--------|------|------|-------|
| POST | `/v1/devices/register` | shared API token | Body `{name, kind?: phone\|desktop, platform?}` → `{device_id, device_token, name, kind}`. The token is shown once; only its SHA-256 is stored. |
| GET | `/v1/devices` | shared API token | List devices. |
| GET | `/v1/devices/{id}` | device token or shared | Device view. |
| PUT | `/v1/devices/{id}` | device token or shared | `{name?, unifiedpush_endpoint?, enabled_categories?, capabilities?}`. Removing a category **purges** the server copy of it (`purged_categories` in the reply). Unknown capabilities are dropped. |
| DELETE | `/v1/devices/{id}` | device token or shared | Revokes the device and deletes its events and knowledge chunks. |
| POST | `/v1/devices/{id}/events` | device token or shared | `{events:[…]}` (≤ `devices.max_batch`) → `{accepted, duplicates, rejected}`. |
| POST | `/v1/devices/{id}/commands` | **shared token only** | `{tool, args, timeout_s?}`: queue a live tool and wait for the phone. Returns the command view plus `text`. Handy for curl testing; the agent's CLI tools do the same in-process. |
| GET | `/v1/devices/{id}/commands/pending` | device token or shared | Unexpired pending commands; they become `delivered`. |
| POST | `/v1/devices/{id}/commands/{cid}/result` | device token or shared | `{status: ok\|denied\|error, result?, message?}`. `409` once the command is final (e.g. `expired`). |
| POST | `/v1/devices/{id}/presence` | device token or shared | `{state: active\|idle\|away, headset?, on_call?, in_session?, last_wake_at?}`. Used by `--device auto`. |
| GET | `/v1/devices/{id}/commands/stream` | device token or shared | SSE for desktops: `ready`, then `cmd` with `{commands}` (rows become `delivered`), plus keep-alives. |
| GET | `/v1/devices/{id}/commands` | shared token only | Command history, newest first (`?limit=`). |
| POST | `/v1/devices/{id}/media/resolve` | device token or shared | `{target, lang, narrate?}` → `{say, queue, pending, items, what}` (LIBRARY.md#voice-playback). |
| POST | `/v1/devices/{id}/media/progress` | device token or shared | `{item_id, position_s, state, seconds?, title?}`: resume point and player state. |
| GET | `/v1/devices/{id}/media/library` | device token or shared | Read-only browse root `{collections, shelves, resume}` (LIBRARY.md#browsing-from-devices). |
| GET | `/v1/devices/{id}/media/items` | device token or shared | `?collection=\|shelf=listen\|music\|q=&limit=&offset=` → `{items, total}` of browse entries. |
| GET | `/v1/devices/{id}/places` | device token or shared | `?from=ISO&to=ISO&trace=true` → map data from `trace` / `place` events (see [Places and maps](#places-and-maps)). No `from`: the latest marks only. |

## Live tools (command queue)

```
phone_* CliTool ─ insert device_commands(pending) ─ POST {"type":"cmd"} → device's UnifiedPush endpoint (ntfy)
                                                                         ↓ wakes the phone
phone: GET …/commands/pending → run (actions: biometric confirm first) → POST …/commands/{cid}/result
CliTool polls the row → ok | denied | error | expired | delivered (answered too late)
```

- The push body never carries data, because ntfy topics may live on a shared
  server. The phone always pulls the command over the authenticated API.
- The phone declares what it will run in `capabilities`, and the server
  refuses anything else. Declare a capability only when its toggle and
  permission are on.
- `expires_at` = creation + `devices.command_timeout_s` (45 s). The phone must
  skip a command whose `expires_at` has passed, **including after a biometric
  prompt**, so a stale SMS is never sent.
- The phone should also drain `…/commands/pending` when the app starts and
  when the push distributor reconnects.

| tool | args | action (biometric) | result fields |
|------|------|--------------------|---------------|
| `location_now` | — | no | `lat`, `lon`, `accuracy_m`, `ts?`, `place?` |
| `status_now` | — | no | `battery_pct`, `charging`, `network`, `ringer` |
| `sms_send` | `to`, `body` | **yes**: show recipient and exact text | — |
| `notify` | `text`, `title?` | no | — |
| `speak` | `text` | no | — |
| `timer_set` | `seconds`, `label?` | no | — |
| `access_approve` | `requester`, `minutes`, `request_id?` | **yes**: "Allow *requester* full access for N min?" | — |

A declined confirmation is `status: "denied"`. A failure is `status: "error"`
with a `message`.

### Event shape

```json
{"kind": "sms", "ts": 1764000000000, "dedup_key": "sms:4711",
 "payload": {"address": "+39…", "name": "Mario", "body": "…", "direction": "received"},
 "text": "optional searchable override"}
```

- `ts`: epoch millis, epoch seconds or ISO-8601.
- `dedup_key`: unique per device; re-sending is safe (counted as `duplicates`).
- Events whose kind is not in the device's `enabled_categories` are rejected,
  so a stale phone outbox cannot leak a category the user just turned off.

| kind | payload fields |
|------|----------------|
| `call` | `number`, `name`, `direction` (incoming/outgoing/missed/rejected), `duration_s` |
| `sms` | `address`, `name`, `body`, `direction` (received/sent) |
| `notification` | `package`, `app`, `title`, `text` |
| `location` | `lat`, `lon`, `accuracy_m`, `place?` |
| `status` | `battery_pct`, `charging`, `network`, `ringer` |
| `trace` | one 15-minute window of sensor recording: `window_s`, `samples`, `motion` (seconds `still` / `walking` / `vehicle` / `unknown`), `distance_m`, `steps?`, `path` (≤ 24 `[lat, lon]` pairs), `accuracy_m?`, `pressure_hpa?`, `temp_c?`, `battery_temp_c?`. `ts` = window start; `dedup_key` = `trace:<window start>` |
| `place` | a marked point: `kind` (`parking` / `place`), `label?`, `lat`, `lon`, `accuracy_m?`, `address?`, `auto` (true = detected parking), `mark_id`. `dedup_key` = `place:<mark id>` |

## Alerts

Android skins that kill background apps also kill the push that should ring a
reminder. A device with the capability `local_alerts` therefore copies what is
coming and rings from its own alarms (`pawn_server/core/device_alerts.py`):

- `GET /v1/devices/{id}/alerts?hours=24` → `{now, reminders, calls, errors}`.
  `reminders` are all open ones, `{id, text, at, state, guess}`; `calls` are
  `{id, start_key, at, brief}`, where `at` is when to ring and `brief` the
  arguments of `call_brief` (docs/PLANNER.md "Call alerts").
- `POST …/alerts/claim {kind: reminder|call, id, start_key?}` when the alarm
  goes off → `{ring}`. `false`: it was done or moved, or a desktop assistant
  that is there takes it. With no connection the device just rings.
- `POST …/reminders/{id}/done` and `…/snooze {minutes | remind_at}`.
- The server waits 45 seconds for the claim before it uses its own channels,
  and only when no desktop assistant is present. A phone that never claims
  costs that delay, nothing more.

Golden: `contracts/voice/alerts.json`.

## Agent tools

- `phone_events --kind … --since 24h|7d|ISO --contact NAME_OR_NUMBER --query TEXT --limit N --device NAME`
- `phone_devices`
- `phone_location_now`, `phone_status_now`, `phone_notify --text … [--title …]`,
  `phone_sms_send --to NUMBER --body TEXT` (live; `--device NAME` when several phones)
- `knowledge_search --kind phone_sms|phone_notification|phone_call` for older content.

- `phone_places --kind all|parking|place|trace --since 24h|7d|ISO --until … --label NAME --device NAME`:
  parking spots, named places and movement, ending with a map block to paste.

They are grouped in the `phone` skill. Voice turns with `access="chat"` get no
tools at all, so phone data is only reachable after the phone-side unlock.

## Places and maps

With **Movement** (`trace`) and **Parking & places** (`place`) shared, the phone
sends a summary per 15-minute window of sensor recording and every marked or
detected parking spot. `pawn_server/core/places.py` turns them into map data:

- `GET /v1/devices/{id}/places` → `{device, from, to, tiles: {url, attribution},
  marks: [{lat, lon, kind, label, address, auto, accuracy_m, ts}],
  path: [[[lat, lon, ts_ms], …], …]` (one list per continuous stretch; a gap of
  more than 20 minutes starts a new one), `heat: [{lat, lon, minutes}]` (150 m
  cells weighted by time spent), `heat_cell_m`, `totals: {windows, distance_m,
  steps, still_s, walking_s, vehicle_s}}`.
- `phone_places` answers "where did I park", "where was I this afternoon" and
  ends with a **map block** the agent copies unchanged into its answer (after
  `[[SCREEN]]` in a voice answer, since speech drops code fences):

~~~
```pawn-block
{"type":"map","title":"Parking","device":"<id>","trace":{"from":"…Z","to":null},
 "points":[{"lat":45.07549,"lon":7.67823,"label":"Parking","kind":"parking"}]}
```
~~~

The block carries the points to pin and, with `trace`, a time range instead of
coordinates: the portal (`components/places/PlacesMap.vue`, Leaflet) and the
Android chat card (osmdroid) fetch the path from `/places` when drawing it, so
an old chat follows retention. The phone fetches only for blocks naming
itself, with its device token. The portal also shows a Places map on the
phone's page in **Assistants** (last 24 h / 7 days / 30 days).

Tiles: `devices.map_tile_url` (`{z}/{x}/{y}` template, default
OpenStreetMap) and `devices.map_attribution`, editable in the portal under
**Settings → Phone & places** together with retention, indexed kinds and
coworker kinds. Use your own tile server or a provider key for heavy use (the
OSM tile policy asks for light traffic).

## Coworker follow-ups (opt-in)

With `devices.coworker_kinds` set (for example `[sms, call]`) and
`coworker.enabled: true`, each **newly ingested** received SMS
(`payload.direction == "received"`) and missed call (`direction == "missed"`)
is passed to the coworker pipeline in a background task after the ingest
reply. Commitments and follow-ups land in `Pawn/Items` and `Pawn/Today.md`
like those from transcripts (`source_kind` `phone_sms` / `phone_call`,
`source_ref` `phone:<device>:<event>`). Duplicates re-sent by the outbox are
not forwarded again; sent SMS, answered or outgoing calls, and other kinds
never are. Default is `[]` (off).

## Retention and privacy

- Events older than `devices.retention_days` are pruned on ingest, together
  with their knowledge chunks (`source_ref = phone:<device>:<event>`).
- Turning a category off, or deleting the device, removes the server copy.
- Device tokens are separate from the shared API token and revocable per phone.
- Coworker Items extracted from phone events (see above) are vault notes and
  item rows of their own; pruning or purging the events does not delete them.
