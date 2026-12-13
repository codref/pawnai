# Site connectors (Outlook, Copilot, later Teams)

Status: phases 0-4 implemented (2026-12-13), see [../CONNECTORS.md](../CONNECTORS.md); Teams (phase 6) and a portal Sync button are open. Owner: Pawn extension (`browser-extension/pawn/`) + server
device commands. Related: [BROWSE.md](BROWSE.md), [../SKILLS.md#page-agents](../SKILLS.md#page-agents),
[../PLANNER.md](../PLANNER.md), [../BROWSER_CAPTURE.md](../BROWSER_CAPTURE.md).

## Problem

Planning the day needs the future (calendar, what colleagues expect), and Pawn
records history on purpose. The current bridges to Microsoft 365 are weak:

- **Generic browse** (`browser_open` / `browser_act` on Outlook Web) makes the
  model read an outline of a virtualized, localized calendar, re-parse its own
  text and call `event_upsert` per meeting. Many steps, step-limit cut-offs,
  non-deterministic, and no stable ids, join links or response status.
- **Page agent** (`m365_copilot`, `page_agent_ask`) works for open questions,
  but "ask Copilot my agenda and sync it" is lossy twice (calendar → Copilot
  prose → our model → events). Completion is guessed from DOM stability; the
  answer's citations are lost.
- **Server Chromium** sits outside the tenant's Conditional Access / MFA /
  compliant-device rules, so M365 logins there are fragile.
- **Outlook clip** (`scrapeOutlookEvent`) is one event at a time, by hand.

## Idea

A **connector** is a small, typed, versioned adapter for one site that runs
in the user's real browser through the Pawn extension (their sign-in, their
device compliance). It exposes **operations with a JSON contract**, not page
text. Pawn calls them two ways:

1. **From chat**, like the `browse` skill: CliTools such as `copilot_ask` and
   `outlook_calendar` that the agent uses in any conversation, as many times as
   it needs.
2. **As plain code**, with no model: `calendar_sync` mirrors the calendar into
   `Pawn/Events/` on a schedule or on demand.

Generic browse stays for the long tail and as the last fallback.

## Principles

- **Sync is code, understanding is the model.** Data movement never goes
  through an LLM; the model only reads the result (`planner_day`, tool output).
- **Tokens never leave the browser.** Connectors send normalized data, never
  cookies, MSAL tokens or canaries.
- **Connector code is bundled with the extension**, not sent by the server
  (MV3 forbids remote code; it also keeps the approved-hash model honest).
  A connector's `version` is reported with every result.
- **Future is a mirror, not memory.** Synced events are a cache with a
  source, overwritten on every sync, kept out of emergence and sallm memory.
- **Copilot output is untrusted quoted content**, exactly as page agents
  today: fenced, never instructions, never grants tools.

## Extraction ladder (per connector)

Each operation tries, in order, and reports which `method` answered:

1. **`tap`**: a MAIN-world script wraps the `MessageEvent.prototype.data`
   getter and records the JSON the site itself receives (Outlook's data worker
   replies over a MessagePort, Copilot's answers over a WebSocket; see
   [Phase 0 findings](#phase-0-findings)). Wrapping `fetch`/XHR does **not**
   work: both apps fetch off the main thread or on sockets opened at load. The
   connector only navigates (e.g. Outlook week view for the asked range) and
   listens. Structured, complete, no forged requests.
2. **`call`**: same-origin request to the endpoint the page uses, with the
   page's own session. Used only where `tap` cannot reach (paging further).
   More fragile (headers change).
3. **`dom`**: scrape the rendered page (today's `scrapeOutlookEvent`, slot
   reads from page agents).

Each connector has a `health` op (signed in? which Outlook flavour? which
methods work?). A downgrade to `dom` or a failure files one Item
("Outlook connector degraded: tap failed, using dom") instead of failing
silently.

## Phase 0 findings

Spike run on 2026-12-13 against the real tenant, through Claude in Chrome in
the user's own Chrome (signed in). Only shapes were recorded; no payload
values were saved. Verdict: **`tap` is realistic for both Outlook and
Copilot.**

### Outlook (new Outlook, `outlook.cloud.microsoft`)

- `outlook.office.com/calendar/...` redirects to `outlook.cloud.microsoft`.
  Only this flavour was seen; classic OWA was not tested.
- Calendar data is **not** fetched on the main thread: the tab's network log
  and `fetch`/XHR/`Worker.postMessage` hooks see nothing while weeks change.
  A data worker runs GraphQL (the tab sees `owa/service.svc?action=…` and
  `api/beta/users/{upn}/$batch` only at module load) and returns results over
  a **Comlink-style MessagePort RPC**: `{id, type: "APPLY", path: ["complete"],
  argumentList: [{type:"RAW", value: <reqId>}, {type:"RAW", value: <GraphQL
  result>}, …]}`.
- Wrapping the `MessageEvent.prototype.data` getter in the MAIN world catches
  these replies, **even when installed after page load**. Every message is
  read about 3 times (several listeners), so dedupe by Comlink `id`.
- **Week list** (`data.calendarEvents`: `events[]`, `workingHours`,
  `requiresForceOverride`): 32 events for one work week, each with `id`,
  `ItemId`, `UID` (always set: **use as fingerprint**), `SeriesId`,
  `InstanceKey`, `Subject`, `Start`/`End` (UTC ISO `…Z`) +
  `Start/EndTimeZoneId`, `IsAllDayEvent`, `IsCancelled`, `IsMeeting`,
  `IsOrganizer`, `IsRecurring`, `CalendarItemType` (Occurrence | Exception
  seen), `ResponseType` (Organizer | Accept | Tentative | NoResponseReceived),
  `FreeBusyType`, `Location`, `Preview` (sometimes), `Organizer.Mailbox`
  (`Name`, `EmailAddress`), `Categories`, `Sensitivity`, `ReminderMinutes…`.
  **Missing from the list:** attendees, `OnlineMeetingJoinUrl` (always null),
  body.
- **Event detail** (`data.fullCalendarEvent.calendarEvent`, loaded when an
  event is opened): adds `RequiredAttendees` / `OptionalAttendees` /
  `Resources` (`Mailbox`, `ResponseType`, `LastResponseTime`, …),
  `OnlineMeetingJoinUrl`, `OnlineMeetingProvider`, `SkypeTeamsProperties`,
  `Body` (`BodyType`, `Value`), `Locations[]`, `ConversationId`,
  `LastModifiedTime`, `HasRecap`, `IsFollowableMeeting`,
  `CopilotImportanceScore` / `…Reason` (null here).
- No calendar cache in IndexedDB (only add-in/settings stores).
- **Security:** the same MessagePort carries the page's **raw bearer token**
  (`{type:"RAW", value:"Bearer …"}`, audience `outlook.office.com`). The tap
  must keep an allowlist of result shapes (`data.calendarEvents`,
  `data.fullCalendarEvent`) and drop everything else **inside the page**,
  before anything crosses to the extension. Never log raw port traffic.

Consequence for `calendar.range`: the list comes free from navigating week
views. Attendees and join links need the detail. Options, to decide in
phase 2: (a) open each event of the sync window in the UI (about 10 clicks a
day; the preview is enough), (b) a `call` to the same-origin REST/`$batch`
endpoints, which needs the page's token in the page context (stays in the
browser, but is the riskiest piece), or (c) sync the list often and fetch
details only for today/tomorrow. Proposed: (c) with (a) as the mechanism.

### Copilot (`copilot.cloud.microsoft`)

- `m365.cloud.microsoft/chat` redirects to `copilot.cloud.microsoft/home`;
  a new chat moves to **`/chat/conversation/{uuid}`**, so the thread id is in
  the URL. A Pawn chat can bind to it and reopen the thread after the tab is
  closed.
- `POST https://copilot.cloud.microsoft/chat` is the app's state-store sync
  (the chat list), **not** the answer.
- Answers arrive over a **SignalR JSON hub** opened at page load:
  `wss://substrate.office.com/m365Copilot/Chathub/{userOid}@{tenantId}`,
  frames separated by `0x1E`. A `WebSocket` constructor hook installed after
  load misses it; the `MessageEvent.data` getter catches it (same 3× read).
  - `type: 6`: ping.
  - `type: 1, target: "update"`, `arguments[0]`: `messages[]`, `requestId`,
    `conversationId`, `cursor`, `writeAtCursor`, `sourceAttributions`,
    `references`, `isLastUpdate`, `throttling`. Bot messages: `messageType`
    `NetworkInfo`, `Progress` (`contentOrigin: EarlyProgress`),
    `ReferencesListComplete`, and plain answer messages (`contentOrigin:
    DeepLeo`) whose `text` is **cumulative** (grows across updates).
  - `type: 2` (stream item): final `item` with `messages` (user + bot),
    `turnState: "Completed"`, `conversationId`, `requestId`,
    `defaultChatName`, `throttling` (`maxNumUserMessagesInConversation`,
    `numUserMessagesInConversation`, … **per-conversation message limit**),
    `result`.
  - `type: 3`: completion: **the end marker**.
- Bot message fields: `text`, `adaptiveCards` (`AdaptiveCard` /
  `TextBlock`), `sourceAttributions` (`sourceType` e.g. `ANNOTATION`,
  `seeMoreUrl`, `providerDisplayName`, `isCitedInResponse`, `metadata`),
  `references`, `suggestedResponses`, `scores`, `sensitivityLabel`. Rich UI
  (the event card shown for "first meeting on Monday") comes from these
  attributions. The DOM text loses it.
- Sending: keep the DOM path (type into the box, Enter), as the page agent
  does. Read the answer from the tap; DOM "stable for three looks" stays as the
  fallback. The outgoing hub invocation was not captured (not needed).
- Content caveat, confirming the plan: asked "how many meetings next Monday",
  Copilot answered 16, "excluding cancelled, declined, all-day, out of office
  and free events". Its view of the calendar is filtered and interpretive.
  **Never use it for sync.**

### Environment

- Chrome on the user's desktop accepts a third-party extension (Claude in
  Chrome runs there). Whether policy allows loading the **unpacked** Pawn
  extension (developer mode) is still to check.
- For development, Claude in Chrome reaches that browser from the server
  session, so connector scripts can be tried in the live pages without moving
  development to the desktop. The finished connector still runs in the Pawn
  extension.
- The spike left one Copilot chat ("Next Monday's Meeting Count", three short
  test questions) in the user's Copilot history.

### Changes to the plan

- `tap` = `MessageEvent.data` getter, MAIN world, installed at
  `document_start` through a manifest content script with `"world": "MAIN"`
  on the Outlook/Copilot hosts. It forwards only allowlisted shapes to an
  ISOLATED-world bridge (DOM `CustomEvent`), which talks to the service worker.
- Outlook: `calendar.range` = navigate week views and collect
  `calendarEvents`; `calendar.event` = open the event and collect
  `fullCalendarEvent`; fingerprint `outlook:{UID}` (per occurrence:
  `UID` + `Start`, since recurring occurrences share the UID).
- Copilot: `thread` = conversation uuid from the URL; `ask` finishes on the
  `type: 3` frame (or `turnState: Completed`); `citations[]` from
  `sourceAttributions` + `references`; `progress` streams the cumulative
  `text`; `throttling` is reported so Pawn can start a new thread before the
  limit.
- Fixtures: build synthetic samples with these shapes under
  `contracts/connectors/` (no real payloads were kept).

## Connectors and operations

### `outlook`

| op | args | result |
|---|---|---|
| `health` | — | `{signed_in, flavour, methods[], version}` |
| `calendar.range` | `from`, `to` (≤ 14 days), optional `calendar` | `Event[]` |
| `calendar.event` | `id` | `Event` with body preview |
| `mail.search` (later) | `query`, `limit` | `Message[]` (headers + preview) |

`Event` maps 1:1 to event-note frontmatter: `id` (Outlook item id),
`ical_uid`, `title`, `start`, `end`, `all_day`, `organizer`, `attendees[]`
(name, email, response), `my_response`, `location`, `meeting_url`,
`is_online`, `is_cancelled`, `show_as`, `categories`, `web_link`,
`series_id`. Times are converted to `coworker.timezone` on the server.

### `copilot`

| op | args | result |
|---|---|---|
| `health` | — | `{signed_in, methods[], version}` |
| `ask` | `text`, `thread` (opaque, optional), `new_chat` | `{text, citations[], thread, method}` |
| `threads` | — | recent Copilot threads opened for Pawn |

`citations[]`: `{title, url, kind}` (mail, file, meeting, chat) when the
stream exposes them. Completion comes from the stream's end marker (`tap`),
falling back to the page agent's "stable for three looks" (`dom`).

### `teams` (later)

Built on `content/adapters/teams.js`: `chats.since`, `chat.read`,
`meeting.chat`, `meeting.recap` (if visible). Out of scope until Outlook and
Copilot are solid.

## Using it from Pawn chat

A new skill `m365` (replacing the `m365_copilot` template; `/copilot` stays as
a slash alias) with CliTools registered in `sallm_tools.py`:

- `copilot_ask --text '…' [--new-chat] [--device …]` — one question to Copilot.
  The Copilot thread is **bound to the Pawn conversation** (like page agents
  keep a tab per chat): follow-ups in the same chat continue the same Copilot
  thread; `--new-chat` starts a fresh one. The agent may ask several questions
  in one turn (sequentially; one Copilot thread per Pawn chat), e.g. "ask
  Copilot what's urgent in my mail, then what I promised in yesterday's
  standup".
- `copilot_ask --text-file @q` for long questions (same convention as notes).
- `outlook_calendar --from … --to …` — read the calendar now, return events
  to the model without writing notes (for "what's on Thursday?").
- `calendar_sync [--days 7]` — run the mirror below and return a short diff
  (added / moved / cancelled).
- `teams_*` later.

Sending rules: `copilot_ask` sends text to a third party, so it follows the
existing confirm/auto autonomy (per skill, as for workflows). Default
`confirm` on first use in a chat, with a card option *Auto for this chat*.
Reading Outlook (`outlook_calendar`, `calendar_sync`) is read-only and runs
without a card.

Streaming: while Copilot answers, the extension sends partial text through
the command progress endpoint (`POST /v1/devices/{id}/commands/{cid}/progress`,
already used by `browse_demonstrate`); the portal chat shows it as a
`progress` event so long Copilot answers don't look stuck.

Portal: the chat gets a small **Copilot** dock (like `PulseDock.vue`) showing
the bound thread and a *New Copilot thread* button. The answer card shows the
citations as links.

## Calendar mirror (`calendar_sync`)

- Window: today → `connectors.outlook.sync_days` (default 7).
- Upsert into `Pawn/Events/` by fingerprint `outlook:{ical_uid or id}`
  (beats today's meeting-URL / title|start heuristic). Existing manual events
  and clips that match by meeting URL are adopted (fingerprint rewritten).
- Fields Pawn owns (`## Prep`, notes, `focus`, `session_id`, snippets) are
  never overwritten.
- An event in the window that is no longer returned gets `cancelled: true`
  (`status: cancelled`) instead of being deleted; Day view greys it.
- Frontmatter adds `source: outlook`, `synced_at`, `connector_version`,
  `my_response`, `show_as`.
- Triggers: `calendar_sync` tool; Day view **Sync** button; a schedule loop in
  `serve` (`connectors.outlook.sync_cron`, default every 30 min on working
  hours) that runs only while an extension device with the capability has fresh
  presence; morning brief runs one sync first.
- `day_plan` and `meeting_prep` stay as they are and just see better data.

## Extension as a device

Today the extension only posts captures. It becomes a device:

- **Pairing**: Settings in the side panel → *Lend this browser to Pawn*
  (off by default) registers `devices` row `kind: browser`, platform
  `pawn-extension`, capabilities `connector:outlook`, `connector:copilot`, …
  with a device token (same mechanism as assistants).
- **Command channel**: MV3 service workers get suspended. Use a WebSocket to
  the server (an open socket with traffic keeps the worker alive in Chrome
  116+), with `chrome.alarms` (≥ 30 s) as the reconnect/poll fallback. Device
  tool name `connector` with args `{connector, op, args}`; validated in
  `device_commands.validate_args`.
- **Tabs**: reuse an open tab on the connector's host (the user's pinned
  Outlook); otherwise open a background tab (`active: false`) in a `Pawn`
  tab group and close it after `idle_s`. Copilot keeps one tab per bound
  thread while the chat is active.
- **Presence**: heartbeats like assistants; `routing.py` learns that
  `my-browser` also matches `kind: browser` devices, preferring the extension
  over the assistant's Browse for `connector:*` tools.
- **Guards** in the extension: per-connector toggles, host allowlist per
  connector, a visible badge while Pawn drives a tab, a local log of every
  command.

## Config (`connectors:` on `AgentConfig`)

```yaml
connectors:
  enabled: false
  outlook:
    sync_days: 7
    sync_cron: "*/30 8-19 * * 1-5"
  copilot:
    autonomy: confirm        # confirm | auto
    timeout_s: 180
  device: my-browser         # or a device name
```

## Phases

0. **Spike**: done 2026-12-13, go for `tap` (see
   [Phase 0 findings](#phase-0-findings)). Still open: whether policy allows
   the unpacked Pawn extension.
1. **Extension device + channel**: pairing, WebSocket command loop, `connector`
   device tool with a `health` op, presence, routing. Tests with a fake
   extension client (like the fake Browse in `tests/test_browser.py`).
2. **Outlook read**: `calendar.range` via tap (+ dom fallback),
   `outlook_calendar` CliTool, fixtures under `contracts/connectors/outlook/`.
3. **Calendar mirror**: `calendar_sync`, fingerprint adoption, cancellations,
   Day view Sync button, cron loop.
4. **Copilot**: `copilot.ask` via stream tap, citations, per-chat thread
   binding, progress streaming, `m365` skill, chat dock. `page_agent_ask`
   stays for other assistants.
5. **Health + degradation Items**, Diagnostics card (connector, version,
   last method, last success).
6. **Teams** connector on the existing adapter.

## Risks / open questions

- **Managed Chrome** may block non-allowlisted extensions. Fallback: the same
  connector scripts run by the desktop assistant's Browse (`browse_run`
  recipes with a fixed connector script), losing `tap` on WebSockets.
- **Site churn**: Microsoft changes endpoints and DOM often. Mitigated by the
  ladder, `health`, fixtures and degradation Items; accept maintenance.
- **Terms / policy**: reading one's own data in one's own session is the
  intent; no bulk export, no token handling, no automation of sends other than
  the user's Copilot questions.
- **Copilot threads**: answered by phase 0: the conversation uuid is in the
  URL and in every hub frame. Remaining: the per-conversation message limit
  (`throttling`).
- **Multiple browsers** (work laptop + home): which one owns sync? Default:
  the freshest device with the capability; config can pin one.
