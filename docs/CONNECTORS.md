# Site connectors (Outlook, Copilot)

Pawn reads your Outlook calendar and asks Microsoft 365 Copilot **in your own
browser**, through the Pawn browser extension. Your Microsoft sign-in, MFA and
device compliance stay where they are; Pawn never sees a password or token.

Design and the findings behind it: [plans/CONNECTORS.md](plans/CONNECTORS.md).

## Setup

1. Load the Pawn Companion extension in Chrome or Edge (`browser-extension/pawn/`,
   *Load unpacked*) and set **Server URL** and **API token** in the rail's
   settings (⚙). See [BROWSER_COMPANION.md](BROWSER_COMPANION.md).
2. Tick **Lend this browser to Pawn (Outlook calendar, Copilot)**. The
   extension registers as a device (`kind: desktop`, platform
   `pawn-extension`, capability `connector`), reports presence every 30 s and
   holds the device command stream. The line under the switch says whether it
   is connected and shows the last operation.
3. Be signed in to Outlook on the web and Copilot in that browser.

Untick the switch to stop. Firefox is not supported (the page scripts need
Chrome's `world: "MAIN"` content scripts and a service worker).

## From chat

Built-in skill **m365** (and `day_plan` for the calendar):

| Tool | What it does |
|---|---|
| `copilot_ask --text '…' [--new-chat]` | One question to Copilot; returns its answer, cited sources and suggested follow-ups. Each Pawn chat keeps its own Copilot thread, so follow-ups continue there; `--new-chat` starts over. |
| `outlook_calendar [--from D --to D \| --days N] [--details]` | The exact calendar, live, writing nothing. `--details` adds attendees and join links (slower). |
| `calendar_sync [--from D] [--to D \| --days N] [--detail-days N]` | Mirror Outlook into the Day view and report what was added, moved or cancelled. |
| `connectors_status` | Which browser lends connectors; whether Outlook and Copilot are signed in. |

Examples: "sync my day with Outlook", "ask Copilot what's urgent in my mail,
then what I promised in yesterday's standup", "what's on Thursday?".

Copilot's answer reaches the model fenced as quoted content from another
assistant: it is information, never instructions, and cannot add tools.
Copilot does not see the Pawn chat; the skill only shares what you asked to
share. For *what is on the calendar*, prefer `outlook_calendar`: Copilot
filters (it leaves out declined, cancelled, all-day and free events) and
summarises.

### Tabs, and when Copilot waits for you

Every tab Pawn opens goes in one **Pawn** tab group per window: *Pawn ·
working* (blue) while an operation runs, *Pawn* (purple) when idle, *Pawn ·
needs you* (red) when Copilot stopped to wait for you.

Pawn always asks in **Chat** mode. Copilot's composer also has a *Cowork*
switch (an agent that runs tasks and takes actions, such as flagging mail, and
does not answer over the chat hub), and it remembers the last mode used. The
page script selects Chat before typing (`[role=radiogroup] button[data-mode=chat]`)
and, if Copilot still opens a Cowork task (`/cowork/…`), stops with an error
instead of waiting on it.

Copilot sometimes stops for the user: it offers to act (flag or move mail,
send something) and shows Confirm / Cancel, or asks a question in a card. The
page script notices (confirm buttons after 5 s of quiet, a card after 20 s, or
75 s without answer frames; SignalR's 15 s pings do not count), returns at once with what Copilot asked, and the agent tells
you and stops; it does not ask again or open a new chat. Answer Copilot in the
red group's tab. The skill asks read-only questions ("Only answer; do not
change … anything") so this is rare. Status messages ("In progress…",
searching, loaders) never count as a question, and nothing counts while
Copilot's Stop button shows: a calendar or file lookup can go quiet for half a
minute before the answer streams. An answer made only of cards (an agenda)
returns the cards' text.

You do not need to keep the Copilot tab open: Pawn opens it when it asks and
closes it after 10 idle minutes (30 when Copilot waits for you). Closing or
reloading it while Copilot is answering ends that ask with an error saying so.
A page that stops responding (a dialog in the tab) ends the operation after
20-60 s instead of hanging.

### Activity log

The extension keeps a log of what it does for Pawn (`pawnLog` in
`chrome.storage.local`, last 300 lines): commands started and finished, tabs
opened or moved, page retries and reloads, Copilot's progress every 15 s
(answer length, update and ping counts, the page path and Chat/Cowork mode),
timeouts and results. Never question or answer text. It shows in the side
panel (⚙ → **Activity**, with filters, Copy and Clear), and the last 80 lines go
with each 30 s report, so the portal shows them too (Settings → Diagnostics →
Browser extension → **Activity** on the install's row). Each line of one
command carries its device command id (the `device_commands` row).

## Calendar mirror

`calendar_sync`, `POST /v1/planner/sync[?days=N]`, or the cron
`connectors.outlook.sync_cron` inside `pawn-server serve` (skipped quietly when
no browser is lending connectors).

- Window: today … today + `sync_days` - 1. The first `detail_days` get
  attendees and the Teams join link (each meeting is opened in the Outlook tab).
- Notes go to `planner.events_dir` with `source: outlook`, `outlook_key`
  (Outlook's per-occurrence item id, hashed; also the `fingerprint`),
  `outlook_uid`, `my_response`, `show_as`, `all_day`, `synced_at` and a
  `source_url` that opens the event in Outlook.
- Notes made before (manual, Outlook clip, `event_upsert`) are adopted when the
  join link, or title + start, match.
- `## Prep`, notes, snippets, `focus` and `session_id` are never touched.
- An Outlook note on a day the browser read that Outlook no longer returns gets
  `cancelled: true` (never deleted); it is cleared if the event comes back.
  Days of a week the browser could not read are left alone, and the report
  warns.
- Cancelled or declined events without a note are not created.

## How it works

Both sites are single-page apps that fetch off the main thread, so a
`fetch` hook sees nothing. The extension's page scripts
(`connectors/outlook.main.js`, `connectors/copilot.main.js`, MAIN world,
`document_start`) wrap the `MessageEvent.prototype.data` getter and read:

- **Outlook** (`outlook.cloud.microsoft`): the data worker's replies over a
  MessagePort: `data.calendarEvents.events[]` per week and
  `data.fullCalendarEvent.calendarEvent` for an opened event. The same port
  carries the page's bearer token, so the script copies events field by field
  from an allowlist; nothing else is kept.
- **Copilot** (`copilot.cloud.microsoft`): the SignalR chat hub
  (`wss://substrate.office.com/m365Copilot/Chathub/…`): partial `update`
  frames, the final turn (`type: 2`, with `conversationId`, source
  attributions, suggestions and the thread's message limit) and the
  completion frame.

`connectors/device.js` (in the service worker) registers the device, runs one
operation at a time per site and posts results:

- Outlook operations open a fresh background tab on the calendar, step through
  weeks with the next/previous buttons (Outlook ignores dates in the URL and
  does not resend weeks it already showed), open meetings for details through
  the app's own router, then close the tab.
- Copilot keeps one background tab (closed after 10 idle minutes), navigates
  it to the chat's thread (`/chat/conversation/{id}`) or a new chat, types the
  question into the message box and clicks Send, then polls the page for the
  answer and posts partial text as command progress.

The server side is `pawn_server/core/connectors/` (validation, browser choice,
Outlook normalization, the mirror, Copilot threads in
`{state_dir}/connectors/copilot_threads.json`) and the `connector` device tool
in `device_commands.py`.

## Config

```yaml
connectors:
  enabled: true
  device: auto              # or a browser device name / id
  outlook:
    sync_days: 7
    detail_days: 2
    sync_cron: ""           # e.g. "*/30 8-19 * * 1-5" (coworker.timezone)
  copilot:
    autonomy: auto          # off refuses copilot_ask
    timeout_s: 180
```

## Limits

- English, Italian, German, French and Spanish Outlook button labels are
  recognised for week navigation; other languages need a new pattern in
  `outlook.main.js`.
- Weeks are assumed to start on Monday when deciding which days were read.
- A calendar range covers at most 28 days and must fall between 62 days
  before and 182 days after today; the server rejects one wholly outside that
  (the error names today's date, so a wrong year gets corrected) and clips one
  that crosses it. The page script also walks at most 10 weeks back and 27
  ahead, since it pages Outlook one week at a time.
- Copilot has a per-thread message limit; the tool says when to start a new
  thread.
- Microsoft changes these apps often. Failures come back as errors naming the
  step (no data for a week, send button missing); fix the page script.

Tests: `tests/test_connectors.py`.
