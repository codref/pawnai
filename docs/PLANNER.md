# Day planner

The Day tab is a meeting-first calendar for one local day: Outlook (or manual)
events, diarization sessions, open items tied to those sessions, and LLM prep.

There is **no Microsoft Graph sync**. Work calendar intake is a one-gesture
clip from Outlook Web via the browser extension.

## Event notes

Vault notes under `{agent_root}/Events/` (default `Pawn/Events/`):

```yaml
---
pawn: event
id: evt_…
title: Product weekly
start: 2026-10-28T10:00   # local wall time (coworker.timezone)
end: 2026-10-28T10:30
source: outlook           # outlook | manual | capture
source_url: https://outlook.office.com/…
attendees: [Ada, Bob]
organizer: Ada
location: Conf Room B
meeting_url: https://teams.microsoft.com/…
topics: []
session_id: null          # linked diarization session
fingerprint: …            # upsert key (meeting URL, item URL, or title+start)
prep_job_id: null
prep_at: null
focus: false                 # Day-tab star; planning flag
focus_before: 15             # prep blast minutes before start when focus
---
# Product weekly

## Prep
_(written by meeting_prep)_
```

Capture / Outlook clip also enriches frontmatter from invite text when the
browser tab title is a stub (`Calendar | Microsoft Teams`, …): subject,
`(Organizer|Required|Optional)` people, times, location, and Teams/Zoom links.
When the clip includes an image (whole-view / region) and fields are still
thin, the server runs one vision call on the background model (must be
flagged `vision: true` in `agent.providers`) to fill title / attendees /
times / location.

Config:

```yaml
planner:
  events_dir: "{agent_root}/Events"
  alerts:                 # see "Call alerts"
    enabled: true
    prep_minutes: 30      # write ## Prep this long before (0: never)
    ping_minutes: 10      # ping this long before
    only: all             # all | people | starred
    interval_seconds: 60  # seconds between checks (0 disables the loop)
```

Upsert is idempotent on `fingerprint`. Preference order: specific
`meeting_url` (Teams `/meet/…`, Zoom `/j/…`), then a specific
`source_url` (Outlook `/item/…` deeplink), else `title|start`. Generic
app shells (`https://teams.cloud.microsoft/`, calendar week views) are
ignored so unrelated clips do not collapse into one note. Updating
`start` to another day renames the note so Day view can find it.

## API

| Endpoint | Role |
|----------|------|
| `GET /v1/planner/day?date=YYYY-MM-DD` | Merged timeline for one day |
| `GET /v1/planner/range?from=&to=` | Up to 14 days for the week grid |
| `GET /v1/planner/events?from=&to=` | Event range |
| `PATCH /v1/planner/events/{id}` | Edit one event; keeps prep and snippets |
| `POST /v1/planner/events` | Create / upsert |
| `POST /v1/planner/events/{id}/link` | Set or clear `session_id` |
| `DELETE /v1/planner/events/{id}` | Delete the event note |
| `POST /v1/planner/events/{id}/prep` | Enqueue `meeting_prep` job (202) |

Capture target `kind: event` on `POST /v1/captures` also upserts an event
(title/start/end + snippet body).

## Call alerts

`pawn-server serve` runs the `event_alerts` loop
(`pawn_server/core/event_alerts.py`). For every timed event it does two things,
each once:

1. **Prep**, `prep_minutes` before the start: when the note has no `## Prep`,
   it queues the same `meeting_prep` job as the Prep button. That is one agent
   run per event; set `prep_minutes: 0` or narrow `only` to spend less.
2. **Ping**, `ping_minutes` before the start: a briefing goes to a desktop
   assistant as the `call_brief` command (title, people, topics, open
   commitments, prep, join link). An assistant without `call_brief` gets a plain
   `notify`, and when no desktop answers the phone is notified
   (`coworker.notify`). A prep that is not ready does not hold the ping.

Starred events use their own prep minutes (`focus_before`) for the ping.
All-day, untimed, cancelled and declined events are skipped. `only: people`
keeps events with attendees plus starred ones; `only: starred` keeps starred
ones.

The `event_alerts` table (migration `0065`) has one row per event, start and
kind, so a restart never pings twice and a moved event is announced again.

## Portal Day view

The portal Day tab (`#/day`, tool tab `day:main`) is the current surface. The Obsidian Day tab below is legacy and gets no new work.

- **Day / week.** One time grid, 24 hours, overlap layout, a now line on today, and an all-day row. Week columns are Monday–Sunday. Click a column header to open that day.
- **Editor.** Replaces the agenda while an event is open. Title, date, start and end, attendees, organizer, location, meeting URL, focus and prep minutes, the linked session, prep markdown, and notes. Changes save through `PATCH /v1/planner/events/{id}`, which keeps `## Prep` and snippet blocks.
- **Agenda.** The day's plan (`## Plan` of `Pawn/Daily/{date}.md`), untimed events, the **Checks** list, open items created that day, and sessions that are not linked yet.
- **Checks.** Items checked for that day (Inbox **Check**), plus on today the unresolved checks from earlier days ("from 27 Nov"). Tick to mark done, untick to reopen; the menu moves a check to the next working day, next Monday or a picked date, makes it a task (the guided Task chat), or drops it (mute). "+ Add a check…" writes a free-form one (`POST /v1/planner/checks`). See [COWORKER.md](COWORKER.md#checks).
- **Plan my day.** Opens or reuses a side chat whose origin is that date.
- **Notes.** A file with `pawn: event` shows **Open in Day**, which focuses that event. The home screen's Today card lists the next three events that have not ended.

`GET /v1/planner/range?from=&to=` covers at most 14 days. Session blocks on the grid use the recording span: a batch upload is `updated_at` minus the duration, and a chunked recording is `created_at` plus the duration.

## Day tab (Obsidian)

Legacy. The portal Day view above replaces this tab.

Pawn pane → **Day**: prev / today / next, date picker, **Add activity**.

- **Hourly grid**: scrollable column with a row every 30 minutes. Timed
  activities are placed by `start`/`end`. Click an empty slot to create an
  activity with that start (+30m end). A red “now” line appears on today.
- **Sessions & untimed** sit in a strip above the grid (no clock time).
- **Title** on an activity opens the vault note.
- **Focus** (star): writes `focus: true` and `focus_before: 15` on the note;
  the grid draws a light prep band before the block. Toggle again to clear.
- **Prep** / **Unlink** / **Delete** stay on the card. **Sessions** tab is
  still used for train / extract / reprocess.

Offline: vault scan of `Pawn/Events/` + `Pawn/Transcripts/` by date. Prep and
link need the server; Focus works offline via frontmatter.

## Chat / slash

`/event <title> [when]` writes a manual event (no model turn), e.g.
`/event Coffee with Ada 2026-10-29T09:00`.

## Outlook sync (connector)

`calendar_sync` (chat, skill `day_plan` / `m365`), `POST /v1/planner/sync` or
`connectors.outlook.sync_cron` mirrors the Outlook calendar into event notes
through the browser extension: `source: outlook`, keyed by `outlook_key`,
prep and links kept, missing events marked `cancelled: true`. See
[CONNECTORS.md](CONNECTORS.md).

## Outlook (browser extension)

1. Open the meeting in Outlook Web.
2. Side panel → **Add to planner** (or target **Planner event…** and Save).
3. **Add to planner** scrapes title / times / people / meeting link into the
   Capture target and stages a lean tray note (join URL / meeting id /
   passcode). It does **not** Save — review the tray, then click Save.
   Chrome labels (`Tracking`, `Chat`, …) are filtered. The server also
   re-parses clip text / screenshots so a later whole-view can upgrade a stub.
4. Later clips (selection / whole-view screenshot) on the same **Planner event**
   target append into that note under `Events/assets/` (snippet markers), not a
   new stub.

Hosts: `outlook.office.com`, `outlook.office365.com`, `outlook.live.com`,
`outlook.cloud.microsoft`.

## Session linking

Same-day title token overlap suggests a link; you confirm. Heuristics are only
for this join UX — not for prep content.

## Meeting prep (LLM-first)

**Prep** enqueues job kind `meeting_prep` (background model). Skill
`meeting_prep` uses `sessions_list`, `session_transcript`, `people_show`,
`note_search`, `knowledge_search`, `note_read`, and writes only via
`event_prep_update` into `## Prep` (wikilinks, sparse). No heuristic “related
notes” list is shown as prep.

## Day plan (interactive)

Skill `day_plan` owns whole-day planning and morning check-ins in chat. It
reads the merged timeline via CliTool `planner_day` (same data as
`GET /v1/planner/day`), plus Goals / Today when useful, asks what is going on
if you have not said, then:

- Upserts timed Day-tab activities with `event_upsert` (same notes as
  **Add activity** / `POST /v1/planner/events` under `Pawn/Events/`).
- Writes a sparse `## Plan` on `Pawn/Daily/{date}.md` via `day_plan_update`.

`## Plan` is narrative priorities only — it does **not** appear on the Day
grid. Calendar screenshots and “put these on the calendar” need
`event_upsert` per meeting. It does not edit `Goals.md` and does not replace
one-event `meeting_prep`.

Optional weekday mornings: propose a durable cron on conversation key
`coworker:daily` (approve via `pawn-server schedules`). Example and prompt
text live in [AGENT_SCHEDULER.md](AGENT_SCHEDULER.md). The coworker
`briefing_cron` remains a separate one-shot Matrix summary.

## Related

- [BROWSER_CAPTURE.md](BROWSER_CAPTURE.md) — capture API targets including `event`
- [COWORKER.md](COWORKER.md) — items / Goals / Today.md (attention inbox, not agenda)
- [AGENT_SCHEDULER.md](AGENT_SCHEDULER.md) — optional morning day-plan schedule
- [OBSIDIAN_AGENT.md](OBSIDIAN_AGENT.md) — plugin pane
