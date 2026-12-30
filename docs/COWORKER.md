# Using the coworker loop

The coworker loop keeps a short list of what you are trying to move, files what comes out of meetings and notes, and interrupts you only when an active thread is affected. You triage meeting items from the plugin Inbox (Date or Session grouping), the item note, Matrix, or chat. The Inbox **Ideas** chip lists idea notes you have not filed. The loop stays off until `coworker.enabled` is true.

## Turn it on

Apply the coworker migrations, then point a finished transcript at the loop:

```bash
alembic upgrade head
```

That applies `0016` through `0019` (inbox items, the knowledge index, thread state, and autonomy).

In `pawnai.yaml`:

```yaml
diarize_queue:
  chain_agent:
    enabled: true
    command: session_completed

coworker:
  enabled: true
  goals_path: Goals.md
  timezone: Europe/Rome
  briefing_cron: "0 8 * * *"
  weekly_cron: "0 17 * * 5"
  me:
    - Davide
```

`chain_agent.command: session_completed` replaces the free-form “analyze this conversation” prompt. `command: run` still does that older path. Config chaining needs `chain_agent.enabled: true`, but a per-message dict such as `{"command": "session_completed"}` always chains, and `chain_agent: false` always skips.

### Chunked recordings

The recorder owns when items analysis runs:

1. **Per-chunk** uploads publish `transcribe-diarize` with `"chain_agent": false` (diarize appends; no extract).
2. **On stop**, it re-publishes the last chunk URI once with `"chain_agent": {"command": "session_completed"}` (plus any leftover notes/screenshots).
3. **One-shot** / end-of-session single files chain `session_completed` on that message.

**Ambient sessions.** An always-on recorder (pawnai-assistant `recorder.ambient`) publishes the conversations it promoted by itself with `"kind": "ambient"` and `"chain_agent": false`. pawn-diarize stores the kind in `session_state.kind` (migration 0037; `manual` for everything else) and forwards it on any chained message. `session_completed` for an ambient session skips item extraction and only runs `speakers_refresh`, whether the kind comes from the message or from `session_state`. `GET /v1/sessions` returns `kind` per row and filters with `?kind=ambient|manual`. A message without `kind` never changes a session's stored kind.

Pawn skips audio paths already in `session_state.processed_files`, so the finalize re-publish does not duplicate segments. Duplicate `session_completed` for the same segment count is ignored (use `force: true` or `pawn-server coworker process --session <id>` to re-run). If the recorder crashes without finalize, items stay pending until a later finalize or that CLI.

`coworker.me` is the names the morning briefing treats as yours when it looks for overdue commitments. `timezone` is used for quiet hours, the daily cap, and the cron clocks when `Goals.md` does not set its own timezone.

Start the server:

```bash
pawn-server serve
```

`--no-coworker` forces the loop off. `--coworker-only` runs the briefing, the weekly review, and the vault scan without the HTTP API. Check the switch with:

```bash
pawn-server coworker status
```

## Write Goals.md

`coworker.goals_path` (default `Goals.md`) lives at the vault root, outside `Pawn/`. Pawn reads it during the loop. Chat writes it from `/goal`, `/park`, and `/goal apply`. A normal prompt only drafts a proposal. Put three to seven threads under `## Active`. Everything else stays quiet.

A missing note means “file everything, notify nothing.” Any `pawn:` value other than `goals` is treated the same way.

```markdown
---
pawn: goals
reviewed: 2026-09-28
timezone: Europe/Rome
notify:
  max_per_day: 5
  quiet_hours: "21:00-08:00"
ignore:
  - status meetings with no decisions
  - tooling chatter
autonomy: off
---

## Active

### Project X storage
- why: The storage decision is blocking the Friday deploy.
- movement: A chosen option, or an owner and a date.
- interrupt: A new commitment, a decision with no owner, or a contradiction with keeping it on our S3.

### Hiring backend
- why: Two conversations this month and still no next step.
- movement: A named next conversation, or a written no.
- interrupt: A new name, a stalled loop, or a commitment I made and did not capture.

## Parked

### Mobile inbox
- note: [[Ideas/Mobile inbox]]
- do: Link related meetings and develop the idea note. Do not notify.

## Done recently

### Vault transcripts auto-push
- closed: 2026-09-20
```

Each active thread is a test, not a wish. `why` says why it is on the list. `movement` is what “done enough” looks like. `interrupt` is the only reason Pawn may ping you. A topic mention is not enough; the item has to be a commitment, a decision, an open question, a block, or a contradiction tied to that thread.

`## Parked` is for ideas you want linked and developed with no notification. A heading whose title starts with `Done` is closed history.

`autonomy` in this note overrides `coworker.autonomy.mode`. `off` means Pawn will not start follow-up work on its own.

Attention rules:

| Field | Effect |
|-------|--------|
| `notify.max_per_day` | Cap on interrupts. Default 5. Further items are still filed. |
| `notify.quiet_hours` | `HH:MM-HH:MM`, and the window may wrap midnight. Items are filed and the ping waits. |
| `ignore` | Phrases that match the item are filed and never notified. |
| `timezone` | Local clock for quiet hours and the daily cap. Falls back to `coworker.timezone`, then UTC. |

## What you see after a meeting

Linked planner events and LLM meeting prep live in [PLANNER.md](PLANNER.md)
(Day tab); they do not replace this item extract path.

When a `transcribe-diarize` job finishes and chaining resolves to `session_completed` (finalize or one-shot, not an intermediate chunk), the server:

1. Extracts decisions, commitments, open questions, blocks, and contradictions.
   Each item has a one-line `text` claim, a self-contained `context` (who / about
   what / stakes; repetition across siblings is fine), and a longer verbatim
   `quote` from the source. Extract source is the DB transcript plus any
   non-empty vault `## Annotations` on the session note (the default stub is
   ignored). Edit Annotations to explain people, relations, or what to skip,
   then re-run extract. Long sources are read in overlapping windows
   (`coworker.extract_window_chars`, default 12000 characters, about 3k
   tokens; `coworker.extract_window_overlap`, default 1500), cut on speaker
   turns, one model call each. Annotations go with every window. Duplicates
   from the overlap are merged, keeping the copy with the better-matching
   quote. When the quote is found in a transcript, the item records where:
   `start_sec` in the item note's frontmatter and `payload`, and
   "Source: … at mm:ss" in the note. A failed window is skipped and logged;
   extraction fails only when every window fails.
2. Scores them against the active threads. A hit has to name one of those threads.
3. Writes `Pawn/Items/{YYYY-MM-DD}-{slug}-{short_id}.md` and refreshes `Pawn/Today.md`.
4. Pushes Matrix (and optional ntfy) only for interrupts.
5. Runs `speakers_refresh` for gallery-linked people (Appearances always;
   Facts under autonomy `people_refresh` — see [PEOPLE.md](PEOPLE.md)).
   Approve `people_update` items with `approve <id>` like research proposals.

Duplicates you already triaged, ignored fingerprints, quiet hours, and the daily cap still create the item note. They do not notify. `Pawn/Today.md` lists what needs a tap under “Needs you”, then what was filed quietly.

Run one session by hand:

```bash
# Meeting items → Pawn/Items (not People bios)
pawn-server coworker process --session <diarization-session-id>

# People bios only → People/{speaker_id}.md (not Items)
pawn-server coworker people-refresh --session <diarization-session-id>
```

From the Obsidian Sessions tab, **Extract** opens a modal (Items on by default;
optional People refresh) that calls `POST /v1/sessions/{id}/extract`. That path
always re-runs (no queue dedupe). Untriaged items for the session are replaced;
triaged fingerprints stay suppressed. **Show items** opens the Inbox filtered
to that session with Session grouping.

```http
POST /v1/sessions/{session_id}/extract
{ "items": true, "people": false }
```

`GET /v1/items` accepts optional `source_ref` / `source_kind` filters (plugin
deep-link uses `source_ref=<session_id>`).

An item note looks like this. The eight-character `short_id` is what you reply with in Matrix or chat.

```markdown
---
pawn: item
id: 3f2a1c0e-7b44-4d11-9a20-0c5e8b1d6f77
short_id: a1b2c3d4
status: notified
kind: decision
thread: Project X storage
source_kind: session
source_ref: session-id
start_sec: 872.4
action:
---

Keep the recordings on our S3 through Friday.

## Context

Davide and Mira agreed not to migrate recordings off our S3 before the Friday
deploy; moving earlier risks breaking the Sync Engine cutover. Owner unclear.

> We should not move the bucket before the deploy.
> Mira: yes, keep it on our S3 through Friday at least.

Source: [[Pawn/Transcripts/2026-09-28 session-id.md]] at 14:32

## Why you were notified

A decision with no owner on Project X storage.

## Related

- [[Pawn/Items/2026-09-20-keep-recordings-on-s3-b2c3d4e5.md]]
```

`## Related` is filled from the shared knowledge index (same embedding model as sallm). Queries use sallm's instruct template; neighbors must clear `coworker.related_max_distance` (cosine distance). Transcript hits also need a proper-noun overlap with the item summary/quote when one exists. Prior item notes rank above raw meeting windows; empty Related is omitted.

## Observation layer (emergence)

Off by default. With it on, step 1 above changes: instead of one prompt per
window, Pawn stores **observations** and files Items from the actionable ones.
Threads, the ledger, the night shift and provocations are in
[EMERGENCE.md](EMERGENCE.md); design: [plans/EMERGENCE.md](plans/EMERGENCE.md).

```bash
alembic upgrade head   # 0029: em_sources, em_windows, em_observations
```

```yaml
emergence:
  enabled: true
  fast_model: ""          # catalog id for the per-window passes; empty → background default
  window_chars: 12000
  window_overlap: 1500
  triage_threshold: 0.35  # a type is extracted when triage scores it at least this
  always_types: [decision, commitment, block]  # extracted from every window, triage or not
  quote_min_score: 0.8    # below this the quote was not found → rejected
  think_types: [decision, commitment, block]  # reasoning on for these; triage never thinks
  types: [decision, commitment, question, block, contradiction, prediction, concern, fact]
```

For each window:

1. **Triage**: one short call scores every type 0–1. Types under the
   threshold are skipped for that window, so quiet stretches cost one call.
   An unusable reply extracts every type rather than losing anything.
2. **Typed extraction**: one prompt per remaining type, each with its own
   fields (a decision has `choice`, `rationale`, `assumptions`, `owner`,
   `alternatives`; a commitment has `debtor`, `creditor`, `what`, `due`; and
   so on in `pawn_agent/core/emergence/prompts.py`).
3. **Verification**: the quote is looked up in the window. No quote, or a
   match under `quote_min_score`, stores the observation as `rejected` and
   files no Item. Live ones get `start_sec`; duplicates from the overlap merge.

Decisions, commitments, questions, blocks and contradictions become Items
(question → `open_question`) with `observation_id` in the item `payload`.
Predictions, concerns and facts are stored only; later phases use them. A
re-run marks the earlier run's observations `superseded`. Failed calls are
skipped; the run fails only when every call fails.

Check it on a real meeting before switching it on:

```bash
# Both extractors side by side, nothing stored; tick useful items in the note
pawn-server coworker compare --session <id>          # → Pawn/Reviews/extract-compare-<id>.md

# What the last run stored
pawn-server coworker observations --session <id> [--rejected] [--type decision]
```

### Learning from your verdicts

With emergence on, Pawn keeps your verdicts as labels (`em_labels`,
migration `0031`) and uses them two ways:

- **Few-shot examples.** Each typed prompt gets your nearest past verdicts on
  that kind (`few_shot_accept`, default 3 wanted; `few_shot_reject`, default 2
  not wanted). Off automatically while there are no labels.
- **Ranker.** A logistic regression over the label embeddings scores every
  observation (`rank_score` in the item payload and in compare notes). It
  retrains when the label count changes and needs `ranker_min_labels`
  (default 30, with at least 5 of each verdict). Scores are shown only until
  you set `ranker_min_score`; even then items are filtered only while the
  cross-validated AUC is at least `ranker_min_auc` (default 0.7).

Where labels come from:

| Surface | Wanted | Not wanted |
|---------|--------|------------|
| Inbox / note `action:` / chat and Matrix verbs | `check` (and `todo`), `task`, `file` | `delete`, `ignore` (one item) |
| Compare notes (`labels import`) | ticked line | unticked line, once the note says `reviewed: true` |
| `POST /v1/emergence/labels` | `verdict: missed` or `accept` | `verdict: reject` |

Delete all and multi-select deletes are stored as `bulk` and are not trained
on (`train_on_bulk: false`). `later` is not a verdict. In a compare note's
Rejected section a tick means the quote check was wrong.

```bash
pawn-server coworker labels import            # every extract-compare-* note
pawn-server coworker labels stats             # counts + ranker state
pawn-server coworker ranker                   # retrain now, print AUC
```

```http
POST /v1/emergence/labels
{ "type": "commitment", "text": "Luca sends the RFC by Friday", "verdict": "missed",
  "quote": "I'll send the RFC Friday", "source_ref": "<session id>", "start_sec": 812 }
```

## Triage

Use any of the surfaces. They call the same actions.

| Action | Effect |
|--------|--------|
| `check <id> [YYYY-MM-DD\|today\|tomorrow]` | "Make sure this happens": status `planned`, `payload.check_day` (default the next working day). It leaves the inbox and shows on that day's Day checklist, carried over onto today until resolved |
| `done <id>` | Ticks a check (status `done`, `payload.done_at`) |
| `todo <id>` | Old name for `check`. It no longer writes a TaskNotes note; a non-date argument (the old project) is ignored |
| `file <id>` | Appends the item to `Pawn/Threads/{slug}.md` |
| `task <id>` | Records an open loop on that thread and marks the item `task`. The portal's Task button opens the guided Task chat instead (see [PORTAL.md](PORTAL.md#inbox)), which creates a tracked commitment or decision |
| `delete <id>` | Dismisses, suppresses the fingerprint, and deletes the vault note |
| `ignore <id>` | Dismisses and suppresses the fingerprint (note left in place) |
| `mute <id>` / `unmute <id>` | "Not important": status `muted`, out of the inbox. Reversible, no fingerprint suppression, label verdict `background` (not trained on) |
| `later <id> [YYYY-MM-DD]` | Snoozes (Matrix/chat only; not shown in Obsidian) |
| `approve <id>` / `reject <id>` | A schedule proposal, people update, or research follow-up |

`<id>` is the `short_id` or the full UUID.

### Lanes

Pawn has one user, so the Inbox only holds what you can act on. Every item
gets a **lane** when it is created (`pawn_agent/core/coworker/admission.py`,
migration 0046); nothing is deleted, and every lane stays on boards, the
brainmap, session Items and search.

| Lane | Gets |
|------|------|
| `inbox` (portal: **For you**) | Items owned by you (`coworker.me`, whole-word match: "Davide", "davide rossi", "Davide and Paul"); unowned commitments and blocks; unowned items that name you; manual checks |
| `approvals` | Schedule, pulse and task proposals, People updates, research follow-ups |
| `watch` | Someone else's item that touches you: it names you, or it is on a goal thread |
| `ledger` | Someone else's item that does not; other unowned decisions and questions; unknown speakers (`SPEAKER_00`) |
| `feed` | Pulse alerts without `--interrupt` |

With `coworker.me` empty, owned items cannot be told apart and stay in `inbox`.
Only `inbox` and `approvals` items may interrupt, and only they appear in
`Today.md`, `/inbox`, and the Day tab's open items. Task proposals come only
from `inbox` items. Under `item_notes: open`, ledger and feed items get no note.

`GET /v1/items?lane=inbox,approvals` filters by lane (omitted: every lane);
`GET /v1/portal/inbox/counts` returns `lanes` (open items per lane) and
`items` (inbox + approvals). `pawn-server coworker route` shows how open items
would move; `--apply` writes the lanes (statuses never change) and closes
stale schedule-proposal items.

Schedule proposals: a retry of the same proposal (same action, target, name
and prompt, any time) replaces the older inbox item and rejects the older
proposal as `superseded`. Every 10 minutes the coworker loop closes proposal
items whose proposal was resolved elsewhere or no longer exists (`filed` when
it was approved, else `dismissed`).

### Expiry and the daily budget

Doing nothing is a valid outcome. Items in `coworker.inbox.expire_lanes`
(default `inbox`, `watch`, `fold`, `feed`) get `expires_at` when they are
created (migration 0047), from `coworker.inbox.ttl_days`: `open_question` 3
days, `decision` 2, `block` 5, `commitment` 7 (or the day after an ISO `due`
date), `pulse` 2, `default` 7. Approvals, the ledger, manual checks, snoozed
items and planned checks never expire.

Every 10 minutes the coworker loop moves untouched items past their date to
status **`expired`**. That is not a rejection: no label, no fingerprint
suppression. The morning brief counts them; Inbox → **Expired** lists them,
and **Reopen** (`reopen <id>`, bulk too) brings one back with a fresh date.
**Expire older…** (`POST /v1/items/expire {"before": "YYYY-MM-DD"}`) expires
every open item created before a day, with Undo (bulk `reopen`).
`pawn-server coworker expire [--apply]` dates items created before expiry
existed, and with `--apply` expires the ones already past it.

**Coming back means it matters.** A new item that repeats an `expired` or
`muted` one (same fingerprint, or a knowledge-index item hit within
`resurface_max_distance`, which needs the old note, so `item_notes: all`)
gets `payload.mentions` (count) and `resurfaced_from`; the card shows
"mentioned again (n×)" and it ranks higher.

**Daily budget.** At most `coworker.inbox.daily_budget` (default 10, 0 = off)
session items enter the inbox lane per local day. Over it, a new item goes to
lane **`fold`** ("below the fold") unless it outscores the weakest item
admitted today, which moves below the fold instead (`payload.over_budget`).
The score is `importance_score` when the importance model has one, else a
kind weight, plus interrupt, recurrence and mention bonuses
(`admission.priority`). Interrupts and topics mentioned `resurface_admit`
(3) times always get in. **To my inbox** (`promote <id>`) moves any open item
into the inbox lane; rerouting never moves it back.

### Board view and impact

The portal Inbox opens on a board (`GET /v1/portal/inbox/board`,
`pawn_server/core/inbox_board.py`, DB only): Approvals strip, then
**Incoming** (one card per session with its open inbox items, a one-line
summary and "3 for you · 12 in ledger · 2 impacts · 1 unknown speaker"),
**Today** (today's checks, carried ones first; amber past
`coworker.inbox.today_limit`, 5), **This week** (checks by day), **Watch** and
**Done today**, plus drop zones. Every drop is an existing action: Today →
`check today`, a week day → `check <day>`, Watch → `later` +
`coworker.inbox.watch_days` (7), Done → `done`, Keep → `file`, Not important
→ `mute`, Never again → `ignore`. Dragging a session card applies the drop to
all its inbox items in one bulk call.

**Watch** groups others' items by person and shows why each one affects you
(`admission.watch_reason`: it names you, it is on your thread, you track it).
Three actions:

- `remind <id> [day]`: a check on its due date (if it is still ahead), else
  the day given or the next working day; marks `payload.reminded`.
- `track <id> [subject_id]`: links it to an emergence subject, reusing the
  ledger subject its observation already has or creating one
  (`origin: user`, `fields.affects_me`); the item is filed with
  `payload.tracked_subject`.
- `not_mine <id>`: moves it to the ledger (`payload.not_mine`, label
  `background`). After `NOT_MINE_LIMIT` (2) of these for one owner with no
  remind/track since, new items from that owner go to the ledger instead of
  Watch, unless they name you (`admission.learned_lane`).

The weekly review adds "What others committed that affects you" and
"Overdue commitments from others" (`pawn_agent/core/coworker/impact.py`), and
rewrites a managed `## Commitments to you` section on each People note whose
list changed.

### How fast triage is

An action changes the item row (and records its label) and returns. The
slower parts are **effects**: rewriting or removing the item note, appending
to a thread note, and embedding the label. Inside `pawn-server serve` they go
to the `coworker_item_effects` table (migration 0045) and a background loop
works them a moment later: repeated note rewrites of one item collapse into
one write, label embeddings run as one batch, and a failed effect is retried
with backoff (up to 6 times; the error stays on the row). Anywhere else (CLI,
single workers) effects run inline, as before. `POST /v1/items/bulk` updates
all rows in one transaction.

`coworker.item_notes` decides which items keep a note under `items_dir`:

| Value | Notes |
|-------|-------|
| `all` (default) | Every item keeps its note, whatever its status |
| `open` | Only open and planned items. Closing an item removes its note (and its knowledge-search entry); reopening it writes the note again. On start, `serve` queues removal of existing closed items' notes |
| `none` | No item notes. Note-frontmatter triage is off |

The vault watcher applies `action:` frontmatter only from notes of **open**
items, and only re-reads a note whose ETag changed since its last scan (one
LIST call per tick).

**Obsidian.** The plugin Inbox tab (and **Show inbox**) lists open meeting items from `GET /v1/items`. Toggle **Date** (default) or **Session** grouping: Session mode nests day → originating session → items (`source_ref`). A dismissible “Filtered: …” chip appears when opened from a session card. Each row shows the claim plus a short `context` subtitle (or quote fallback); session-origin rows can open the transcript. **Review** mode highlights one row and supports keyboard triage (`j`/`k`, `d` Done, `x` Delete, `t` TODO, `f` File, `e` expand, Enter open note) with optimistic remove and no jump-to-top. **Select** mode plus **Select all**, then **Delete**, clears noise in bulk. Row actions: **Done**, **Add TODO**, **File to thread** (when threaded), **Delete**; **Ask Pawn** lives under expand. A missing item note shows as an orphan. Expand a row for full context, quote, and source. The same primary actions appear on an open item note. Triage rewrites preserve `source_kind` / `source_ref` frontmatter. The **Ideas** chip lists idea notes (`status: inbox`) with Keep / Goal / Task / Drop. The status bar counts open items (and ideas) and opens the Inbox.

**The item note.** Set `action:` to `check`, `todo`, `file`, `task`, `mute`, `delete`, or `ignore` and let it sync. The vault watcher applies it on its next poll (default 15 seconds). A note already filed, tasked, planned, done, muted or dismissed is left alone.

**Matrix.** In a DM, send the command as the whole message. In a room, put it after `command_prefix` (default `!pawn`):

```text
file a1b2c3d4
todo a1b2c3d4
delete a1b2c3d4
```

Pawn replies with a one-line receipt and does not start a chat turn.

**HTTP.** With the API token:

```bash
curl -X POST "$PAWN_URL/v1/items/a1b2c3d4/action" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"action":"check","arg":"2026-12-02"}'

curl -X POST "$PAWN_URL/v1/items/delete" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"all_open":true}'
```

`GET /v1/items` lists open items (`new,notified,snoozed`) with `total`, filters (`kind`, `q`, `statuses`), and pagination (`limit`, `offset`).

### Checks

A check is the answer to "make sure this happens". **Check** on an item (Inbox,
brainmap, chat `check <id>`) sets status `planned` with a `check_day`. The item
leaves the Inbox but stays on boards (`ACTIVE_STATUSES` = open + planned). The
Day tab lists it on that day; if it is still open when the day passes, it is
carried over onto today until it is ticked (`done`), moved (`check <id> <day>`)
or dropped (`mute`). A source mute never touches checks.

Free-form checks are items too: `POST /v1/planner/checks` (`{"text", "date"}`)
creates one with `source_kind: manual`, `kind: check` and no vault note.
`GET /v1/planner/day` returns `checks` (carried first, then the day's own, then
done). The planning chat (`day_plan` skill) reads them through `planner_day`
(`## Checks`) and resolves them with the `check_update` CliTool
(`--id X --action done|move|drop|reopen [--date]`, or `--add TEXT`), only after
the user confirms. The morning note gets a `## Checks` section and the
notification counts open and carried-over checks.

### Tasks

A task is for an item that is too big for a check: you want Pawn to keep
track of it and remember the context. The portal's **Task** opens a short
guided chat about the item. Pawn proposes the outcome, owner and deadline from
what was said and asks you to confirm. Then `task_commit` writes:

- an emergence subject (`commitment`, or `decision` for a decision item) with
  `origin: user`, the agreed fields (`owner`, `due`, `done_when`, `outcome`,
  `item_id`), a `task_agreed` subject event, and `origin` links to the item's
  observations. The `commitments` and `assumptions` night jobs then follow it,
  and it shows on boards;
- milestone checks on the days you chose (`payload.subject_id` points back);
- the item as `task` with `payload.subject_id`, plus an "Open loops" line on
  its thread note.

The night job `task_proposals` suggests items worth a task (recurring, or on an
active goal thread) as **Task?** items in the Inbox. Approve or reject them
(`approve <id>` / `reject <id>` in chat too). An approval from chat only
records it; the guided chat runs in the portal.

### Mute versus delete

Delete and Ignore say "this extraction is wrong": they suppress the
fingerprint and record a `reject` label that trains the ranker. Mute says
"this does not matter". It is reversible and does neither.

**Muting a source** (`POST /v1/sources/mute`, body
`{"source_kind": "session", "source_ref": "<id>", "reason": "…"}`; the portal's
**Mute session**) takes a whole conversation out of the attention layers:

- its open items become `muted` (notes rewritten, not deleted);
- its `live` emergence observations become `muted`, so boards, the brainmap,
  routing and the night jobs no longer see them;
- subjects left with no live evidence become `muted`. Subjects with evidence
  from other sources stay. Goal and user subjects are never muted;
- re-extraction of a muted source is skipped (`process_source` returns
  `muted: true`).

The transcript, vault transcript note, People notes, knowledge search and
chat memory are untouched. No item labels are recorded. `POST
/v1/sources/unmute` restores exactly what the mute changed (kept in
`coworker_source_mutes.state`), and `GET /v1/sources/muted` lists muted
sources. A lens board brings muted material back with `include_muted` (portal: **Muted
shown**), and the agent with `board_read --include-muted`. The Sessions tab shows
a **muted** badge and Mute / Unmute in the session menu.

`POST /v1/items/bulk` (`{"ids": [...], "action": "mute"}`) applies `file`,
`later`, `ignore`, `mute`, `unmute`, `check` or `done` to many items. Bulk
labels are never used by the accept/reject ranker. Mute labels (bulk too) are
embedded and train the separate importance model (night job `importance`).

## Capture an idea

Ideas are notes under `Ideas/`. `/idea` and **Quick capture** write the note and do not start a model turn. An existing file at that path is left in place. The scanner does not extract a note under `Ideas/` or a note tagged `idea`. `coworker.watch_folders` and `coworker.watch_tags` start empty. A folder you still list is scanned, except idea notes.

The Inbox **Ideas** chip lists notes with `status: inbox`. Keep sets `status: later`. Goal appends a Parked thread in `Goals.md` that links the note, then sets `status: goal`. Task writes one note under `{agent root}/TaskNotes/Tasks/` and sets `status: task`. Drop sets `status: dropped`. Notes with no `status` stay in the folder and do not appear as cards.

```markdown
---
tags: [idea]
status: inbox
---

# implement multi-model in pawnai

implement multi-model in pawnai
```

The plugin command **Quick capture** writes `Ideas/{date} {title}.md` in that shape. In the plugin composer, `/idea` writes the same file locally. Matrix and `pawn-agent chat` write it through the server.

## From chat

These commands work in `pawn-agent chat`, the plugin composer, Matrix (after `command_prefix`), and the HTTP chat endpoints. Triage words (`file`, `task`, `later`, `ignore`, `approve`, `reject`) work in those chats too when the loop is on. They count as commands only when an item id follows (`check a1b2c3d4`); "check the internet for …" goes to the agent. Command replies are added to the chat's agent memory, so follow-ups can refer to them.

| Command | What it does |
|---------|----------------|
| `/idea implement multi-model in pawnai` | Writes `Ideas/{date} {title}.md` with that line. No model turn. An existing file at that path is left in place. |
| `/goal <line>` | Inserts an Active thread. The heading and `why` are that line. `movement` and `interrupt` stay empty. |
| `/park <line>` | Inserts a Parked thread and does not notify. |
| `/goals` | Lists active and parked threads. |
| `/inbox` | Lists items that still need a tap. |
| `/goal apply` | Writes `Goals.md` from `Pawn/Reviews/goal-proposal.md`. |

A sentence such as "add multi-model to my goals" calls `goal_propose`. That writes `Pawn/Reviews/goal-proposal.md` with a `goals` fence and leaves `Goals.md` unchanged until `/goal apply` or **Apply goals proposal**.

`knowledge_search --query "mobile inbox"` searches notes, transcripts, and items. Backfill with:

```bash
pawn-server coworker reindex
pawn-server coworker reindex --notes
pawn-server coworker reindex --sessions
```

With no flags, both notes and transcripts are indexed.

## Phone audio

Set `coworker.capture_audio_dir` to a vault folder your phone recorder syncs into, for example `Pawn/Capture/audio`. New `m4a`, `webm`, `wav`, `mp3`, `ogg`, and `flac` files are treated as **one-shot** takes: each file gets its own session and is queued with `chain_agent: {command: session_completed}`. Pawn leaves a stub at `Pawn/Capture/{session}.md`. An empty `capture_audio_dir` disables this.

Plugin audio upload is the same one-shot path when the coworker loop is enabled. Continuous multi-chunk sessions should use the recorder queue producer (per-chunk `chain_agent: false`, finalize on stop) instead of dropping many files into `capture_audio_dir`.

## Morning and Friday

`coworker.briefing_cron` (default `0 8 * * *`) unsnoozes items whose date has arrived, writes `Pawn/Daily/{date}.md`, and sends one summary. The summary calls out:

- commitments owned by a name in `coworker.me` that are older than `coworker.commitment_days` (default 7)
- decisions with no owner
- questions that have come up at least three times
- active threads with no movement for `coworker.stale_days` (default 14)

That briefing is one-shot (no interview). Interactive “what is going on today → write a plan” uses the `day_plan` skill in chat, optionally on a durable schedule — see [PLANNER.md](PLANNER.md) and [AGENT_SCHEDULER.md](AGENT_SCHEDULER.md).

`coworker.weekly_cron` (default `0 17 * * 5`) writes `Pawn/Reviews/{week}.md`. Inside it, a fenced `goals` block is a proposed `Goals.md`. Stale active threads are moved under Parked in that proposal. Open the review, then run **Apply goals proposal**. The plugin shows a diff and writes `Goals.md` only after you confirm.

## How far it may act while you are away

```yaml
coworker:
  autonomy:
    mode: suggest_only   # off | suggest_only | approve_writes | limited_act
    auto_actions: [research]
    max_depth: 2
    max_self_jobs_per_event: 3
    max_self_jobs_per_day: 20
```

| Mode | What Pawn does unattended |
|------|---------------------------|
| `off` | Files and notifies. No follow-up jobs. |
| `suggest_only` | Default. Research shows up as a proposal you approve. |
| `approve_writes` | Same suggestions. Writes outside `Pawn/` still wait for you. |
| `limited_act` | May run a research follow-up into the thread note when `research` is in `auto_actions`. |

`Goals.md` frontmatter `autonomy:` overrides this mode. Writes outside `Pawn/` are never automatic. Self-enqueued work carries a parent run, a depth, and an event id. The queue drops a child that exceeds `max_depth`, the per-event cap, the per-day cap, or that repeats a prompt from the last 24 hours. Those drops are recorded and the message is acknowledged.

Stop unattended follow-ups without disabling the inbox:

```bash
pawn-server coworker pause
pawn-server coworker resume
```

Pause writes `{agent.sallm.state_dir}/coworker.paused` (default `.sallm/coworker.paused`).

Schedule proposals also arrive as inbox items. `approve` and `reject` call the scheduler. A schedule may set `output_note` so each fire is appended to a vault note. Its `session_id` is any conversation key (`note:Path`, `coworker:daily`, or a diarization session id).

## Notify

Matrix uses `coworker.matrix_target` (default `matrix`, the `queue_producers` entry) and `matrix_bot.notify_room_id`. Optional phone push:

```yaml
coworker:
  notify:
    ntfy_url: https://ntfy.example
    topic: pawn
    token: ""
```

Messages link to the item or note in the portal, and can carry a read-only page
that needs no login: see [SHARING.md](SHARING.md#notifications).

Env vars use `PAWN_COWORKER__*` (`PAWN_COWORKER__ENABLED=true`, `PAWN_COWORKER__TIMEZONE=Europe/Rome`).

## Commands

| Command | What it does |
|---------|----------------|
| `pawn-server serve` | Runs the loop when `coworker.enabled` is true |
| `pawn-server serve --no-coworker` | Inbox, briefing, and scan stay off |
| `pawn-server serve --coworker-only` | Loop only, no HTTP API |
| `pawn-server coworker status` | Enabled, paused, and autonomy mode |
| `pawn-server coworker pause` / `resume` | Kill switch for unattended follow-ups |
| `pawn-server coworker process --session ID` | Extract meeting items → `Pawn/Items` |
| `pawn-server coworker people-refresh --session ID` | People bios only → `People/{id}.md` |
| `pawn-server coworker compare --session ID` | Single-prompt vs. observation extraction review note |
| `pawn-server coworker observations --session ID` | Observations stored by the last emergence run |
| `pawn-server coworker labels import` / `labels stats` | Learn from ticked compare notes; label counts |
| `pawn-server coworker ranker` | Retrain the relevance ranker and print its AUC |
| `pawn-server coworker reindex` | Backfill the knowledge index |
