# Inbox triage: mute, check, guided tasks

Status: phases 1-4 implemented (2026-11-30). Follows one day of real portal use.

## The friction

1. **Cleaning costs more than the items are worth.** A session yields one or two
   items that matter and many background ones, but each item needs its own
   click (and a confirm dialog for delete).
2. **There is no session-level verb.** "This whole conversation is noise" takes
   multi-select + delete, and delete has side effects the user does not want:
   - every item gets a `reject` label, so the ranker learns "these extractions
     were wrong" when the truth is "this conversation does not matter";
   - fingerprints are suppressed, so the same topic is hidden even when it
     comes up later in a meeting that does matter;
   - **the source's `em_observations` stay `live`**, so the session keeps
     feeding subjects, boards, brainmap and the night jobs anyway.
     Item triage does not reach the emergence layer at all.
3. **TODO / Task do not lead anywhere.** `todo` writes a TaskNotes note under
   `Pawn/TaskNotes/Tasks/` that nothing in the portal reads. `task` sends a
   single-shot `ask` job on the item text. Neither matches what the user
   actually wants:
   - a **check**: "make sure this happens", looked at while planning a day;
   - a **task** for complex topics, built through a short guided conversation
     so the context (decision, quote, people) is kept.
4. **Later vs. "look at it tomorrow while planning"** are not the same thing,
   and only Later exists.

## Model: what each state means

New item statuses, plus a source-level mute. The current `dismissed` stays for
delete/ignore.

| State | Set by | Inbox | Day | Boards / brainmap / night | Ranker label |
|---|---|---|---|---|---|
| `new` / `notified` | extraction | Open | items of that day | yes | none |
| `snoozed` | Later | hidden until date | — | yes | none |
| **`planned`** | **Check** | hidden | **Checklist on that day; carried over until resolved** | yes | accept |
| **`done`** | tick in checklist | Closed | done list | yes (as resolved) | accept |
| `filed` | Keep | Closed | — | yes | accept |
| `task` | Task (guided) | Closed | its checks | yes, via its subject | accept |
| **`muted`** | Mute item / source / background | **Muted scope only** | — | **no, unless asked** | **none** (or `background`, see below) |
| `dismissed` | Delete / Ignore | Closed | — | no | reject |

`muted` means "not important", not "wrong". It is reversible, it does not
suppress fingerprints, and it does not train the ranker as a negative.

### What "muting a source" does

`POST /v1/sources/mute` and `/v1/sources/unmute` (body `source_kind`,
`source_ref`, `reason`), stored in one `coworker_source_mutes` table
(migration 0036) for every source, with or without emergence.

1. Every open item from that source → `muted`. Notes are rewritten with
   `status: muted`, not deleted.
2. Its `em_observations` with status `live` → `muted`. Every board, brainmap,
   route and night query already filters `status == "live"`, so they drop out
   with no extra filter code.
3. Subjects whose live evidence is now empty → `muted` (stored in
   `fields.muted_from`, so unmute only restores what mute changed).
   Subjects that also have evidence from other sessions stay, with fewer links.
4. Re-extraction of a muted source (rediarize, `coworker process`) is skipped
   entirely: no model calls, no observations, no items.
5. Not affected: transcript, vault transcript note, People appearances,
   knowledge search, sallm memory. The conversation is still on record and
   searchable. It just does not feed the attention layers.

Unmute reverses 1–3.

### Bringing muted material back on purpose

- Inbox scope **Muted** (next to Open / Closed / All), with Unmute on items and
  source groups.
- Boards: lens spec already has `item_statuses` / `subject_statuses`; add
  `include_muted: bool` (observations), shown as a toggle in board settings.
  Default off.
- Agent: `board_read --include-muted` and an `include_muted` flag on the
  emergence query helpers, used only when the user asks ("what did the muted
  Tuesday call say about X?").
- Sessions tab: muted sessions show a badge and Unmute in the session menu.

## Inbox changes

### 1. Source-first triage (default grouping: By source)

Each source group header shows: title, date, count, and

- **Keep top** — keeps the top-ranked item(s) open and mutes the rest of the
  group (`background` verb, below). The common case in one click.
- **Mute session** — the source-level mute above.
- overflow: Delete all from this session (confirm), Open session, Show on brainmap.

Inside a group, items are sorted by `rank_score` → `quote_score` → kind weight
(decision/commitment/block first). The top `portal.inbox_top_per_source`
(default 2) are shown; the rest fold into **Background (n)**, collapsed, with
its own **Mute background** button.

### 2. Item verbs, reduced

Primary buttons: **Check**, **Keep**, **Task**, **Mute**. Overflow: Later
(date), Delete, Open session / note, Brainmap.

- **Check** (`check` action, arg = date): `status=planned`,
  `snooze_until=date`. Default next working day; menu: Today / Tomorrow / Next
  Monday / Pick date.
- **Keep** = today's `file` (appends to the thread note), renamed.
- **Mute** (item): `status=muted`, label verdict `background`.
- **Task** → guided flow (below).
- **Add TODO** leaves the portal. The API action `todo` stays for Matrix/chat,
  but it becomes an alias for `check` (tomorrow), so every surface lands in
  the plan. TaskNotes writing stays only in the `tasknotes` skill.

### 3. Speed

- **Undo toast** instead of confirm dialogs for mute / keep / check / bulk
  mute (all reversible). Delete keeps its confirm.
- Optimistic removal from the list, so there is no reload per action.
- Keyboard: `j`/`k` move, `c` check, `e` keep, `m` mute, `M` mute session,
  `t` task, `#` delete, `z` undo, `space` select. A short shortcut hint sits in
  the header.
- Multi-select gets the same verbs (Check / Keep / Mute), not only Delete.

### Ranker label: `background`

Add verdict `background` to `ACTION_VERDICTS` for item mute / Keep top /
Mute background. It is **not** in `TRAINING_VERDICTS` at first, so the current
accept/reject ranker is unchanged. Once there are enough labels, it can train
a second "importance" score that drives the top-N fold. Source mute records
no item labels (the conversation is irrelevant; the extractions are not wrong).

## Day: checklist

Checks are items with `status=planned` and a day (`snooze_until`). No new
table: they keep the quote, source, brainmap links and labels for free.
Free-form checks typed in the Day tab become items with
`source_kind=manual`.

- `GET /v1/planner/day` gains `checks`: planned items for that day plus
  **carried over** (planned, earlier day, not done), oldest first.
- Day agenda gets a **Checklist** card above Open items: tick (→ `done`),
  move to another day, drop (→ `muted`), promote to Task, open source.
  An "+ Add check" line creates a manual one.
- `planner_day` CliTool output lists checks and carried-over ones. The
  `day_plan` skill goes through them in the planning chat: confirms what is
  done, moves what is not, and can write them into `## Plan`.
- Morning brief: "N checks today, M carried over".
- `pawn_server/core/planner.py::_open_items_for_day` keeps showing `new` items
  only; checks are their own list.

## Task: guided promotion

**Task** on an item (or a check) opens a portal side chat:
`origin.kind = "item"`, `origin.item_id`, docked like annotation side chats.
A new skill `item_task`:

1. Reads the item, its quote/context, the transcript window around
   `start_sec`, and linked subjects (`board_read` / emergence links).
2. Asks at most three short questions: desired outcome, owner, by when / what
   "done" looks like. It proposes answers from the context so the user mostly
   confirms.
3. Writes the task as an **emergence subject** (`kind: commitment`, or
   `decision` when the item is a decision), with `em_links` to the item's
   observation and a subject event carrying the agreed outcome. The
   commitments and assumption-watch night jobs then track it, and it shows on
   boards.
4. Optionally creates follow-up **checks** on chosen days (milestones), so the
   task comes back during planning.
5. Marks the item `task` and stores `payload.subject_id`.

Automated path (later phase): the night job may propose task promotion for
items that recur or link to an active goal thread. These show as `task_proposal`
inbox items (Approve opens the same guided chat, pre-filled).

The current `_spawn_task` single-shot ask job is removed from the `task` action.

## Phases

1. **Mute + source-first Inbox.** (Done.) Migration 0036
   `coworker_source_mutes`; mute/unmute API (items, observations, subjects);
   re-extract respects mute; Inbox grouping/fold/header actions, undo toast,
   keyboard, Muted scope; `background` label. Tests: `test_portal_inbox.py`,
   `test_emergence_subjects.py`, new `test_source_mute.py`.
2. **Check → Day checklist.** (Done. `check_day` lives in `payload`, not
   `snooze_until`; the agent tool is `check_update`.) `check` action + `planned`/`done` statuses
   (review every `OPEN_STATUSES` use: split into `INBOX_STATUSES` and
   `ACTIVE_STATUSES` so brainmap still shows planned items); planner `checks`;
   Day Checklist card; `planner_day` / `day_plan` / morning brief; `todo` alias.
   Tests: `test_planner.py`, `test_brainmap.py`.
3. **Guided Task.** Item-origin side chat, `item_task` skill + profile, subject
   writer, milestone checks. Tests: new `test_item_task.py`.
4. **Recall + automation.** Board `include_muted`, `board_read --include-muted`,
   Sessions-tab badge; night-job task proposals; `background`-trained
   importance score for the fold.

Docs to update per phase: `docs/COWORKER.md`, `docs/PORTAL.md` (Inbox, Day),
`docs/PLANNER.md`, `docs/EMERGENCE.md`, `AGENTS.md`.

## Open questions

- **Muted subjects with mixed evidence.** Proposed: keep them, with fewer links.
  Alternative: mute when most of the evidence is muted.
- **Should source mute also skip `speakers_refresh` / People appearances?**
  Proposed: no. Who was in the meeting is still a fact.
- **Auto-mute rules** (e.g. sessions under N minutes, or tagged
  `background`)? Left out until there is data from manual mutes.
