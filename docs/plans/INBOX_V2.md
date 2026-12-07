# Inbox v2: admission, lanes, expiry, kanban

Status: phases 0-2 built 2026-12-07 (0: outbox, item notes option, watcher scan, portal; 1: lanes, routing, proposal dedupe and stale cleanup, lane pills; 2: expiry (migration 0047), reopen/promote, bankruptcy, resurfacing, daily budget with a `fold` lane). Left for later: the emergence-link watch rule, the "who is SPEAKER_00?" prompt, re-routing after a speaker rename, and resurfacing under `item_notes: open`. Phases 3-4 built 2026-12-07 (3: board view `GET /v1/portal/inbox/board`, session cards, drop zones, keys 1–5; 4: Watch by person with the matched rule, `remind` / `track` / `not_mine`, learned watch routing, weekly review sections, People "Commitments to you"). Drag and drop is native HTML5 (no SortableJS): on touch screens use the card menu or keys. Not built: Undo for drops other than Not important, the Diagnostics Inbox card. Follows [INBOX_TRIAGE.md](INBOX_TRIAGE.md)
(phases 1-4 built 2026-11-30: source grouping, Keep top, Mute session, checks,
guided Task, undo toast, keyboard). That plan made each triage decision
cheaper. This one cuts down **how many decisions there are** and makes each
one instant.

## Why

A week after the triage work, the Inbox still fills faster than it can be
cleaned. Snapshot of `coworker_items` on 2026-12-07:

| Fact | Value |
|---|---|
| Session items ever acted on (filed, done, task, planned) | 67 of 1,135 (**~6%**) |
| Items dismissed or muted, all time | ~1,070 |
| New items per day, last 2 weeks | 15–138 (typically 40–70) |
| Open items | 194 |
| Open `schedule_proposal` | 64, but **13 distinct texts** ("Daily recap" proposed 8× in one minute) |
| Open `pulse` (HN headlines, etc.) | 26 |
| Open session items owned by `coworker.me` | ~14 of 99 (others: Paul, Edo, Elena, `SPEAKER_00`, none) |
| Open items tied to a goal thread | 2 of 194 |
| Open items flagged `interrupt` | 65 |
| Open items with `payload.importance_score` | 63 of 194 |

There are three problems:

1. **Everything is admitted.** Extraction, proposals and pulses all land in one
   list, and the user is the only filter. The ~1,000 dismissals say so.
2. **Pawn has one user.** An item owned by someone else is never a task. It
   matters only when it **affects** the user (a goal, a commitment, a
   deadline).
3. **Actions are slow.** See "Why actions are slow" below.

## Principles

- **The Inbox holds only what the user can act on.** Everything else is still
  stored and searchable (ledger, boards, feeds, People) but it does not ask for
  a decision.
- **Doing nothing is a valid outcome.** Items expire, and that is not a
  rejection.
- **Showing up again means it matters.** An expired topic that comes back in a
  later session returns with a badge.
- **Dragging a card is the decision.** The kanban columns are where items go,
  and every drop maps to an existing action.
- **An action writes the DB and returns.** Notes, thread appends and
  embeddings follow in the background.

---

## Why actions are slow

From reading `pawn_agent/core/coworker/actions.py` and timing its parts
(2026-12-07):

| Cost | Where | Measured |
|---|---|---|
| S3 read + write of `Pawn/Items/{id}.md` on every action | `_rewrite_note` → `_existing_note_fields` + `store.write` | 60–250 ms per call, 2 calls |
| S3 read + write of the thread note (`file`, `task`) | `_append` | 2 more calls |
| Label embedding | `record_item_label` → `embed_many` | **2.1 s cold**, fast when the model is loaded; Ollama unloads idle models |
| All of the above runs **synchronously in the event loop** | `_apply` is `async` but calls the DB and S3 directly | blocks SSE, Matrix and other routes while it runs |
| Bulk is one action at a time | `apply_bulk` loops over `apply_action` | 50 items ≈ tens of seconds |
| Vault watcher reads **every** item note every tick | `vault_watcher._apply_item_actions`: `store.list` + `store.read` × 380 notes, every 15 s | one pass ≈ 25–90 s, longer than the interval, so S3 is read almost nonstop |

Not measured yet: whether the portal reloads the list and counts after each
action. Phase 0 adds timing logs per step before changing anything.

---

## Phase 0 — Make actions instant

**Goal:** a single action takes under 150 ms (p95) and 100 items in bulk take
under 1 s. The server never blocks while you triage.

1. **The request only updates the DB.** `apply_action` updates status (and the
   payload for checks) and records the label row **without an embedding**,
   then returns.
2. **Everything else goes to an outbox.** New table `coworker_item_effects` (migration 0045)
   (`id`, `item_id`, `effect` = `note` | `thread_append` | `label_embed` |
   `research` | …, `args` JSON, `attempts`, `done_at`), worked by a loop in
   `pawn-server serve` next to the coworker worker:
   - `note` is idempotent. It renders the note from the current row, so
     repeated effects for one item collapse into one write.
   - `label_embed` batches: one `embed_many` for every pending label.
   - `thread_append` and `research` keep their current behaviour.
3. **No blocking calls on the event loop.** Whatever stays synchronous in the
   request runs in `asyncio.to_thread`.
4. **Real bulk.** `apply_bulk` updates every row in one transaction
   (`itemdb.update_items`), suppresses fingerprints in one call, and queues
   one batch of effects. Labels are still one small upsert per item.
5. **Vault watcher stops the full scan.** Read only the notes of items that
   are open in the DB, and skip a note whose S3 `LastModified`/ETag has not
   changed since the last tick. When the Obsidian plugin is removed, drop
   frontmatter triage entirely (see open questions).
6. **Fewer item notes.** New option `coworker.item_notes: all | open | none`.
   Built with default `all` (no change), because `open` also removes closed
   items' knowledge-search entries; switch it in Settings → Coworker. Under
   `open` a closed item's note is removed by the outbox and comes back if the
   item reopens. Once lanes exist, ledger and feed items never get a note.
7. **Keep the embedding model loaded.** Pass Ollama `keep_alive` for the
   embedding model (configurable), or rely on the batched `label_embed`.
8. **Portal:** after an action, update the list and header counts locally
   from the response. Never reload the whole list.

Tests: `test_portal_inbox.py` (bulk is one transaction), new
`test_item_effects.py` (outbox collapse, retry, batch embed),
`test_vault_watcher.py` (only changed open notes are read).

## Phase 1 — Admission and lanes

**Goal:** an extracted item goes to the right place when it is inserted. The
Inbox only gets what is the user's to act on.

New column `coworker_items.lane` (migration 0046), set by a new
`pawn_agent/core/coworker/admission.py::route(item, cfg)` that every
`insert_item` caller goes through (pipeline, scheduler, pulses, task
proposals, people refresh, follow-ups):

| Lane | Gets | Shown as |
|---|---|---|
| `inbox` | Items owned by `coworker.me`; unowned commitments and blocks; manual checks | The Inbox and its kanban |
| `approvals` | `schedule_proposal`, `pulse_proposal`, `task_proposal`, `people_update`, `proposal` | A strip of yes/no cards above the board |
| `watch` | Someone else's item that **affects** the user (rules below) | "Waiting on / impact" column |
| `ledger` | Other people's commitments and decisions with no effect on the user; unowned open questions and decisions | Not in the Inbox. Still in boards, brainmap, session Items and search |
| `feed` | `pulse` alerts that are not `--interrupt` | Unread count on the Pulses tab; the Inbox header shows a chip |

**When someone else's item affects the user** (`watch`) — start with cheap
rules and add the emergence-link rule after:

- the text or quote names one of `coworker.me`;
- it is linked (`em_links`) to a subject that has an open item of the user's,
  or to an active goal thread;
- it has a `due` within `coworker.inbox.watch_due_days` (default 7) and a
  thread.

**Unknown speakers** (`SPEAKER_xx`): route to `ledger` and show one "Who is
SPEAKER_00?" prompt on the session card (links to Speakers). After the speaker
is renamed, the session is routed again.

**Deduplication:**

- `scheduler._mirror_proposal` puts `proposal_id` into the fingerprint, so
  identical proposals never match. Fingerprint on `action` + normalized
  `payload` instead. When a new proposal duplicates an open one, the open one
  is marked `superseded` and points to the new one.
- `schedule_propose` refuses a proposal identical to an open one and returns
  the existing id (the agent sees "already proposed").

**Backfill:** `pawn-server coworker route --dry-run` prints how the open
items would be routed, then `--apply`. Items moved out of `inbox` keep their
status, so nothing is lost.

Header counts become per lane: `Inbox 12 · Approvals 3 · Watch 4 · Feed 26`.

Tests: new `test_inbox_admission.py` (routing table, me matching, watch rules,
proposal dedupe), `test_agent_scheduler.py` (duplicate proposal).

## Phase 2 — Expiry and daily budget

**Goal:** the Inbox empties itself. A steady state of fewer than 20 open items
needs no cleaning sessions.

**Expiry:**

- New column `expires_at` (migration 0047), set at insert from
  `coworker.inbox.ttl_days` per kind (defaults: `open_question` 3,
  `decision` 2, `block` 5, `commitment` = `due` + 1, else 7). Checks
  (`planned`) and approvals do not expire.
- The coworker worker moves due items to the new status **`expired`**. It
  writes no label, does not suppress the fingerprint, and removes the note.
- The morning brief says "7 items expired yesterday" with a link to the
  Expired scope (next to Open / Muted / Closed).

**Showing up again:**

- At insert, a new item that matches an `expired` or `muted` item (same
  fingerprint, or within `related_max_distance` with the existing related-link
  embedding) increments the existing `recurrence` column and carries
  `payload.resurfaced_from`. The card shows "mentioned again (2×)".
- Coming back raises its importance score. Three or more returns admits it
  even over budget.

**Daily budget:**

- `coworker.inbox.daily_budget` (default 10) caps how many items enter the
  `inbox` lane per day. The order is `importance_score` → `rank_score` →
  kind weight.
- Items arrive session by session, so the rule is a running cap: once the
  budget is used, a new item is admitted only if it outscores the weakest
  item admitted today, which then moves to `ledger` with `payload.over_budget`.
- The Inbox shows "**8 more below the fold today**", which opens them read-only
  with a Promote action.
- `importance_score` must be present for this to work: compute it at insert
  (today only 63 of 194 open items have it).

**Declaring bankruptcy:** "Expire everything older than…" (date picker) sets
`expired` in bulk, with undo.

Tests: `test_inbox_admission.py` (budget displacement, resurfacing),
`test_item_task.py` (importance at insert).

## Phase 3 — Session cards and kanban

**Goal:** a day's triage is a few drags.

The Inbox panel defaults to a **board view**, with the current list one toggle
away.

```
 Approvals: [Daily recap 09:00 ✓ ✗] [Pulse: CVE watch ✓ ✗]          Feed 26 ›
┌──────────────┬────────────┬────────────┬──────────────┬──────────────┐
│ Incoming     │ Today (≤5) │ This week  │ Watch        │ Done today   │
│ session cards│ Day checks │ checks on  │ others' items│ done / filed │
│ + lone items │ for today  │ later days │ that affect  │ (clears at   │
│              │            │ / snoozed  │ the user     │  midnight)   │
└──────────────┴────────────┴────────────┴──────────────┴──────────────┘
        drop zones:  [ Keep ]   [ Not important ]   [ Never again ]
```

**Every drop is an existing action** (no new verbs):

| Drop on | Action |
|---|---|
| Today | `check` today |
| This week (on a day) | `check <date>` |
| Watch | `later` with a date (it comes back) |
| Done today | `done` |
| Keep | `file` |
| Not important | `mute` (label `background`) |
| Never again | `ignore` (fingerprint suppressed) |

**Session card** (in Incoming):

- Title, date, a one-line summary from the analysis, and
  "3 for you · 12 in ledger · 2 impacts · 1 unknown speaker".
- Clicking opens the user's items inline. Dragging the whole card applies
  the drop to all of its open `inbox` items (one bulk call).
- "Rest → background" mutes everything in that session except the items
  already moved (today's Mute background, renamed).
- A session with no `inbox` items shows no card.

**Today's limit:** dropping a sixth card into Today is allowed, but the column
header turns amber. The limit is a nudge, not a block.

**Implementation notes:**

- Drag and drop: SortableJS (via `vuedraggable` for Vue 3), which also handles
  touch, so the board works on the phone.
- Undo toast, optimistic updates and keyboard shortcuts are kept from
  INBOX_TRIAGE. Keyboard: `1`–`5` move to a column, plus the existing keys.
- The Today and This week columns read the same data as the Day checklist
  (`planner` checks), so the two views never disagree.
- The board must not become a fourth copy of Day / boards / brainmap. It
  replaces the Inbox list as the default view.

Tests: `make portal-test` (column ↔ action mapping, session-card bulk drop,
undo).

## Phase 4 — Impact view

**Goal:** understand and manage what other people's actions and decisions do
to the user's work, without triaging them.

- The **Watch** column groups by person: "Paul: 2 commitments affect *Q1
  planning*". Each card says why it affects the user (the rule that matched).
- Card actions: **Remind me on its due date** (check on `due`), **Track as
  subject** (links it to the user's emergence subject), **Not my concern**
  (moves it to `ledger` and records a label so the watch rules learn).
- Weekly review: "What others committed that affects you", "overdue
  commitments from others", from `ledger` + `watch` + emergence commitments.
- People notes get a "Commitments to you" section, from the same data.

---

## Config summary

```yaml
coworker:
  item_notes: open          # open | none | all
  inbox:
    daily_budget: 10
    watch_due_days: 7
    ttl_days:
      open_question: 3
      decision: 2
      block: 5
      default: 7            # commitment: due + 1 when due is set
```

All of these go into the Settings registry (live where possible).

## Measuring

The Diagnostics tab gets an Inbox card:

- items admitted per day by lane, open inbox count, expired per day;
- share of items acted on per kind and per source ("you mute 97% of decisions
  from decy-weekly"), with a one-click "route to ledger" rule (a later step);
- action latency p50/p95 and outbox backlog.

Done means: open `inbox` items stay under 20 for two weeks without a cleaning
session, and single-action p95 is under 150 ms.

## Phases and order

0. **Speed.** Outbox, DB-only actions, real bulk, vault watcher fix,
   `item_notes`. First, because a slow drag makes the kanban pointless.
1. **Admission + lanes + proposal dedupe.** Cuts the most volume (about 120 of
   the 194 open items move out of the Inbox).
2. **Expiry + resurfacing + budget.**
3. **Board view + session cards.**
4. **Impact view.**

Docs per phase: `docs/COWORKER.md`, `docs/PORTAL.md` (Inbox),
`docs/PLANNER.md`, `docs/EMERGENCE.md`, `AGENTS.md`.

## Open questions

- **Remove Obsidian frontmatter triage?** The plugin is frozen and the portal
  is primary. Removing `_apply_item_actions` and defaulting `item_notes: none`
  removes most S3 traffic. Proposed: keep `open` until the plugin is removed.
- **Does `expired` train the importance ranker?** Proposed: no at first. Later
  maybe as a weak `background`, once there is data on how many expired items
  came back.
- **Unowned items:** commitments and blocks go to `inbox`, open questions and
  decisions go to `ledger`. Should that depend on the session (e.g. a 1:1 vs. a
  10-person call)?
- **Pulse alerts with `--interrupt`:** stay in `inbox`. Should Feed also hold
  pulse *repairs* and pauses, or should those be approvals?
- **"Me" for a speaker:** `coworker.me` is a list of names. Should a session
  where the user is `SPEAKER_00` (not enrolled) still match by voiceprint?
- **Auto-route rules from the acceptance stats** ("decisions from source X →
  ledger"): automatic, or always suggested and confirmed?
