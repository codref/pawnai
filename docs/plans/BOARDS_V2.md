# Boards v2: case files that converge

Status: plan, 2026-12-07; decisions taken the same day (see the end). Phase 0
built 2026-12-07: `em_links.why` (migration 0048) on strings and cards, new
boards with `expand: false`, display-time stacks (`board_stack.py`), board
hunch cap and dedupe, 14-day hunch expiry, Show web replacing the Items board
in the menus. Phase 1 built 2026-12-07 (migration 0049, `board_ledger.py`,
`BoardDesk.vue`): the ledger and activity log are `portal_board_entries` /
`portal_board_log`; the question stays in the existing `subject_id` column
(no `question_subject_id`); `board_facts` waits for the merge step in phase 3;
a question board's evidence and pulse wire cards are still drawn live, and
move to the ledger with the shifts; Undo covers card moves, note cards and
Pawn's links, while ties, cuts and lassos are logged as a record only.
Phase 2 built 2026-12-07 (`CaseFile.vue`, `MatrixView.vue`, `CaseCard.vue`,
`lib/brainmap/case.ts`): Case and Matrix views computed in the portal from
the board graph (claims = the question's hypothesis children; sides from
string roles; ACH ranking by weighted evidence against); the view is kept in
`portal_boards.view`; "Since you last looked" comes from the log
(`board_ledger.since`); a draft gets its question and claims from the Case
view (`POST …/question`, `POST …/claims`). Not in phase 2: the gaps row and
Work this board wait for shifts (the gaps show when a verdict has them), and
cross-claim strings are chips plus hover highlights rather than drawn lines.
Phase 3 built 2026-12-07 (migration 0050, `pawn_server/core/board_shift.py`,
`ShiftBar.vue`, desk Shifts tab): shifts are `portal_board_shifts` rows run as
`board_shift` jobs; the evidence × claim ratings live in
`portal_board_ratings` (drawn as strings unless a string already exists);
merged restatements are a `merged` entry state with `fact_ref` (no separate
`board_facts` table); config `agent.boards` (Settings → Boards). Not in phase
3: shifts do not call dreaming (the verdict step proposes and retires
claims), a stall asks the user one thing instead of splitting or narrowing
the question, shift work does not write `em_labels` yet (phase 5), and the
investigate step searches only what Pawn already has (web is phase 4).
Phases 4 and 5 built 2026-12-07 (migration 0051, `board_web.py`,
`board_sources.py`, `board_learn.py`, `BoardSourcesDialog.vue`,
`CaseWall.vue`): a full shift runs one research turn on the top gap
(`board_web.investigate_web`, the `browse` skill, findings as JSON); only
pages the browser really opened count, cited ones become `read:{id}` web
cards (`portal_board_reads`, which also keeps pages read but not cited, and
pages Sources refused), and the brief is written under `Pawn/Reads/`. Saved
Library articles come in as `lib:{id}` cards (tied to the question or its
claims by the Library night job, or sharing most of a question's words).
Sources are enforced after the fact: the rules go into the prompt and a page
on a refused host never becomes a card (the browser itself is not blocked).
A stuck board first narrows its question or splits it into new question
boards (`split`, undo archives them), then stalls. Shifts call board
dreaming when a question has fewer than two claims. Learning labels are
`em_labels` with `target_kind: board_shift` (one per log row): undo and
overruling on the desk are rejects, work standing after `label_after_days`
is an accept (the night job's sweep); a separate board ranker
(`{state_dir}/emergence/board_ranker.json`) filters found candidates once it
has `learn_min_labels`, and the latest rejects go into the sort prompt. The
case wall is the reserved board name `wall` (`#/brainmap/wall`, More → Case
wall, `g w`); shared facts are the strings between tiles and an "also on"
chip on the card. Not built: per-board limits beyond pages are API-only
(`PATCH {budget}`); the card dossier has no "History" section yet (the
Activity tab has it); and the board chat has no `/shift` command. Follows the user-board work in
[PORTAL.md#boards](../PORTAL.md#boards) and the night job in
`pawn_agent/core/emergence/board_night.py`.

## Why

Boards look good but don't help much. There are four problems:

1. **They fill up.** Every route adds cards and none takes them away. A lens
   seeds up to 60 subjects, 30 nearby observations and 25 evidence links per
   subject, and `expand` (on by default) adds one hop of everything those
   cards feed. A pin brings the card's whole web (`webFor`). The night job
   links up to 24 candidates per board per night. Cards leave only when the
   user hides them one at a time. The cap is `MAX_NODES = 400`.
2. **You can't read them at a glance.** The force layout puts cards where the
   physics settles them, so where a card sits means nothing. A relation shows
   only as the colour of a string, and with 30+ strings nobody reads colours.
   A card doesn't say why it is on the board: the backfill prompt asks for a
   `why` per link, but it is thrown away after the night note.
3. **Evidence piles up and repeats.** The same point turns up again in every
   meeting that raises it ("Davide plans to escalate the delays" /
   "Davide intends to escalate ongoing delays…"). Each copy is its own
   observation and its own card. Backfill skips only the observation ids it
   already has, not points it already has. Hunches build up too: 23
   hypotheses are `proposed`, 1 `active`, and none is ever retired.
4. **Nothing converges.** A question board has no answer, no confidence and no
   end state. Each night adds evidence and writes a note. The note's
   `answered: yes` becomes a provocation's wording and nothing else. Nothing
   asks "what would settle this?", and nothing goes looking for it. Pawn can
   now browse the web, but the board shift never uses it.

The **Items** brainmap has problems 1 and 2 at full scale: 150 open Items
plus their web, in a force layout, with no grouping. That job now belongs to
the Inbox board (`inbox_board.py`).

Snapshot (2026-12-07): 3 user boards (1 question, 2 manual). The question
board has 37 evidence links from 9 sources. Only 1 pair of them is above 0.85
cosine, so the duplicates are restated points, not near-identical text, and
embedding dedupe alone won't catch them. `em_links` by origin: dream 48,
board 45, directed 70, user 12.

## The model: a board is a case file

A real investigation wall follows a few rules. Boards v2 makes them the data
model instead of leaving them to how things happen to be laid out:

- **One question per board.** A board with a question shows it first. A board
  without one is a **draft**: a scrapbook Pawn works like any other board,
  whose first job is to find the question (see "Drafts" below).
- **Claims answer the question.** Candidate answers are claims (the existing
  `hypothesis` subjects, children of the question). Keep 2 to 5 open at a
  time. This is Heuer's *analysis of competing hypotheses*: evidence counts
  only by how well it tells the claims apart.
- **Evidence sits beside the claim it bears on**, on its *for* or *against*
  side. Position says how a card relates, so strings are only needed for
  cross-links.
- **A fact appears once.** Restatements stack behind one evidence card that
  shows a corroboration count ("×4 · 3 meetings · 2 people"). More sources
  make a card stronger, not a second card.
- **Nothing goes on the wall unchecked.** Anything dropped on a board, by the
  user or by Pawn, lands in the **tray** first. A shift sorts the tray: it
  places each card (claim and side), merges it into an existing fact, or
  discards it with a reason.
- **The board keeps a verdict.** The current answer, a confidence, what
  changed in the last shift, and the 1 to 3 gaps that would move it most.
- **A board ends.** It closes as *Concluded* (with the verdict written down),
  *Stalled* (needs the user), or *Dropped*.

## Shifts: Pawn works the case

A **shift** is one bounded working session by Pawn on one board. It always
runs the same protocol, so each shift leaves the board tidier and closer to
an answer, never just bigger.

| Step | What happens | Bounded by |
|---|---|---|
| 1. Sort the tray | Each tray card is placed (claim + side + one-line `why`), merged into an existing fact, or discarded with a reason | tray size |
| 2. Merge | Group restated evidence into facts. Find candidates by embedding at a loose threshold (~0.75) plus same speaker or thread, then let the model judge "same point?" in one batched call | candidate pairs |
| 3. Score | Fill in the evidence × claim matrix (consistent / inconsistent / neutral) for new or changed facts only, then rank claims by how much evidence goes against them (ACH ranks by disconfirmation, not by support) | new facts |
| 4. Find the gap | Name the 1 to 3 checks that would best tell the leading claims apart ("Did Rob agree to the Q1 escalation path?") | — |
| 5. Investigate | Go after the top gap. Internal first: `session_transcript`, `note_search`, `library_search`, People. Then the web, through the research turn (`research.py`) with `browser_open/read`. Pages it reads become **web evidence** cards that carry the URL, a quote and the date, and are saved under `Pawn/Reads/` | `boards.shift.max_steps`, `max_pages`, allowed domains |
| 6. Update the verdict | Set the leading claim, a confidence (low / medium / high) and the change since the last shift. Retire claims that have only evidence against them, and claims with no evidence after `retire_after_shifts` | — |
| 7. Check for convergence | See below | — |
| 8. Report | Post one **shift report** card in the board chat: what came in, what went out, the verdict and its change, the gaps, pages opened. The stored report is the shift's audit trail | — |

**What starts a shift:**
- **A drop.** Anything dropped on a board (card, inbox item, chat, capture,
  link, file, a typed concept) starts an **intake shift** at once: steps 1-3
  for the new cards, then step 5 only if the drop opens a new gap. Drops
  within `shift.drop_debounce_s` (20 s) join one shift, and a drop during a
  running shift joins its tray and is handled before that shift ends.
- **Work this board** (a button and `/shift` in the board chat): a full shift.
- **The night job**: a full shift on every board that is open or a draft. It
  replaces today's backfill, dream and note.

Shifts run as background jobs (`vault_tasks` `kind: board_shift`), one at a
time per board, so they show in the job list and can be cancelled. The board
header shows "Pawn is working: sorting 3 cards…" from the job's progress
events.

**Convergence rules** (step 7):
- Confidence is high, and the last `settle_shifts` (2) shifts added no
  evidence that tells the claims apart: Pawn **concludes** the board. The
  verdict goes into the question's `Pawn/Questions/` note (and a `decision`
  subject), the board is frozen, and a `board_update` provocation tells the
  user. **Reopen** undoes it.
- No change after `stall_shifts` (3) shifts: **Stalled**. Pawn first tries on
  its own to split or narrow the question (logged). If that doesn't help
  either, it asks the user one specific question, and night shifts on that
  board stop until the user answers. Drops and Work this board still run.

**Budget.** It is generous and configurable. Each shift has its own limits:
`boards.shift.max_steps` (default 80), `max_pages` (40), `max_llm_calls` (60),
and `max_minutes` (20); an intake shift has a quarter of each. The night job
has its own `boards.night_budget` (separate from the emergence night budget),
and boards share it by how recently they were dropped on or opened. Every
limit can be overridden per board, from the board's Settings menu. A shift
that hits a limit stops cleanly: it writes its report with what was left,
and the next shift starts from those gaps.

**Autonomy: full, and revocable.** Pawn does everything a user can do on a
board, without asking: place, merge and discard cards, add and retire claims,
rephrase, split or narrow the question, read the web, conclude, and reopen
when new evidence breaks a verdict. Nothing is a ghost any more, except on
boards where autonomy is revoked. Three controls, all from the board header:
- **Autonomy** per board: `full` (default) | `propose` (today's
  behaviour: every change is a ghost to accept or burn) | `off` (no shifts;
  drops just land in the tray). A global default is `boards.autonomy`.
- **Undo** on any single action in the log, or **Undo shift** to roll back
  everything one shift did (from `changes`, newest first; an undo of an
  undone card that later changes is refused with the reason).
- **Pause**: stop the running shift now and keep what it did so far.

Every undo is an `em_labels` reject with `surface: board_shift`, so the
ranker learns what Pawn should not do; everything not undone after
`boards.label_after_days` (7) becomes a quiet accept.

**Log: Pawn always says what it did.** Every action goes to `board_log`,
whoever made it: what was done, to which card, why (one line), the evidence
or page behind it, the shift, and whether it was undone. Tool calls and pages
read are logged too, with their URL and a short excerpt. The log shows in
three places:
- **Activity** panel on the board (filter by shift, action type or card;
  each row has Undo),
- the **shift report** in the board chat (summary on top, rows folded
  below),
- the card's dossier ("History": every time Pawn moved, merged or rated it).

The log is in the DB, not the vault, and is kept for `boards.log_keep_days`
(365). Concluded boards keep theirs.

**Web access.** It is open by default: any domain, up to the page budget, with
`browse.server` safety (host lock per tab, read-only tabs). Domain rules can
be added later, once a board has enough evidence that wandering costs more
than it finds:
- `boards.shift.domains` (global) and the board's own **Sources** setting,
  each with `allow` and `deny` lists. `mode: open` (default; only `deny`
  applies) | `allow_only` (only `allow` applies).
- One click from the log: "Never read this site for this board" adds a deny
  rule; "Only these sources from now on" turns the board's sources so far
  into an allow list.
- Pawn may suggest switching to `allow_only` in a shift report, when the last
  shifts read many pages that were discarded; it never switches by itself.

**Drafts.** A board without a question (a blank board, a lasso spin-off, a
board from a chat) is a **draft**. It gets full automation like any other
board, with a different protocol until it has a question:
1. Sort the tray into clusters (themes) instead of claim columns.
2. Merge restatements into facts as usual.
3. Propose what the board seems to be about: one to three candidate questions,
   each with the facts it would use.
4. Investigate lightly (internal first, a smaller web budget,
   `boards.draft.max_pages`, 10) to fill in what the clusters need.
5. Once one question covers most of the board (`draft.promote_coverage`, 0.6
   of facts), Pawn **sets the question**, and the board becomes `open` and is
   laid out in Case view; the facts that do not fit stay in a "Not about this"
   column, or spin off to a new draft if they form their own cluster. Logged
   and undoable like everything else.

A draft that never converges on a question stays a draft (Web view,
clusters shown as groups). The user can type a question at any time, and the
board becomes `open` straight away.

## Readability

**Case view is the default layout.** Its structure is fixed:

```
┌──────────────── QUESTION ─────────────────────────────────────┐
│ Must Davide fix things with Rob first?   Leaning: Claim B  ●●○ │
│ Since you last looked: +3 facts, 1 claim retired, 2 pages read │
├──────────── Claim A ─────────┬──────────── Claim B ───────────┤
│  FOR             AGAINST     │  FOR             AGAINST       │
│  [fact ×3]       [fact]      │  [fact ×4]                     │
│  [web ↗]                     │  [fact]                        │
├──────────────────────────────┴────────────────────────────────┤
│ GAPS: 1. Did Rob agree to …?   2. …          [Work this board] │
├───────────────────────────────────────────────────────────────┤
│ TRAY (5)   ·   DISCARDED (12, with reasons)                    │
└───────────────────────────────────────────────────────────────┘
```

- **Cards say why they are there.** The `why` line (now stored), a role stamp
  (FOR / AGAINST / RESOLVES), a source chip (meeting tape, chat, capture,
  web, note) with its date, the speaker, and the corroboration stack. A fact
  with one source looks weaker than one with four: pips, not colours.
- **Strings are hidden at rest** in Case view. Hover or select a card to show
  its links. Cross-claim strings (one fact bearing on two claims) always
  show, because they are the diagnostic ones.
- **Limits per column.** At most `cards_per_side` (5) facts per claim side,
  ranked by diagnosticity × corroboration. The rest fold into "+7 more".
- **Two more views** on the same data: **Matrix** (ACH grid: facts × claims,
  sortable by diagnosticity, which is the fastest way to see why a claim
  leads) and **Web**, the current cork board, kept for free exploration and
  the lens/brainmap look. The board remembers which view was used last.
- The "Since you last looked" line replaces gold **NEW** stamps, which do not
  scale past a dozen cards.

**The Items brainmap is retired as a destination.** **Show on brainmap**
becomes **Show web**: a 2-hop view around one item, capped at about 25 cards,
opened in Web view. In the More menu, Brainmap opens the **Case wall**
instead: one tile per board with its question, leading claim, confidence,
last shift and status (open / stalled / concluded). Strings between tiles
show which boards share facts.

## Data model (migration 0049)

- `portal_boards`: add `question_subject_id` (null while a draft),
  `state` (`draft|open|stalled|concluded|dropped`), `autonomy`
  (`full|propose|off`, null = global default), `budget` jsonb (per-board
  overrides), `sources` jsonb (`mode`, `allow`, `deny`), `verdict` jsonb
  (`claim_id`, `confidence`, `summary`, `gaps`, `updated_shift`),
  `view` (`case|matrix|web`).
- `board_log`: `(id, board, shift_id, at, actor pawn|user, action, target_ref,
  before jsonb, after jsonb, why, evidence_refs, url, undone_at,
  undone_by)`. It is the source for Undo, the Activity panel and the
  dossier history. `board_shifts.changes` is then just the shift's log ids.
- `board_entries`, the membership ledger. It replaces the `pins` and `hidden`
  arrays and the implicit `expand`: `(board, ref, state tray|placed|merged|discarded,
  claim_id, side for|against|resolves|context, why, fact_id, added_by
  user|shift|lens, shift_id, created_at, decided_at)`. A lens adds matches as
  `tray` rows instead of putting them on the wall straight away.
- `board_facts`: `(id, board, canonical_text, embedding, source_count,
  people, first_seen, last_seen)`. Facts are per board, so a merge never
  touches the `em_observations` rows other features read.
- `board_matrix`: `(board, fact_id, claim_id, rating consistent|inconsistent|neutral, by, shift_id)`.
- `board_shifts`: `(id, board, trigger, status, started_at, ended_at,
  budget_used, report_md, verdict_before, verdict_after, gaps, pages,
  changes jsonb)`. `changes` is what Undo replays.
- `em_links` gets a `why` column, which backfill and shifts fill in.
- Web evidence refs are `read:{note_key}` (the `Pawn/Reads/` note) with URL,
  quote and fetch date, shown as a web card.

When the migration runs, today's `pins` become `placed` entries with no claim
(they show in a "Not yet sorted" column until the first shift), and `hidden`
becomes `discarded` with the reason "hidden by you".

## Code map

- `pawn_server/core/boards.py`: `build()` reads `board_entries` + facts +
  matrix instead of seeding the cork on every load. Lens seeding moves to a
  `refresh_lens()` that adds tray rows. `snapshot()` follows the case
  structure (question, verdict, claims, top facts per side, gaps, tray size),
  which also makes the board chat prompt much shorter.
- New `pawn_agent/core/boards/shift.py`: the 8-step protocol, with each step
  a small function using `ask_json`, plus the investigate step as a sallm
  turn under a `ShiftProfile` (board tools + browse + research, step and page
  limits). New `merge.py` (fact clustering) and `verdict.py` (ranking,
  convergence).
- `board_night.py`: `work_boards` runs one shift per open board within the
  budget. `backfill` becomes the shift's internal-search source, and
  `dream_board` its claim generator, with dedupe against the board's own
  claims and a cap on open claims.
- CliTools: `board_place`, `board_merge`, `board_verdict`, `board_shift`
  (start), next to `board_read` / `board_propose`. Skill `board` gains the
  case-file rules.
- Portal: `components/brainmap/CaseView.vue`, `MatrixView.vue`,
  `ShiftReport.vue`, `Tray.vue`, `CaseWall.vue`. The existing `BrainBoard.vue`
  becomes the Web view. Engine tests for the column layout and the fold rules
  go in `lib/brainmap/case.test.ts`.
- Config `boards:`: `autonomy`, `night_budget`, `label_after_days`,
  `log_keep_days`, `shift.max_steps|max_pages|max_llm_calls|max_minutes`,
  `shift.drop_debounce_s`, `shift.domains.mode|allow|deny`,
  `draft.max_pages`, `draft.promote_coverage`, `cards_per_side`,
  `max_open_claims`, `retire_after_shifts`, `settle_shifts`, `stall_shifts`.
  All of them are in the Settings registry (group Boards); the per-board
  overrides are in the board's Settings menu.
- Drop hook: `boards.add_to_tray()` is the one entry for every drop route
  (picker, tray drag, sidebar row, Inbox send, chat "Send to board",
  captures). It writes the entries and enqueues or extends the intake shift.
- Portal: `ActivityLog.vue` (board panel), autonomy/pause control in the
  board header, Sources editor.

## Phases

**0. Stop the bleeding** (small, no new layout):
store the backfill `why` on `em_links` and show it on cards; turn `expand`
off by default for new boards; stack observations at display time when the
cosine is above 0.8 and the speaker or thread is the same; dedupe hunches
against the board's own claims and cap them at `max_open_claims`; retire
`proposed` hypotheses that got no evidence after 14 days (status `expired`,
no label); replace the Items brainmap entry with Show web (2-hop, cap 25).

**1. Ledger, tray and log:** migration 0049 (`board_entries`, `board_facts`,
`board_log`, the new `portal_boards` columns, existing blank boards become
`draft`), lens → tray, every drop → `add_to_tray`, a manual Sort for the
tray in the UI, the migration of pins and hidden, the Activity panel with
Undo for user actions.

**2. Case view:** question header, claim columns, for/against sides, folds,
strings hidden at rest, "Since you last looked", Matrix view.

**3. Shifts (internal) with full autonomy:** the protocol without web
research, `board_shifts`, the intake shift on drop (debounced), Work this
board, the night job calling it, the shift report, Undo / Undo shift /
Pause, the autonomy setting (`full|propose|off`), convergence (Conclude /
Reopen / Stalled), verdict written to the Questions note, the draft protocol
and question promotion.

**4. Shifts on the web:** the investigate step uses the research turn with the
generous page budget, open by default. Pages read are logged with URL and
excerpt; web evidence cards come from `Pawn/Reads/`. Library articles count
as evidence. Board Sources (allow/deny, `allow_only`) and the one-click rules
from the log.

**5. Case wall and learning:** the wall of boards; shared facts between boards;
the user's undos and accept/burn verdicts on shift work feed `em_labels` and
the ranker, which then weights placement and merges.

## Tests

`tests/test_board_ledger.py` (migration of pins/hidden, tray states, lens refresh),
`tests/test_board_merge.py` (fact clustering with a fake judge),
`tests/test_board_shift.py` (protocol steps with fake `ask_json`, undo,
budget stop, convergence and stall rules, no-web mode),
`tests/test_emergence_boards.py` updated for the night shift; portal
`case.test.ts` (column layout, folds, cross-claim strings).

## Decisions (2026-12-07)

1. **Autonomy: full and revocable.** Pawn acts without asking on every board
   action, concluding included. The user can revoke it per board (`propose`
   or `off`), undo any action or whole shift, and pause a running shift.
2. **Shifts: at night, on demand, and right after a drop.** A drop starts an
   intake shift at once (debounced).
3. **Freedom with a record.** Every action, tool call and page read is in
   `board_log`, shown in the Activity panel, the shift report and the card's
   history.
4. **Budget: generous and configurable**, globally and per board. Web access
   is open by default; allow/deny lists and `allow_only` can be turned on
   per board once it has enough evidence.
5. **Boards without a question are drafts**, fully automated. Pawn clusters
   them and sets a question once one covers enough of the board.
