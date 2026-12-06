# Pawn Portal

The Pawn Portal is the chat-first web UI for Pawn. It replaces the Obsidian plugin as the main way to talk to the agent, browse the vault and triage coworker output. The Obsidian plugin is frozen: it gets no new features and will be removed once nobody depends on it.

- **Frontend:** `portal/` (Vue 3 + Quasar + TypeScript, Pinia stores, Vite build).
- **Backend:** routers under `/v1/portal/*` in `pawn_server/core/portal_api.py`, `inbox_api.py` and `settings_api.py`, mounted by `pawn_server/core/api_server.py`.
- **Storage:** PostgreSQL `portal_*` tables (migrations `0026_portal`, `0027_portal_index`; models in `pawn_server/core/portal_models.py`). The agent's own memory stays in sallm.

## Running it

```bash
alembic upgrade head               # creates the portal_* tables
make portal                        # vue-tsc + Vite build into portal/dist
pawn-server serve                  # open http://localhost:8000/portal
```

pawn-server serves the build at `/portal` from `api.portal_dir` (default `portal/dist`). Until you build it, `/portal` is simply not mounted. The portal signs in with the same `api.token` bearer token as the rest of the API, and asks for it on first load.

For development:

```bash
make portal-dev                    # Vite on :5173/portal/, proxies /v1 to :8000
VITE_PAWN_MOCK=1 make portal-dev   # in-browser mock API (portal/src/api/mock.ts), no backend
make portal-test                   # vitest + jsdom (portal/src/**/*.test.ts)
```

## Layout

- **Left sidebar: chats.** Saved chats in nested folders, with hierarchical tags (`work/acme/q4`), pin, archive and sorting by updated, created, name or tag. Search covers chats, messages, clips, annotations, vault files and diarization sessions (title and summary). `#tag` in a query filters by tag. A session hit opens the session tab.
- **Right sidebar: files.** The whole vault bucket, with ages and tags. The scratchpad (`portal.scratch_dir`, default `{agent_root}/Scratch`) is always writable. Upload, new note, move and delete follow the vault write guards (free under `Pawn/`, elsewhere only with `pawn: editable`, never `.obsidian/`).
- **Center: workspace.** VS Code-style tabs for chats, files, clips, Inbox, Settings, Sessions, one session, Day, Speakers and Assistants. Groups can be split side by side or floated as windows. A single-click opens an italic preview tab, which is pinned when you send, edit or double-click. The layout is saved through `GET/PUT /v1/portal/workspace`. An empty group shows Today: the next events, sessions that still need a speaker name, and Plan my day.
- **Header.** Day, Sessions (badge = sessions that still need a speaker) and Inbox. Speakers, Assistants and Settings sit in the overflow menu. `g` then `d`, `s`, `i`, `p` or `a` opens Day, Sessions, Inbox, Speakers or Assistants.
- **Save to.** The chip under the files header names the folder that New note and Upload write to. Clicking a folder in the tree targets it (marked with a bar); the chip's menu resets to the scratchpad or picks a recent folder. Remembered per browser.
- **Drag and drop.**
  - Chats: drop a chat or folder on any row of a folder (a folder header or one of its chats) to move it there. Empty space below the tree means the top level (Unfiled for chats). Drop a chat on a tag in the Tags view to add that tag. Drop a vault file on a folder to start a chat there with the file attached. Collapsed folders open after a short hover.
  - Files: drop a vault file on a folder to move it; it asks before replacing a file of the same name. Folders can't be dragged, because the move API handles single files only. Drop files from your desktop on a folder to upload them there, or anywhere else in the sidebar to upload to the Save to folder.
  - Workspace: drop a chat or vault file on a tab group to open it there; drop on an edge to split.

## Chats

Each portal chat (`portal_chats`) owns one sallm conversation key, `chat:{id}` for chats created in the portal. Messages are posted to `POST /v1/portal/chats/{id}/messages`, which streams the same SSE events as `/v1/pawn/chat` (`progress`, `answer`, `job`, `error`, `done`, plus `chat` when the chat is renamed).

The portal keeps its own transcript mirror, `portal_messages`. It gives every message a stable id for clips, annotations and forks, and it stores the raw user text with the context (notes, selection, images, origin, written files) in a separate `context` field instead of inside the prompt. The agent never reads the mirror; sallm remains its memory.

- **Auto-naming.** After the first answer, and again every `portal.auto_name_every` messages, the background model (`agent.default`) titles and tags the chat. It stops once you edit the title or tags (`title_auto` / `tags_auto`). Turn it off with `portal.auto_name: false`.
- **Forks.** "Fork from here" creates a new chat seeded with the transcript up to that message (`pawn_agent/core/sallm_fork.py`). Only user and assistant turns are copied. Skill frames reset and Lance memory chunks are not copied.
- **Side chats.** "Ask about this" on any text opens a new chat whose `origin` records what it was spawned from (`{kind, ref, quote, anchor}`). Its first prompt is grounded in that quote, file or item.
- **Clips.** A few messages, or a selection across them, saved as a `portal_clips` row. A clip can be saved to the scratchpad as a Markdown note.

## Link preview

A plain click on a web link in any rendered Markdown (chat answers, files,
clips, inbox items) opens it in a floating window instead of leaving the
portal. Ctrl/Cmd-, Shift- and middle-click still open a new tab. The window is
not modal: drag it by its header, resize it from any edge or corner,
double-click the header to maximize, Esc to close; its position and size are
remembered in the browser. Links whose scheme a model garbled
(`httpshttps://…`, `https://https://…`) are repaired when Markdown renders
(`repairUrl` in `lib/markdown.ts`).

Whether a site may be shown inside another page is in its headers
(`X-Frame-Options`, CSP `frame-ancestors`), which the portal's JavaScript
cannot read, so the popup first asks `GET /v1/portal/link-preview?url=…&origin=…`
(`pawn_server/core/link_preview.py`). The server fetches the page once
(redirects followed, 512 kB read, cached 10 minutes) and returns `framable`,
the `reason` when not, and the page's title, description, image and icon.

- **Framable:** the page shows in a sandboxed iframe, with "Page looks
  blank? Open it in the browser" for sites that still refuse to render.
  Framed pages usually run logged out (browsers block third-party cookies).
- **Not framable** (many big sites: GitHub, Hacker News, NVD…), an error, or
  plain `http` inside an `https` portal: a card with the title, description,
  image and the reason, and **Open in browser**.
- The fetch refuses private, loopback and link-local addresses, also after
  redirects, unless `portal.link_preview.allow_private` is true.
- **Reader first** (docs/LIBRARY.md#reader): every page, framable or not, is
  read by Pawn's server browser (`POST /v1/portal/link-preview/read {url}`,
  rendered HTML → trafilatura article in `pawn_server/core/reader.py`, plain
  fetch when the browser is off or away, cached 10 minutes, no model tokens)
  and shown in the reader slate (`components/ReaderView.vue`). The **Reader |
  Page** toggle shows the original (iframe or card). The toolbar has text
  size / serif, **Listen**, **Ask** (the page's docked side chat) and **Save**
  (to the library; then a stamped `ARCHIVED // LIBRARY` badge with its tags).
  Selecting text in the reader offers *Ask about this* / *Save with highlight*.
- **Pin** (header button) moves the page into a web tab (kind `web`, ref =
  URL, route `#/web?url=…`, `panels/WebPanel.vue`) with the same preview,
  reload and Open in browser; reader links there open new web tabs.

Plan: `docs/plans/LINK_PREVIEW.md`.

## Library

Saved articles, their tags, collections and narrations: the **Library** tool
tab (`g l`, top bar badge = Intake count) is the operator's console for
cleaning and ordering them. Full doc: `docs/LIBRARY.md`.

## Right-click layer

Any element marked `v-target` gets a shared context menu (`portal/src/lib/actions.ts`): Ask about this, Quote in chat or Add to chat context, Open in a new tab, to the side or in a floating window, Fork from here, Save as clip, Annotate, and Copy text, link or path. Panels add their own actions, for example the triage verbs on Inbox items.

## Annotations

A highlight plus a note on any message, file, clip or item (`portal_annotations`, `/v1/portal/annotations`). The anchor is a text-quote selector `{exact, prefix, suffix}` with a `{start, end}` offset hint, computed in `lib/targets.ts`. On every render `lib/anchoring.ts` re-anchors it: exact match, then whitespace-normalized, then a prefix/suffix bridge, then the offset hint. If all of those fail the annotation shows as **orphaned** in the margin. It is never dropped. `lib/highlights.ts` paints highlights with the CSS Custom Highlight API, so the rendered DOM is never wrapped. An annotation can link to a side chat (`side_chat_id`, with `origin.annotation_id` on the chat).

## File index and tags

`pawn_server/core/file_index.py` extracts searchable text into `portal_file_index`: Markdown and plain text, PDF (`pypdf`), DOCX (`python-docx`), and a one-line caption for images when the background model is vision-enabled (`portal.index_images`). Files over `portal.index_max_bytes` are skipped. Portal writes index the file immediately. `pawn-server serve` also reconciles the whole bucket every `portal.index_interval_seconds` (0 disables the loop), to catch Obsidian Sync and agent writes. `POST /v1/portal/files/reindex` forces a full pass.

File tags are written to the note's frontmatter `tags:` when the note is writable Markdown, and to `portal_file_tags` otherwise. Renaming a tag (`POST /v1/portal/tags/rename`) rewrites chats, clips, annotations, file-tag rows and writable frontmatter.

## Appearance

Right-click a chat, board, folder or file and choose **Appearance…** to set three things, each saved as soon as you pick it:

- **Icon**: any Material icon name. The dialog lists a curated catalog in `lib/iconCatalog.ts`, and you can type any other valid name.
- **Icon tint**: a swatch.
- **Header**: none, a solid swatch, or a gradient preset.

On the sidebar row a header is a 2px stripe beside the icon, and a folder's icon takes the header's lead colour. On an open chat, file or user board tab the header is a banner above the panel, and the tab gets a 2px line in the same colour. Folders never open as tabs, so a folder header shows only in the sidebar.

To colour a tag, right-click it in the Tags view and choose **Colour…**. Sub-tags inherit a parent's colour (`work` → `work/acme`) unless they set their own; the Tags view marks an inherited colour with a ring. Rows show up to three distinct tag colours as small overlapping dots, then `+n`, and the tooltip lists every tag. When the sidebar is narrower than 300px the tag chip is hidden and the dots stand in for it. A coloured chip gets a leading dot.

Colours are palette keys, never raw CSS. The palette is the brainmap neon swatches (`neon ice toxic volt ember red hot violet steel`) plus six gradient presets (`synthwave glacier acid sunset nightcity blackwall`). The CSS for each key lives in `styles.css` as `--pawn-sw-*`, with deeper inks for the light theme. Under the cyberpunk skin, dots and stripes get a faint glow and banners get scanlines.

Settings → Appearance (this browser only, saved in local storage, never on the server) holds the skin, the light/dark mode and the interface **font**. Default keeps Quasar's Roboto stack. The other choices are System mono (nothing to download) and seven bundled OFL fonts: Space Grotesk, Chakra Petch, Rajdhani, Oxanium, JetBrains Mono, Share Tech Mono and VT323. They come from `@fontsource` (Latin subset, weights 400 and 600) and load only when picked or previewed, so the portal never calls a font CDN. Each tile previews its own font. The pick sets `--pawn-font` (and `--pawn-font-adjust` for faces with a small x-height) on `body`. Code, timestamps and labels keep `--pawn-mono`. Code: `lib/fonts.ts`.

Storage and API:

- Tables `portal_entry_styles` (`target_kind` + `target_ref`) and `portal_tag_styles`, created by migration 0042.
- `GET /v1/portal/styles`, `PUT /v1/portal/styles/entry`, `PUT /v1/portal/styles/tag`, in `pawn_server/core/portal_styles.py`. The server rejects keys that are not in the palette (422). An empty style deletes the row.
- Tag renames carry their colours (an existing colour on the target tag wins). File moves carry their style. Deleting a chat, folder, board or file drops its style.
- Frontend: `lib/palette.ts`, `stores/styles.ts`, and `components/style/` (`AppearanceDialog`, `TagDots`, `HeaderBanner`, `EntryBanner`, `useEntryDecor`).
- Row peek: hovering a chat, board or file row in a sidebar for about half a second opens a card docked beside the sidebar (never over the list, so it can still be scrolled). The card shows every tag in its colour plus facts: folder, origin, message and side-chat counts, last activity and when it was created for chats; kind, pinned cards, notes and hidden cards for boards; path, size and when it was modified for files. Once a card is open, moving to another row or scrolling under the pointer swaps it at once. A click, drag, right-click or Esc closes it. Code: `lib/peek.ts` (`v-peek` directive), `lib/peekData.ts`, `components/RowPeek.vue`; in the cyberpunk skin it has a notched corner, a neon lead line and scanlines.

## Inbox

The Inbox tab replaces the plugin's Inbox and has three chips:

- **Items.** Coworker items from `/v1/items`: filter by scope (Open, Closed, Muted, All), kind and text, and triage with Check (onto the Day checklist of the next working day; the arrow picks Today, Next Monday or a date), Keep (file to the thread), Task, Mute, and in the menu Later, Ignore and Delete, or Approve and Reject for proposals. Items can be annotated, and "Ask about this" grounds the side chat on the item's text, quote, reason and note.
  - **By source** (the default) groups items under their session title (`source_title` on `/v1/items`). In the Open scope each group shows its top two items by importance (interrupt, ranker score, kind, recurrence, quote match; `lib/inbox.ts` `splitTop`). The rest fold into **Background (n)**. Group buttons: **Keep top 2** / **Mute background** (bulk mute of the folded items), **Mute session** (a source mute, see [COWORKER.md](COWORKER.md#mute-versus-delete)), and a menu with Open session, Every item from this source and Delete all from this source. In the Muted scope a muted source shows **Unmute session**.
  - **Task** opens a guided side chat (`origin.kind = item_task`, docked to the side). Its first message is sent for you, and Pawn answers with at most three questions (outcome, owner, by when) and proposed answers. Every turn carries the item (`pawn_agent/core/coworker/tasks.py` `item_snapshot`) and runs with `ItemTaskProfile` and the `item_task` skill; once you agree, the `task_commit` tool creates an emergence commitment or decision linked to the item's evidence, adds milestone checks on the Day tab, and marks the item `task`. Pressing Task again reopens the same chat. **Task?** items are night-job suggestions (`task_proposals`): Approve opens the same chat on the original item.
  - Mute, bulk mute and session mute are reversible and show an **Undo** toast; delete keeps its confirm dialog. Multi-select offers Check, Keep, Mute (Unmute in the Muted scope) and Delete. Planned and done checks show under Closed.
  - Keyboard (the keyboard icon lists them): `j`/`k` move, `c` check, `e` keep, `m` mute or unmute, `M` mute the whole session, `t` task, `#` delete, `x` select, `b` show or hide background, `o` open session, `z` undo the last mute.
- **Ideas.** `Ideas/*.md` notes with `status: inbox` (`GET/POST /v1/portal/inbox/ideas`). Keep sets `status: later`. Goal parks a thread in `Goals.md`. Task writes a TaskNotes note. Drop sets `status: dropped`. A quick-capture box writes a new idea.
- **Captures.** Research inbox atoms under `capture.inbox_dir` (`GET /v1/portal/inbox/captures`), filed or ignored through `POST /v1/captures/file`.

`GET /v1/portal/inbox/counts` feeds the header badge, which refreshes live from vault events.

An item whose `source_kind` is `session` has **Open session**. That opens the session tab on its Items section (`#/session/{id}?section=items`).

## Sessions

The Sessions tab lists recordings (`GET /v1/sessions`): search, date range, speaker facets, and a needs-speakers filter. A muted session shows a **muted** badge (`muted` on the row); the session tab's menu has **Mute session** / **Unmute session**. The header badge is the unfiltered needs-speakers count. Opening a row shows the session tab: a range-capable player (signed audio URLs), the merged transcript, the analysis, open items, and the speakers rail (enroll, relabel, ignore, reidentify, reprocess). Right-click a speaker facet to open that person in the gallery.

Audio: `/v1/sessions/{id}/audio/{index}` streams each recording file with HTTP Range (FLAC, WAV, Ogg/Opus, WebM, MP3, M4A; files without an extension are sniffed). Chunked recordings play as one timeline: each file's global offset comes from `session_state.file_offsets`, filled at transcribe time, or on first use by reading the FLAC STREAMINFO / WAV header from S3. When a header can't be read, the offset is estimated from segment times and the player shows `≈ timing`. Backfill old sessions with `pawn-server portal repair-file-offsets --all` (add `--force` to re-probe). Signed audio links expire after 6 h. An expired link gets `403`, not `401`, so it never counts toward the auth-fail auto-ban, and the player re-signs it and resumes where it was.

## Day

The Day tab is the planner (`GET /v1/planner/day` and `GET /v1/planner/range`). Day and week share one time grid. Drag moves or resizes an event; a linked session is a badge on the event, not a second block. The editor saves title, time, attendees, focus, the linked session and notes. **Plan my day** opens a side chat for that date (`origin.kind = day`). The agenda's **Checks** list (`components/DayChecklist.vue`) shows that day's checks and, on today, carried-over ones; see [PLANNER.md](PLANNER.md). A vault note with `pawn: event` shows **Open in Day** in the file tab. The Obsidian Day tab is the legacy surface; see [PLANNER.md](PLANNER.md).

## Speakers

The Speakers tab is one gallery (`?id=` selects a person). The list searches name, alias and id, and can include inactive people. The detail renames, edits aliases and notes, plays an enrollment from the session audio, removes a voiceprint, merges into another person, and deactivates. **People note** opens `People/{id}.md` or creates it (`POST /v1/speakers/{id}/people`). A rename can queue reidentify for the sessions that still use the previous name. See [SPEAKERS.md](SPEAKERS.md).

## Pulses

The Pulses tab (`#/pulses?id=`, **More → Pulses**, `g u`; `panels/PulsesPanel.vue`) is the overview of pulses ([BROWSE.md](BROWSE.md#pulses-in-chat)): status (waiting, active, paused, rejected), schedule, condition, last run and alert, open alert count, and its chat. The detail approves or rejects (through the pulse's open Inbox item, which closes), pauses, resumes, runs now (at the next tick of the pulse loop), deletes, shows the recipe (origins, access, fields, version approved or not), the event history with **Undo** on changes, and its **feed** (`components/blocks/PulseBlock.vue`): counters that filter (entries, unread, new in the last run, alerted, saved, gone), run charts, and the entries as a sortable, filterable table (per-column filters, column picker, multi-select, NEW / Δ / ALERT / GONE badges, sparklines of tracked numbers) or as cards. Links open the link preview (Read with Pawn) and mark the entry read; row actions discuss in chat, save, mark read. **Save view** keeps sort, columns and view as the pulse's display spec. Below it, **Subscribers** (other chats and boards, alert or digest, Pawn reacts) and a folded **Configuration & history**. **Change…** does not open a form: it opens the pulse's chat with a draft, where Pawn applies the change. API: `pawn_server/core/pulses_api.py` under `/v1/portal/pulses` (`GET`, `GET /{id}`, `POST /{id}/pause|resume|run|approve|reject`, `DELETE /{id}`, `POST /events/{id}/undo`, `POST /{id}/chat`, `GET /{id}/entries`, `POST /{id}/entries/mark`, `GET /{id}/series`, `PATCH /{id}/display`, `GET|POST /{id}/subscriptions`, `DELETE /subscriptions/{id}`).

Blocks (`components/blocks/`: `DataTable`, `EntryCard`, `MiniChart`, `Sparkline`, `StatTile`, `PulseBlock`, `BlockView`; helpers in `lib/blocks.ts` and `lib/pulseDisplay.ts`) are reusable: `MarkdownView` renders ` ```pawn-block ` JSON fences (`pulse`, `table`, `chart`, `stat`) as live blocks in answers.

In a chat, pulse cards (`components/PulseCard.vue`) render from `context.pulse` (a card the pulse posted between turns) and `context.pulse_events` (changes the agent made in the turn, also sent as the SSE `pulses` event). Cards read the pulse's live state from `stores/pulses.ts`, so an old card offers only what makes sense now. A chat with pulses (`pulse_count` on `GET /chats/{id}`, counting subscriptions too) shows the pulse dock (`components/PulseDock.vue`) and polls `GET /v1/portal/chats/{id}/messages?after_seq=` every 30 s while visible and idle. Inbox pulse items have **Open chat** and **Open in Pulses**.

## Brainmap

A brainmap is a visualization type: a dark-cork board where cards are pinned up and red string shows how they connect. It always uses the cyberpunk look, whatever skin is set. Open it from **More → Brainmap** (`g b`), or with **Show on brainmap** on any Inbox item, which flies to that card. Each board is one tab (`#/brainmap/{board}?focus={node}`). The first board, `items`, pins up open Items and the emergence web around them:
- the threads, questions, decisions, commitments, predictions and hunches that an Item's observation feeds
- the people involved
- the session tape the Item came from

Every gesture is a verdict that Pawn learns from (`em_labels`, surface `brainmap`):

| Gesture | Effect |
|---|---|
| Drag a card | Pins it where you put it. Double-click lets it drift again. Positions and the viewport are saved per board on the server. |
| Drag a card's push-pin onto another card | Ties a string. Item ↔ subject links the observation (you pick the role: supports, against, mentions, updates, resolves). Subject ↔ thread files the subject under the thread. Item ↔ item starts a lasso. |
| Click a string | Shows what it means and who tied it. **Cut** removes it, and routing will not tie that pair again. With scissors (`X`) one click cuts. |
| Ghost string (dashed cyan) | Pawn's suggestion (nearest subject by embedding). ✓ ties it, ✂ snips it. |
| Queue (`Q`) | Walks every ghost string and proposed card: `Y` ties or accepts, `N` snips or burns, `→` skips. |
| Shift-drag on bare cork | Lasso: tie the cards into a new thread, or file them under an existing one. |
| Card verbs | Items keep their triage verbs. Proposed threads and hunches get **Accept** / **Burn**. Threads can **pull the thread**, which spills evidence that is not on the board as scraps. |

Clicking a card opens its dossier. It shows the text, quote, owner and due date, assumption health, the subject's state, an evidence timeline and its history. **Jump** opens the session and plays from that second. `G` focuses the selected card's web (1 or 2 hops), `F` fits the board and `/` searches.

The code is in two parts:
- **Engine** (`portal/src/lib/brainmap/`, with tests): force layout, string geometry, graph helpers and tie rules. The board registry in `boards.ts` maps a board id to its legend and tie rules.
- **UI** (`portal/src/components/brainmap/`): the board, cards, strings, dossier and queue.

API, under `/v1/portal/brainmaps/{board}`:
- `GET` returns the graph (`statuses`, `kinds`, `focus`, `limit`; on `items` also `show_filed`)
- `GET …/spill/{subject_id}`
- `POST …/strings` `{from, to, role}`
- `DELETE …/strings/{edge_id}`
- `POST …/suggestions/{id}` `{verdict: confirm|snip}`
- `POST …/lasso` `{title | into, node_ids}`
- `GET`/`PUT …/layout`

Card verbs reuse `/v1/items/{id}/action` and `/v1/emergence/subjects/{id}/status|council`. The status call sends `surface: "brainmap"`, so accept and burn are labelled as board verdicts. Layout lives in `portal_boards` (migration `0033`). When `emergence.enabled` is off, the board still shows Items, goal threads, people and tapes, but strings are read-only.

### Boards

You can make your own boards, like chats. They live in the chat sidebar's **Boards** section (the `+` makes one) and can be pinned, tagged, filed in a folder (they then show inside it), archived and deleted. A board is *seed + pins − hidden*: links, parents and subjects stay in the emergence tables, and the board only stores what is on it, note cards, layout and its chat (`portal_boards`, migration `0034`).

| Kind | What is on it |
|---|---|
| **Blank** (`manual`) | Only what you pin, plus one hop of what those cards feed |
| **Lens** (`lens`) | A saved query (`spec`: `q`, `people`, `subject_ids`, `subject_kinds`, `item_kinds`, `sources`, `threads`, `days`, `include_muted`), re-run on every load. Muted sessions, items and subjects stay out unless `include_muted` is on (New board dialog, or the **Muted hidden / shown** button on the board) |
| **Question** (`question`) | An `em_subjects` question the night shift works on (below) |

Other ways to start one:
- **Lasso** → *spin them off into a new board*, or *select them for the chat*.
- **Dossier** → *Pin to a board…*, *Open as board* (a lens on that subject and its children), *Investigate overnight* (a question board on it).
- **Search on a board** → More → *Board from search results*.
- **Chat header** → *Board from this chat*: the chat becomes the board's chat and its first turn asks Pawn to propose the cards it is about.

**Sending cards to a board.** On any board (the Items board too), `P`, the card's **Send to a board** verb, the dossier's *Pin to a board…* or the selection bar opens one picker. By default it brings the card's strings along: the subjects, people and tapes it is tied to (`webFor` in `lib/brainmap/graph.ts`), never its sibling items. A quicker way is to drag a card: a tray of boards (pinned first, then most recent, plus *New board…*) appears at the bottom, and so do the sidebar's board rows. Drop the card on one and it springs back while it, or the whole selection if it is selected, goes there with its strings. From the Inbox, the **Send to a board** button on an item (click it, or drag it onto a sidebar board), the context menu, and **To board** on a multi-selection do the same. An item lists the boards it is on.

**Filed items.** An open item pinned to a live (not archived) user board is *filed*: it leaves the Items board, and so do the people, tapes and subjects that only it tied to. Filter → *Items sent to boards (N)* (`?show_filed=true`) shows them again with a **FILED** stamp. Flying to a filed item (`focus`) still shows it. Take it off that board, or archive the board, and it is back on Items. Nothing is stored for this: it comes from the boards' `pins` (`boards.filed_item_ids`).

On a user board, **Take off the board** hides a card, and note cards can be tied to any card (a string to a note only says what it is about; it needs no emergence).

**Board chat.** A user board docks its chat on the right (`C` toggles it; the width is remembered). Click or shift-click cards to select them: the selection strip shows what the next message asks about. Every turn, not only the first, carries a snapshot of the board (selected cards first, then the rest by degree, capped at about 8,000 characters) and runs with the `board` skill under `BoardProfile`. Pawn never changes the board: `board_propose` writes ghost **strings**, **note cards**, **groups** (a new thread over some cards) and **pins**, which appear dashed on the board and in the queue. Accepting goes through the same tie / lasso / pin code as a gesture, so it becomes a training label with surface `board_chat`; burning a string is a `link` reject. The answer lists how many ghosts it left (`context.board_proposals`). `board_read --node ID` gives the model one card's evidence.

**Question boards** (needs `emergence.enabled`). Making one creates (or reuses) a question subject with `fields.board`, and writes its `Pawn/Questions/` note. Meetings that touch it reach it through routing and the directed pass, which always offers board questions (`emergence.board_directed_slots`). Each night the `boards` job looks back `board_backfill_days` for evidence, judges the nearest `board_max_candidates` observations in one call and links the relevant ones (strings you cut are never re-made), dreams among the board's own evidence (hunches hang off the question), posts **While you slept** into the board chat, and raises a `board_update` provocation when the board moved. Cards and strings added since you last looked carry a gold **NEW** stamp; the banner shows them and **Mark seen** clears them (`seen_at`).

API, under `/v1/portal/boards`:
- `GET` (`?archived=`) lists boards, `items` first
- `POST` `{title, kind, spec?, nodes?, folder_id?, tags?, chat_id?, question?, subject_id?}`
- `GET`/`PATCH`/`DELETE …/{board}`
- `POST …/{board}/pins` and `…/remove` `{node_ids}`
- `POST …/{board}/seen`
- `POST …/{board}/chat` (the board chat, created on first use)
- `GET …/{board}/proposals`, `POST …/{board}/proposals/{id}` `{verdict: accept|reject}`

The graph (`GET /v1/portal/brainmaps/{board}`) of a user board adds `meta` (title, kind, chat, subject, `seen_at`) and `proposals`. Ghost strings are suggestions with `prop:` ids (the suggestion route accepts them), ghost cards are nodes with `meta.proposal_id`, and note cards are `note:{id}`. The board's animation loop stops while its tab is hidden or the window is in the background.

## Settings

The Settings tab edits an allowlisted subset of config without touching `pawnai.yaml` and, for most fields, without a restart. The fields and their groups are defined in `pawn_server/core/settings_registry.py`.

- **Override file.** Changes are written atomically to `{state_dir}/settings.override.yaml` (next to `{state_dir}/background_model`). `load_config` merges it on top of everything else, so CliTool subprocesses see the same values.
- **Precedence.** With an auto-discovered `pawnai.yaml`: overrides > env vars > YAML > defaults. With an explicit config path (`--config` or `PAWN_AGENT_CONFIG`): overrides > YAML > env vars > defaults.
- **API.** `GET /v1/portal/settings` returns fields with their value, source (`override`, `env`, `yaml` or `default`), YAML value and the next three fire times for cron fields. Secrets are only reported as set or not set. `PATCH` validates against a candidate config (422 per field), writes the file, applies live fields in place and lists fields that need a restart. `DELETE /v1/portal/settings/{path}` removes one override. `GET /v1/portal/settings/status` reports the version, DB and Alembic state, queue stats, the loaded config file and the state dir.
- **`agent.default`** goes through the same path as the `/model` chat command, so both stay in sync.
- **Emergence group.** The main `emergence:` knobs: the enable flag, the per-window model, observation types, triage and quote thresholds, windows, few-shot and ranker, the directed pass, the night cron, jobs and budget, provocations per morning and hunches per night. `emergence.enabled` and `emergence.night_cron` need a restart. The night cron uses `coworker.timezone`.
- **Search.** The box at the top of the nav, or `/`, searches every group by label, path, help text and choices. Results from all groups show in one list, and the nav shows a match count per group. A result's group chip, or Enter when only one field matches, opens the field in its group.
- **Diagnostics → Scheduler activity** (`GET /v1/portal/settings/scheduler`, `pawn_server/core/diagnostics.py`): heartbeats of the scheduler and coworker loops, the built-in crons (briefing, weekly review, emergence night shift) with next fires and last result, durable schedules, pending proposals, recent fires, recent background `agent_runs` and the `agent_scheduler:` config. It refreshes every 15 s while shown. Heartbeats come from `pawn_agent/core/worker_status.py` and cover this process only. A worker started with `--scheduler-only` shows as "not in this process", but its fires and runs still appear because they come from the DB.
- **Diagnostics → Configuration** (`GET /v1/portal/settings/config`): the running `AgentConfig` flattened to path = value and filterable. Keys that look like credentials, and passwords inside URLs, are masked. Paths saved as portal overrides are badged, and editable paths link to their field.

## Importing existing chats

Conversations that predate the portal (Obsidian plugin chats, Matrix rooms, the OpenAI-compatible API) live only in sallm. Import them once with:

```bash
pawn-server portal import --dry-run        # list what would be imported
pawn-server portal import                  # chat: and matrix: sessions → folder "Imported"
pawn-server portal import -p matrix: --folder Matrix --tag matrix
pawn-server portal import --all --limit 20 # every session with chat turns, 20 most recent
```

- Each imported chat keeps its sallm session id as its conversation key, so replying from the portal continues the same memory.
- Only user and assistant chat turns are mirrored. Tool calls, tool results and ingest rows stay in sallm.
- The vault context that plugin chat injected into user prompts is split off. The message shows as typed, and the context is kept in the message's `context` (`prompt_context`, `active_note`).
- By default only `chat:` and `matrix:` keys are imported. `note:` tasks, `voice:`, `coworker:` and diarization-session keys are automation; include them with `--prefix` or `--all`.
- Sessions already in the portal are skipped, so the command is safe to re-run. `--folder ''` imports without a folder.

The logic lives in `pawn_server/core/portal_import.py`.

## Config

```yaml
api:
  portal_dir: portal/dist          # built SPA served at /portal
portal:
  scratch_dir: "{agent_root}/Scratch"
  recent_limit: 50
  default_chat_sort: updated
  index_interval_seconds: 300      # 0 disables the reconcile loop
  index_images: true
  index_max_bytes: 25000000
  auto_name: true
  auto_name_every: 6
  link_preview:
    enabled: true
    timeout_s: 8
    allow_private: false           # true: also preview LAN addresses
```

## Assistants

The Assistants tab manages the voice assistants (Linux laptop, Android phone): presence, the active voice conversation, recent commands, phone-approved access requests, a test command, register (token shown once), rename and revoke, plus the shared wake-word clips and models. Voice turns are mirrored as chats in the `Voice` folder. API `GET /v1/portal/assistants` plus `/v1/devices/*` and `/v1/assistants/wake/*`. See [ASSISTANTS.md](ASSISTANTS.md).

## Tests

- Backend: `tests/test_portal_api.py`, `tests/test_portal_inbox.py`, `tests/test_portal_settings.py`, `tests/test_portal_import.py`, `tests/test_file_index.py`, `tests/test_sessions_api.py`, `tests/test_planner.py`, `tests/test_speakers_api.py`, `tests/test_assistants.py`, `tests/test_brainmap.py`, `tests/test_portal_pulses.py`.
- Frontend: `make portal` (type check and build) and `make portal-test` (includes the brainmap engine tests in `portal/src/lib/brainmap/*.test.ts` and the mock board in `portal/src/api/mockBrainmap.test.ts`).
