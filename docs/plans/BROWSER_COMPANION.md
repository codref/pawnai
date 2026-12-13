# Plan: Pawn browser extension → "Pawn Companion"

Status: all phases shipped: 1 (0.4.0), 2 (0.5.0), 3–4 (0.5.1); see
[../BROWSER_COMPANION.md](../BROWSER_COMPANION.md).

## Context

`browser-extension/pawn/` ("Pawn Capture", v0.3.x) was built for the Obsidian era: a side panel
with a Capture tab (ordered snippet tray → vault note under `Pawn/Captures/`) and a Chat tab
(`/v1/pawn/chat`, its own conversation picker, model picker, chips), plus Teams overlay badges
and an Outlook→planner scrape. Pawn's real home is now the portal (chats, Library, annotations,
Inbox, Day), so the extension duplicates the chat badly and can't reach what matters.

Goal: an extension that **sends things to Pawn** from any page with minimal friction, and that
**remembers where you've been** so Pawn can find it later.

Decisions (from the Q&A):
- Notes on a passage are **portal web annotations** (target `web`, URL), re-painted on revisit.
- History: **every visit's metadata + readable text of pages you dwell on**, indexed for search.
- **Ask Pawn** opens a portal chat seeded with the selection + page; no chat in the extension.
- Keep **Lend browser (connectors)** and **region/screenshot clip**. Drop Teams overlays,
  Outlook→planner scrape, the Chat tab, the capture tray / target picker.
- UI follows the portal **cyberpunk skin** tokens.

## Target shape

Three surfaces, one background:

1. **Selection popover (in page, first-class).** Select text → a small neon bar appears near
   the selection (Shadow DOM, so page CSS can't touch it). Actions, keyboard-first:
   - **Note** (default; `N` or just start typing → `Enter` saves): highlight + note →
     `portal_annotations` (`target_kind: web`). Color dots, `#tags` parsed from the note.
   - **Task** (`T`): text (selection or typed) → Day check, chips Today / Tomorrow / pick date.
   - **Ask** (`A`): creates a portal chat (`origin.kind: web`, ref URL, selection as quote),
     opens/focuses the portal tab on `#/chat/{id}` with the composer prefilled.
   - **Library** (`L`): save the page to the Library with the selection as highlight quote.
   - **Clip** (`C`): region on frozen screenshot → image note (same Note flow, image attached).
   Same actions on the context menu and as commands (`chrome.commands`, e.g. `Alt+Shift+N`).
   Popover is suppressible per site and globally (setting), never inside inputs/editors.
2. **Highlights on revisit.** Content script asks the background for annotations of the
   canonical URL and paints them with the CSS Custom Highlight API (same approach as the
   portal; no DOM wrapping); hover/click shows the note with Edit / Delete / Open in portal.
3. **Side panel "Rail"** (replaces Capture/Chat tabs), three sections:
   - **This page**: in Library? (Save / Open), its notes list, visit count / first seen,
     "Ask about this page".
   - **Drops**: recent notes / tasks / clips across sites, newest first, jump to page.
   - **Trail**: search your history ("that pricing page from March about vector DBs"):
     hybrid title/URL/domain + semantic over dwelled-page text, filters by date & domain.
   - Footer: server status dot, **Recording** switch (pause history), Lend browser switch,
     Settings (server URL, token, portal URL, dwell threshold, denylist, popover on/off).
4. **Background**: visit recorder, API client with offline queue, context menus/commands,
   region clip, `PawnDevice` connectors (unchanged).

## Backend changes

### 1. Web annotations
- `pawn_server/core/portal_api.py`: add `"web"` to `TARGET_KINDS`; `target_ref` = canonical URL
  (`reader.canonical_url`). Store `{title, url}` in `anchor.page` (no schema change), or add a
  nullable `meta` JSON column if cleaner (migration 0055 covers it).
- Portal: annotations with `target_kind: web` show in search, and a **Web notes** view/filter
  (Inbox chip or Library inspector "Notes from the page"); click opens the link preview/reader
  with highlights painted where the reader text still matches (re-anchoring already tolerates
  this, orphaned otherwise).
- Image clip: `POST /v1/web/clip` stores the image with the existing capture asset writer in
  `pawn_server/core/captures.py` (`Pawn/Captures/assets/{id}.png`) and returns an annotation
  whose `body_md` embeds it.

### 2. Tasks
- Extend `create_check` (`pawn_agent/core/coworker/checks.py`) and `PlannerCheckRequest` with an
  optional `source: {url, title, quote}` kept in the item payload; Day/Inbox render it as a link.

### 3. Ask
- Reuse `POST /v1/portal/chats` with `origin: {kind: "web", ref: url, quote, page_text?}`.
- `_web_origin` (`portal_api.py:1079`): when the origin carries `page_text`/`html` from the
  extension, use it (via `reader.extract_article`) instead of `link_preview.read_page`, so
  logged-in/intranet pages work. Same for Library save below.
- Portal: honour a `?draft=` (or stored `origin.quote`) to prefill the composer.

### 4. Library from the browser
- `SaveRequest` (`pawn_server/core/library_api.py:30`): optional `html` (cap ~2 MB). When set,
  build the read result with `reader.extract_article(html, url)` and skip `read_page`; then the
  existing `library.save` / enrich / narrate path. `GET /v1/portal/library/lookup?url=` already
  answers "is this page saved".

### 5. History ("Trail") — new
- Migration `0055_web_trail.py`:
  - `web_pages(id, url_canonical UNIQUE, url, title, domain, first_seen, last_seen,
    visit_count, dwell_total_s, text_hash, text_chars, indexed_at, library_id NULL)`
  - `web_visits(id, page_id, visited_at, left_at, dwell_s, referrer, transition, device)`
  - (`portal_annotations.meta` if chosen above.)
- `pawn_server/core/web_trail.py` (logic) + `pawn_server/core/web_api.py` (router `/v1/web/*`):
  - `POST /v1/web/visits` — batch of visits (idempotent by client visit id).
  - `POST /v1/web/pages/text` — `{url, title, html|text}` for a dwelled page; extract with
    `reader.extract_article`, skip when `text_hash` unchanged, store a capped excerpt and index
    via `pawn_core/knowledge_index.index_text(source_kind="web_page", source_ref=page_id)`.
  - `GET /v1/web/search?q=&from=&to=&domain=` — trigram/ILIKE on title/url/domain merged with
    `knowledge_index.search_chunks(kind="web_page")`, grouped per page with best snippet.
  - `GET /v1/web/page?url=` — the Rail's "This page" (visits, notes, library item).
  - `DELETE /v1/web/pages/{id}`, `POST /v1/web/forget` (domain / time range).
- Config `web_trail:` on `AgentConfig`: `enabled`, `dwell_text_s` (20), `retention_days`
  (0 = forever), `denylist` (domains/globs; banking, mail, auth hosts by default),
  `max_text_chars`. Also exposed in Settings registry (`settings_registry.py`).
- Agent: CliTool `web_history_search` (+ `web_page_show`) in `pawn_agent/tools/cli/`,
  registered in `sallm_tools.py`, added to the `converse` and `library` skills, so "what was that
  page I read about X last month" works in any chat.
- Portal: a **Trail** tool tab (timeline by day, search, forget) — can be a later phase.
- Privacy in the client: never record incognito, `chrome://`/`about:`, the Pawn server/portal
  itself, or denylisted hosts; the server re-checks the denylist.

## Extension rewrite

- Rename to **Pawn Companion** (manifest name/description, gecko id unchanged to keep installs).
- ~~esbuild step~~ Done instead without a bundler: `scripts/sync-anchoring.mjs` generates
  `content/anchoring.js` from `portal/src/lib/anchoring.ts` (Node's type stripping), and
  `make browser-extension` fails when the copy is stale. Highlight painting mirrors
  `portal/src/lib/highlights.ts`.
- Layout:
  - As built in phase 1: `background.js` (named `OPS` for the API, clip, menus, commands;
    `importScripts("connectors/device.js")` in Chrome), `content/companion.js` (bar, editor,
    note card, highlights, Shadow DOM), `content/region.js`, `rail.html/js/css`
    (This page / Recent / Settings; "Drops" is taken by the portal's quick drops).
  - Phase 3 adds a visit recorder (tab activity → visits; asks the content script for
    `document.documentElement.outerHTML` once dwell ≥ threshold) and an offline queue.
  - `theme.css` — shared tokens copied from the portal cyberpunk skin
    (`portal/src/styles.css` `body.pawn-skin-cyberpunk*`: `--pawn-neon #5ce1ff`,
    `--pawn-hot #ff4d9a`, `--pawn-bg #070b10`, borders `rgba(92,225,255,.28)`, glow
    `0 0 6px currentColor`, `--pawn-mono`), dark default, light variant via
    `prefers-color-scheme`. Cyan is a rule/outline, not a fill; hot pink marks state.
- Delete: Chat tab code in `sidepanel.js/html/css`, Teams adapter + overlays
  (`content/adapters/teams.js`, `content/overlays.js`, `overlay.css`, anchors cache and
  `pawn-anchors-*` / `pawn-teams-*` messages), Outlook scrape (`scrapeOutlookEvent`,
  `pawn-scrape-outlook`), capture target picker/tray, Obsidian links.
- Server endpoints that only served the removed UI stay (Thunderbird and the portal still use
  `/v1/captures`); `/v1/captures/anchors` + overlay registration can be marked deprecated.

## Docs
- Rewrite `docs/BROWSER_CAPTURE.md` → `docs/BROWSER_COMPANION.md` (keep a stub pointing to it),
  update `browser-extension/pawn/README.md`, `docs/CONNECTORS.md` references, `docs/PORTAL.md`
  (web annotations, Trail), `docs/LIBRARY.md` (save from browser with page HTML), and the
  browser-extension bullet in `AGENTS.md`.

## Phases (each shippable)
1. ✅ **Shell + Note**: theme, popover with Note, `web` annotations, highlights on
   revisit, Rail "This page" + "Drops"; remove Chat/Teams/Outlook/tray. Connectors + Clip kept.
2. ✅ **Task / Ask / Library** quick actions (+ `html`/`page_text` passthrough server-side):
   `create_check(source=)`, `link_preview.read_supplied`, `_web_origin_stored`, `SaveRequest.html`,
   portal `?draft=` + quote prefill, `WebSourceLink` on Day/Inbox.
3. ✅ **Trail**: migration 0055, recorder (`trail.js`), text ingest + indexing, search API, Rail Trail, CliTools `web_history_search` / `web_page_show`.
4. **Portal**: ✅ Web notes view (`WebNotesPanel.vue`, highlights painted in the reader), ✅ Trail tab (`TrailPanel.vue`), ✅ Settings group **Browser history**.

## Verification
- Python: new `tests/test_web_trail.py` (visit batching/idempotency, denylist, text hash skip,
  search merge, forget), extend `tests/test_portal_api.py` (web annotations),
  `tests/test_library.py` (save with `html`), `tests/test_planner.py` (check `source`),
  CliTool test in `tests/test_sallm_cli_tools.py`. Run `pytest --no-cov` on those, then full.
- Portal: `make portal-test` (anchoring shared with the extension), `make portal`.
- Extension: `make browser-extension` / `-dist`; load unpacked in Chrome and Firefox against a
  local `pawn-server serve`: select text on a public page → Note → reload page, highlight
  returns; Task appears on Day; Ask opens the portal chat with the quote; Library save on a
  logged-in page uses page HTML; browse a few pages >20 s, then search them from the Rail and
  from a portal chat ("what was the page about …"); pause Recording and confirm nothing is
  sent; Lend browser still registers and runs an Outlook connector command; region Clip
  creates an image note.
