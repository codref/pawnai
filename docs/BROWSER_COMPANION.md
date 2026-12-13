# Pawn Companion (browser extension)

`browser-extension/pawn/` is a Chrome / Edge / Firefox MV3 extension that sends
things from the page you are on to Pawn. It replaced the Obsidian-era "Pawn
Capture" panel (snippet tray + chat): chats now live in the portal, so the
extension does the quick parts only.

The refactor plan (all four phases shipped) is in
[plans/BROWSER_COMPANION.md](plans/BROWSER_COMPANION.md).

## What it does

**Notes on a passage (first-class).** Select text on any http(s) page and a
small bar appears beside the selection:

| Key | Action |
|-----|--------|
| `N` | Note: the passage is highlighted and a note editor opens. `Enter` saves, `Shift+Enter` breaks a line, `Esc` cancels. `#tags` typed in the note become tags. Pick one of five highlight colours. |
| `T` | Task: a Day check. Type what to check (empty: the passage itself), pick **Today**, **Tomorrow** or a date, `Enter`. The check keeps the page (`payload.source = {url, title, quote}`) and shows it as a link on Day and in the Inbox. |
| `A` | Ask: a portal chat about the passage (`origin: {kind: "web", ref: url, quote, html}`), optionally with your question. The portal tab is focused (or opened) on `#/chat/{id}`; the composer holds your question (`?draft=`) or the passage as a blockquote. The page's rendered HTML grounds the first turn, so logged-in and intranet pages work. |
| `L` | Library: save the page to the Pawn Library with the passage as the highlight quote. The extension sends the rendered page HTML, so Pawn never has to fetch it. |
| `C` | Clip: drag a region on a frozen screenshot; the editor opens with the image. |
| `Esc` | Hide the bar. |

The same actions are on the context menu (*Pawn: note on selection*, *task
from selection*, *ask about this*, *save page to library*, *clip a region*) and
on keyboard commands (`Alt+Shift+N`, `Alt+Shift+T`, `Alt+Shift+A`,
`Alt+Shift+C`; Library has no default key because Chrome allows four,
assign one in `chrome://extensions/shortcuts`). With nothing selected, Note
writes a note on the page itself, Task asks for text, and Ask is about the
whole page.

Page HTML is sent up to 2 MB (`document.documentElement.outerHTML`); a larger
page sends its visible text (`page_text`) instead.

**Highlights come back.** When you open a page that has notes, they are
painted again with the CSS Custom Highlight API (the page's DOM is never
changed). Click a highlight to read the note, edit it or delete it. A passage
that is no longer on the page is listed in the rail as *not found*; the note
is kept.

**The rail** (toolbar button → Chrome side panel / Firefox sidebar):

- **This page**: title, Note / Task / Ask / Library / Clip buttons, this page's
  notes (click one to scroll to it). *Library* saves the page to the Pawn
  Library from its rendered HTML; once saved it shows *In library ✓* and opens
  the portal Library.
- **Recent**: notes from every page, newest first, with search. Click one to
  open its page (or switch to the tab that has it) and jump to the passage.
- **Setup overlay** (⚙; opens by itself until an API token is set; Esc or ✕
  closes it). It covers the whole rail and has three tabs:
  - **Setup**: server URL, API token, portal URL (default `{server}/portal/`),
    whether the bar shows on selection, a per-site switch to keep it quiet,
    and **Lend this browser to Pawn** (Chrome only, see below).
  - **Activity**: the full-height activity log (`pawnLog`) with a text filter,
    a level filter (all / warn + error / errors), order, Copy and Clear.
  - **Metrics**: cards for the connection (timed round trip), the extension
    build vs the server's, lending (device state, last op), the Trail recorder
    (queue, last sync, dwell, denylist) and the last 24 h of activity, plus an
    hourly bar chart; refreshed every 10 s while open.

The UI follows the portal's cyberpunk skin (cyan rules, hot-pink state, mono
labels). The theme switch in the overlay header picks **Auto** (follow the
system), **Light** or **Dark**; ◐ in the rail header flips light/dark. The
choice is `pawnTheme` in `chrome.storage.local` (`theme.css` keys off
`<html data-theme>`). The in-page selection bar stays dark.

## Where notes live

A web note is a portal annotation (`portal_annotations`) with
`target_kind: web` and `target_ref` = the page's canonical URL
(`pawn_server/core/reader.canonical_url`: no fragment, no `utm_*`-style
parameters, the page's own `<link rel=canonical>` when on the same host). Its
`anchor` is the portal's text-quote selector `{exact, prefix, suffix, start,
end}` measured on `document.body.textContent`, plus `page: {url, title}`.
So web notes show in portal search next to annotations on chats and files;
opening one in the portal opens the page in the link preview. The portal's
**Web notes** tab (More → Web notes, `g n`) lists them all grouped by page, with
search, tag filters and edit / recolour / retag / delete; the portal reader
paints the notes on the article text.

Clip images are stored under `Pawn/Captures/assets/web-{id}.png` and embedded
at the top of the note body (`![[…]]`).

The extension re-anchors with the portal's own code: `content/anchoring.js` is
generated from `portal/src/lib/anchoring.ts` by `scripts/sync-anchoring.mjs`
(Node ≥ 22.13 strips the types). `make browser-extension` fails when the copy
is stale; run `make -C browser-extension/pawn anchoring` after changing the
portal file. Never edit the generated file.

## Trail

Trail is your browsing history, kept by Pawn so you (and the agent) can find a
page again: "that pricing page from March about vector DBs".

**What is recorded.** Every visit to an http(s) page: URL, title, when, the
page you came from, and how long the tab was in front (only while its window
is focused and you are not idle for 2 minutes). Once a visit passes
`web_trail.dwell_text_s` (20 s) in front, the page is asked once for its
rendered HTML; the server keeps the readable text (`reader.extract_article`,
capped at `max_text_chars`) on the page row and chunks it into
`knowledge_chunks` (`source_kind: web_page`, `source_ref: web:{page_id}`) for
search by meaning. Pages are keyed by canonical URL, like notes.

**Never recorded:** incognito / private tabs, non-http pages, the Pawn server
and portal, hosts on `web_trail.denylist` (banking, PayPal, mail, sign-in and
password managers by default; `*.example.com` covers the domain and its
subdomains, other entries are globs). The extension checks the list it gets
from `GET /v1/web/trail/config` and the server checks again. The rail footer's
**Recording** switch pauses one browser (it also drops visits not yet sent);
`web_trail.enabled: false` stops every browser.

**Sending.** `trail.js` (loaded by the background: `importScripts` in Chrome,
`background.scripts` in Firefox) keeps open visits in `storage.session` and
closed ones in a local queue; every minute it posts the queue plus snapshots
of the open visits to `POST /v1/web/visits` (idempotent by visit id, so a
longer snapshot only raises `dwell_s`). While the server is away the queue
waits (up to 2000 visits).

**Finding it.** The rail's **TRAIL** tab (next to Recent): the last 7 days by
day, one line per page, or search; ✕ deletes a page. *This page* shows
"N visits · first seen …" and **forget site**. In the portal: the **Trail**
tab (More → Trail, `g h`; see docs/PORTAL.md). In chat: the CliTools
`web_history_search` and `web_page_show` (skills `converse` and `library`).

**Forgetting.** Delete a page, forget a site, a day or the last hour (portal),
or set `web_trail.retention_days` (checked at most hourly when visits arrive).
A forgotten page loses its visits, its text and its chunks.

Config (`web_trail:`, also in portal Settings → **Browser history**):
`enabled`, `dwell_text_s`, `retention_days` (0 = forever), `denylist`,
`max_text_chars`, `index` (embed page text). Tables `web_pages`, `web_visits`
(migration 0055); logic `pawn_server/core/web_trail.py`.

## Lend this browser (connectors)

The rail's *Lend this browser to Pawn* switch registers the browser as a Pawn
device so Pawn can read your Outlook calendar and ask Microsoft 365 Copilot in
your own signed-in session. The page scripts (`connectors/*.main.js`) are
manifest content scripts in the MAIN world at `document_start`, and
`connectors/device.js` runs in the service worker. Chrome / Edge only. See
[CONNECTORS.md](CONNECTORS.md). ⚙ → **Activity** in the rail lists what
the extension did for Pawn (also in the portal's Browser extension page); see
[CONNECTORS.md](CONNECTORS.md#activity-log).

## Updates from the portal

Every install reports itself to the server every 30 s (`POST
/v1/extension/hello`: a random install id, version, a hash of its files,
browser, whether it lends the browser). Portal → Settings → Diagnostics →
**Browser extension** shows the build the server ships (`browser-extension/pawn`
in its checkout, override with `PAWN_EXTENSION_DIR`), downloads it as a zip
(Chrome/Edge or Firefox), lists each install as *latest* / *outdated* and
online or not, and **Reload** asks an install to call `chrome.runtime.reload()`
on its next report, after you unpacked the new files over its folder (or, when
it is loaded straight from the checkout, right away). "Latest" compares file
hashes (same rule in `extension_dist.files_hash` and `device.js`), so an edit
without a version bump still shows. The rail's Setup tab (and Metrics) say when the
server has a newer build. Installs live in `{state_dir}/extension/installs.json`;
logic in `pawn_server/core/extension_dist.py` (its `_TOP_FILES` must list the
rail's top-level files), routes in `extension_api.py` (`/v1/portal/extension*`),
tests `tests/test_extension_dist.py`.

## HTTP API

Bearer token (`api.token`). Routes in `pawn_server/core/web_api.py`, logic in
`pawn_server/core/web_notes.py`.

| Method | Path | Role |
|--------|------|------|
| GET | `/v1/web/page?url=` | `{url, notes, library, trail}` for the rail (`trail`: the page's visit count, first / last seen, or null) |
| GET | `/v1/web/notes?url=` | Notes on one page (oldest first) |
| GET | `/v1/web/notes?q=&limit=` | Recent notes everywhere (newest first; `q` matches note, quote, title, URL, tags) |
| POST | `/v1/web/notes` | `{url, title, anchor?, body_md?, color?, tags?, image?: {data_base64, media_type}}`; needs a passage, an image or text |
| PATCH | `/v1/web/notes/{id}` | `{body_md?, tags?, color?}` |
| DELETE | `/v1/web/notes/{id}` | 204 |
| GET | `/v1/web/trail/config` | `{enabled, dwell_text_s, denylist, retention_days}` for the recorder |
| POST | `/v1/web/visits` | `{visits: [{id, url, title, visited_at, left_at?, dwell_s, referrer?, transition?, device?}]}` (≤ 500) → `{stored, updated, skipped}`; 409 when recording is off |
| GET | `/v1/web/visits?from=&to=&domain=&q=&limit=` | Visits newest first, each with its page |
| POST | `/v1/web/pages/text` | `{url, title, html\|text}` → `{page_id, changed, chars}`; indexed in the background when changed; 403 on a denied host |
| GET | `/v1/web/search?q=&from=&to=&domain=&limit=` | Pages best first: every word in title / URL / text, merged with semantic hits on the text; `snippet`, `score` |
| GET | `/v1/web/pages/{id}` | One page with its text and recent visits |
| DELETE | `/v1/web/pages/{id}` | 204; visits, text and chunks go |
| POST | `/v1/web/forget` | `{domain?, from?, to?}` (at least one) → `{visits, pages}` |

The extension also uses:

| Method | Path | Op | Role |
|--------|------|----|------|
| POST | `/v1/planner/checks` | `taskCreate` | `{text, date: today\|tomorrow\|YYYY-MM-DD, source: {url, title, quote}}` → a Day check |
| POST | `/v1/portal/chats` | `ask` | `{title, origin: {kind: "web", ref, title, quote, html\|page_text}}`; the server reduces `html` to the article text (`origin.page_text`, never returned to clients) |
| POST | `/v1/portal/library` | `librarySave` | `{url, selection, html, title, origin: {kind: "browser"}}`; with `html` the page is extracted here (`reader.extract_article`) instead of read by Pawn's browser |

Content
scripts and the rail never call the server themselves: they ask the background
for a named operation (`OPS` in `background.js`), so the token stays there.

## Build and install

```bash
make browser-extension          # verify files, anchoring copy, JS syntax
make browser-extension-dist     # pawn-capture.zip (Chrome/Edge) + pawn-capture-firefox.zip
```

Chrome / Edge: Developer mode → **Load unpacked** → `browser-extension/pawn`
(or the unzipped `pawn-capture/`). Click the toolbar button to open the rail,
then set the server URL and token under ⚙. Tabs opened before the install get
the companion the first time you use Note / Clip from the rail.

Firefox (128+): `about:debugging` → **Load Temporary Add-on** → the
`manifest.json` inside the unzipped Firefox package (never the Chrome one).
Highlights need the CSS Custom Highlight API (Firefox 140+); older versions
still save notes.

The Firefox add-on id (`pawn-capture@pawnai.local`) and the zip names are kept
from Pawn Capture so existing installs update in place.

## Added in 0.5.1

Trail: the browsing history recorder, the rail's TRAIL tab and Recording
switch (new permission `idle`).

## Added in 0.5

Task, Ask and Library on the selection bar, the context menu, keyboard
commands and the rail.

## Removed in 0.4

The Chat tab (use the portal), the capture tray with its targets (New page,
Research, session Annotations, Planner event, other notes: the
`/v1/captures` API stays for the Thunderbird add-on, see
[BROWSER_CAPTURE.md](BROWSER_CAPTURE.md)), the Teams overlay badges
(`/v1/captures/anchors` has no client left) and the Outlook "Add to planner"
scrape (the Outlook connector's calendar mirror replaces it).

## Tests

`tests/test_web_notes.py` (API round trip, canonical URLs, tags, image clips),
`tests/test_planner.py::test_check_with_web_source`,
`tests/test_library.py::test_api_save_with_page_html`,
`tests/test_portal_api.py::test_side_chat_web_origin_uses_page_sent_by_the_browser`,
`tests/test_web_trail.py` (denylist, idempotent visits, page text once per change,
search and filters, semantic merge, forget, retention, off switch).
Manual checklist: select text → `N` → type → `Enter`; reload: the highlight
returns; click it → edit, delete; select nothing → Note writes a page note;
`C` → drag → the image note saves; `T` → Tomorrow → the check is on
tomorrow's Day with a link back; `A` → the portal chat opens with the passage
quoted and answers from the page (try a logged-in page); `L` on a logged-in
page saves the article; the rail's Recent opens the page and
scrolls to the passage; the bar stays away on a site marked quiet and on the
portal itself; browse a few pages for more than 20 s, then find one in the
rail's TRAIL by a word from its text and from a portal chat ("what was the page
about …"); switch Recording off and check nothing new appears.
