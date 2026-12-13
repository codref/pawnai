# Pawn Companion (browser extension)

`browser-extension/pawn/` is a Chrome / Edge / Firefox MV3 extension that sends
things from the page you are on to Pawn. It replaced the Obsidian-era "Pawn
Capture" panel (snippet tray + chat): chats now live in the portal, so the
extension does the quick parts only.

The refactor plan, including what comes next (Task / Ask / Library quick
actions on a selection, and a searchable browsing history called *Trail*), is
in [plans/BROWSER_COMPANION.md](plans/BROWSER_COMPANION.md).

## What it does

**Notes on a passage (first-class).** Select text on any http(s) page and a
small bar appears beside the selection:

| Key | Action |
|-----|--------|
| `N` | Note: the passage is highlighted and a note editor opens. `Enter` saves, `Shift+Enter` breaks a line, `Esc` cancels. `#tags` typed in the note become tags. Pick one of five highlight colours. |
| `C` | Clip: drag a region on a frozen screenshot; the editor opens with the image. |
| `Esc` | Hide the bar. |

The same actions are on the context menu (*Pawn: note on selection*, *Pawn:
clip a region*) and on keyboard commands (`Alt+Shift+N`, `Alt+Shift+C`,
changeable in `chrome://extensions/shortcuts`). With nothing selected, Note
writes a note on the page itself.

**Highlights come back.** When you open a page that has notes, they are
painted again with the CSS Custom Highlight API (the page's DOM is never
changed). Click a highlight to read the note, edit it or delete it. A passage
that is no longer on the page is listed in the rail as *not found*; the note
is kept.

**The rail** (toolbar button → Chrome side panel / Firefox sidebar):

- **This page**: title, Note / Clip / Library buttons, this page's notes (click
  one to scroll to it). *Library* saves the page to the Pawn Library (the
  server's browser reads it); once saved it shows *In library ✓* and opens the
  portal Library.
- **Recent**: notes from every page, newest first, with search. Click one to
  open its page (or switch to the tab that has it) and jump to the passage.
- **Settings** (⚙): server URL, API token, portal URL (default
  `{server}/portal/`), whether the bar shows on selection, a per-site switch to
  keep it quiet, and **Lend this browser to Pawn** (Chrome only, see below).

The UI follows the portal's cyberpunk skin (cyan rules, hot-pink state, mono
labels); it goes light with the system theme.

## Where notes live

A web note is a portal annotation (`portal_annotations`) with
`target_kind: web` and `target_ref` = the page's canonical URL
(`pawn_server/core/reader.canonical_url`: no fragment, no `utm_*`-style
parameters, the page's own `<link rel=canonical>` when on the same host). Its
`anchor` is the portal's text-quote selector `{exact, prefix, suffix, start,
end}` measured on `document.body.textContent`, plus `page: {url, title}`.
So web notes show in portal search next to annotations on chats and files;
opening one in the portal opens the page in the link preview.

Clip images are stored under `Pawn/Captures/assets/web-{id}.png` and embedded
at the top of the note body (`![[…]]`).

The extension re-anchors with the portal's own code: `content/anchoring.js` is
generated from `portal/src/lib/anchoring.ts` by `scripts/sync-anchoring.mjs`
(Node ≥ 22.13 strips the types). `make browser-extension` fails when the copy
is stale; run `make -C browser-extension/pawn anchoring` after changing the
portal file. Never edit the generated file.

## Lend this browser (connectors)

The rail's *Lend this browser to Pawn* switch registers the browser as a Pawn
device so Pawn can read your Outlook calendar and ask Microsoft 365 Copilot in
your own signed-in session. The page scripts (`connectors/*.main.js`) are
manifest content scripts in the MAIN world at `document_start`, and
`connectors/device.js` runs in the service worker. Chrome / Edge only. See
[CONNECTORS.md](CONNECTORS.md). Settings → **Activity** in the rail lists what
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
without a version bump still shows. The rail's settings line says when the
server has a newer build. Installs live in `{state_dir}/extension/installs.json`;
logic in `pawn_server/core/extension_dist.py` (its `_TOP_FILES` must list the
rail's top-level files), routes in `extension_api.py` (`/v1/portal/extension*`),
tests `tests/test_extension_dist.py`.

## HTTP API

Bearer token (`api.token`). Routes in `pawn_server/core/web_api.py`, logic in
`pawn_server/core/web_notes.py`.

| Method | Path | Role |
|--------|------|------|
| GET | `/v1/web/page?url=` | `{url, notes, library}` for the rail |
| GET | `/v1/web/notes?url=` | Notes on one page (oldest first) |
| GET | `/v1/web/notes?q=&limit=` | Recent notes everywhere (newest first; `q` matches note, quote, title, URL, tags) |
| POST | `/v1/web/notes` | `{url, title, anchor?, body_md?, color?, tags?, image?: {data_base64, media_type}}`; needs a passage, an image or text |
| PATCH | `/v1/web/notes/{id}` | `{body_md?, tags?, color?}` |
| DELETE | `/v1/web/notes/{id}` | 204 |

The extension also uses `POST /v1/portal/library` (Library save). Content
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

## Removed in 0.4

The Chat tab (use the portal), the capture tray with its targets (New page,
Research, session Annotations, Planner event, other notes: the
`/v1/captures` API stays for the Thunderbird add-on, see
[BROWSER_CAPTURE.md](BROWSER_CAPTURE.md)), the Teams overlay badges
(`/v1/captures/anchors` has no client left) and the Outlook "Add to planner"
scrape (the Outlook connector's calendar mirror replaces it).

## Tests

`tests/test_web_notes.py` (API round trip, canonical URLs, tags, image clips).
Manual checklist: select text → `N` → type → `Enter`; reload: the highlight
returns; click it → edit, delete; select nothing → Note writes a page note;
`C` → drag → the image note saves; the rail's Recent opens the page and
scrolls to the passage; the bar stays away on a site marked quiet and on the
portal itself.
