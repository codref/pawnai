# Pawn Companion (browser extension)

MV3 extension for Chrome, Edge and Firefox. Select text on any page and drop
a note on it (`N`), or clip a region (`C`); notes are highlighted again when you
come back. The toolbar button opens the rail: this page's notes, Library save,
recent notes everywhere, settings, and *Lend this browser to Pawn* for the
Outlook / Copilot connectors (Chrome only).

Full docs: [docs/BROWSER_COMPANION.md](../../docs/BROWSER_COMPANION.md).
Plan for the next phases: [docs/plans/BROWSER_COMPANION.md](../../docs/plans/BROWSER_COMPANION.md).

## Layout

| Path | Role |
|------|------|
| `background.js` | API client (named `OPS`; the token stays here), menus, commands, clips, side panel; loads `connectors/device.js` in Chrome |
| `content/companion.js` | Selection bar, note editor, note card, highlights (Shadow DOM) |
| `content/anchoring.js` | **Generated** from `portal/src/lib/anchoring.ts` — run `make anchoring`, never edit |
| `content/highlights.css` | `::highlight(pawn-web-*)` colours |
| `content/region.js` | Region picker on a frozen screenshot |
| `rail.html/.css/.js`, `theme.css` | The rail; cyberpunk tokens from the portal |
| `connectors/` | Site connectors (MAIN-world page scripts + device loop), see `docs/CONNECTORS.md` |

## Build / package

There is no bundler. From the repo root:

```bash
make browser-extension          # verify files, anchoring copy, JS syntax
make browser-extension-dist     # Chrome + Firefox zips under browser-extension/pawn/
```

Or from this directory: `make build` (patch-bumps both manifests unless
`CI=true`), `make dist`, `make package-chrome`, `make package-firefox`,
`make anchoring`, `make icons`.

`manifest.json` is Chrome (`background.service_worker`, `side_panel`,
connector content scripts); `manifest.firefox.json` is Firefox
(`background.scripts`, `sidebar_action`, no connectors). The Firefox zip
copies it to `manifest.json` inside the package.

## Install

**Chrome / Edge:** `chrome://extensions` → Developer mode → **Load unpacked** →
this directory (or the unzipped `pawn-capture/` from `pawn-capture.zip`).
Click the toolbar button, open ⚙, set the server URL (e.g.
`http://127.0.0.1:8000`) and `api.token` from `pawnai.yaml`. After editing
files, press **Reload** on the extension card; the rail settings show the
loaded `Extension vX.Y.Z`.

**Firefox 128+:** `make package-firefox`, unzip, `about:debugging` → **Load
Temporary Add-on** → the unzipped `manifest.json`. If clips say the add-on has
no access, allow *Access your data for all websites* under `about:addons`.

## Server

Needs `pawn-server` with `/v1/web/*` (notes) and `/v1/portal/library`
(Library save), same Bearer token as the portal.
