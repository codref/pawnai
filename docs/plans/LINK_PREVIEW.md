# Link preview in the portal

Status: built 2026-12-03 (phase 1: sections 1 and 2; phase 2: sections 3 and 4).
Decisions taken: plain click opens the popup; private addresses refused unless
`portal.link_preview.allow_private`. The popup is `components/LinkPreviewDialog.vue`
(document-level click listener on `a.ext-link`), state in `lib/linkPreview.ts`.

## Goal

When a chat answer (or any rendered Markdown in the portal) links to a web
page, clicking it should show the page **right there**, in a popup, without
leaving the portal. If the site refuses to be shown inside another page, the
popup shows what Pawn can tell about it instead, with one click to open it in a
browser tab.

Today every `http(s)` link in `lib/markdown.ts` gets `target="_blank"` and
leaves the portal.

## What the browser allows

- A page can be shown in an `<iframe>` unless it says no: `X-Frame-Options:
  DENY|SAMEORIGIN` or a CSP `frame-ancestors` that does not list the portal.
  Many big sites say no (GitHub, Google, Amazon, most banks); many docs, blogs,
  Wikipedia, CVE pages and news sites say yes.
- The portal's JavaScript **cannot** read those headers for another site, and a
  refused iframe fails silently (blank frame, no usable error event). So the
  check has to happen on the server.
- An `https` page cannot frame `http` pages (mixed content). The portal at
  `http://192.168.1.61:8000` can frame both; at `https://…:4000` only `https`.
- A framed page runs with **third-party** cookies, which browsers mostly block
  now. You will usually see the logged-out version of a site in the popup.
  That is fine for a preview; "Open in browser" is for anything logged in.

## Design

### 1. `GET /v1/portal/link-preview?url=…` (new, `pawn_server/core/link_preview.py`)

The server fetches the URL once (GET, follow up to 5 redirects, read at most
512 kB, 8 s timeout, normal browser User-Agent) and returns:

```json
{
  "url": "https://…final after redirects…",
  "framable": true,
  "reason": "x-frame-options: DENY",
  "title": "…", "description": "…", "site_name": "…",
  "image": "https://…og:image…",
  "content_type": "text/html",
  "status": 200
}
```

- `framable` is false when `X-Frame-Options` is DENY or SAMEORIGIN, when CSP
  `frame-ancestors` exists and does not allow `*` or the portal's origin
  (taken from the request's `Origin` / `Host`), when the content is not HTML or
  PDF, or when the scheme would be mixed content for the portal.
- Title, description and image come from `<title>`, `og:*` and
  `twitter:*`, parsed from the first 512 kB.
- **SSRF guard.** Only `http`/`https`. Resolve the host and refuse private,
  loopback, link-local and metadata addresses (also after every redirect), as
  the portal would otherwise let any logged-in client probe the LAN through
  the server. A config allowlist `portal.link_preview.allow_private` covers the
  user's own LAN services if wanted.
- Cache results in memory for 10 minutes (an LRU of about 500 URLs).
- Behind the portal's normal auth. Config:
  `portal.link_preview.enabled` (default true) and `timeout_s`.

### 2. `LinkPreview.vue` popup (new)

- `MarkdownView.vue`'s `onClick` takes external links too. A plain click
  opens the popup. Ctrl/Cmd-click, Shift-click and middle-click keep the
  browser's normal behaviour (new tab), so nothing is lost.
- The popup is a Quasar dialog, about 80% of the window, resizable, with a
  header showing the favicon, title, host and three buttons: **Open in
  browser** (new tab), **Copy link**, **Close** (Esc).
- It asks `/link-preview` first (usually under a second) while showing a
  spinner, then:
  - `framable`: an `<iframe src=url sandbox="allow-scripts allow-same-origin
    allow-forms allow-popups allow-popups-to-escape-sandbox"
    referrerpolicy="no-referrer">`. The sandbox stops the page from
    navigating the portal itself. A small "Page looks blank? Open in browser"
    hint appears after 4 s, for sites whose headers say yes but that still
    break in a frame.
  - not framable: a card with the image, title, description and the reason
    ("This site doesn't allow being shown inside another page"), plus the big
    **Open in browser** button. Optionally **Read with Pawn** (below).
  - fetch failed (timeout, 4xx/5xx, blocked): the same card with the error,
    still with **Open in browser**.
- Works anywhere `MarkdownView` renders: chats, file previews, inbox items,
  research notes.

### 3. Optional: "Read with Pawn" for sites that refuse framing (phase 2)

For a non-framable page, a button asks the server browser for the text
(`browse_read open`, the same device command the agent uses) and shows it in
the popup as a reader view: the text plus the "Links on the page" list as
clickable links, which open in the same popup. This works for sites that block
frames but not bots. It does not work for logged-in content (the server
browser has no logins) and costs one browser tab for a few seconds, but no
model tokens. Endpoint: `POST /v1/portal/link-preview/read {url}`, which runs
`browse_read` with `text: true`, closes the tab and returns
`{title, url, text, links}`.

### 4. Optional: pin as a portal tab (phase 2)

A **Pin** button in the popup header opens the page as a portal tab (new tab
kind `web`, ref = URL) with the same framable / card / reader logic, so a page
can sit next to a chat while you work. Uses `stores/tabs.ts` like any other
tab and is saved in the workspace.

## Files

| File | Change |
|---|---|
| `pawn_server/core/link_preview.py` | fetch, header check, meta parse, SSRF guard, cache |
| `pawn_server/core/portal_api.py` | `GET /v1/portal/link-preview` (phase 2: `POST …/read`) |
| `pawn_agent/utils/config.py` | `PortalConfig.link_preview` (`enabled`, `timeout_s`, `allow_private`) |
| `portal/src/components/LinkPreview.vue` | the popup |
| `portal/src/components/MarkdownView.vue` | external link clicks open the popup |
| `portal/src/lib/markdown.ts` | mark external links (`class="ext-link"`), keep `target="_blank"` for modifier clicks |
| `portal/src/api/*.ts`, `mock.ts` | client call and mock |
| `tests/test_link_preview.py` | header rules, CSP parsing, meta parse, SSRF refusals, redirects to private IPs |
| `portal/src/components/LinkPreview.test.ts` | modifier clicks pass through, framable vs card |
| `docs/PORTAL.md` | a "Link preview" section |

## Decisions to make

1. **Click behaviour.** Plain click opens the popup (proposed), or the popup
   only on a small "preview" icon next to each link, leaving clicks as they
   are today.
2. **Phase 2 now or later.** "Read with Pawn" makes non-framable sites still
   readable in place; it uses the server browser.
3. **LAN links.** Refuse private addresses (proposed) or allow them, since the
   portal is a single-user tool on your LAN.
