# Web browsing

Pawn reads web pages with a real browser: its own headless Chromium on the
server, driven through [OpenCode Browse](https://opencode.ai/product/browse).
Nobody needs to be logged into the server's desktop. The design and the later
phases (acting, recipes, pulses, your desktop browser) are in
[plans/BROWSE.md](plans/BROWSE.md).

## Setup

```bash
pawn-server browser setup
```

This needs `npm` (Node.js 22 or newer) and network access, and no screen or
root. It:

1. installs the `browse` binary (`@opencode/browse`) into `{state_dir}/browser/browse-npm`;
2. downloads Chrome for Testing into `{state_dir}/browser/chrome` (Google Chrome
   ignores `--load-extension`);
3. downloads the Browse extension from the Chrome Web Store and unpacks it
   with the store's key, so the relay accepts it;
4. pairs the extension with the relay over DevTools, without a screen.

Then enable the worker and restart the server:

```yaml
browse:
  server:
    enabled: true
```

```bash
pawn-server serve              # the browser worker runs next to the API
pawn-server browser status     # setup, device, relay, connected
pawn-server browser open https://example.com   # smoke test through the worker
```

`pawn-server serve --no-browser` turns the worker off;
`pawn-server serve --browser-only` runs only the worker.
`pawn-server browser setup --force` reinstalls and pairs again.

## How it runs

- The `browser` worker starts the Browse relay and Chromium
  (`--headless=new`, a dedicated profile in `{state_dir}/browser/profile`, a
  normal Chrome user agent, a 1366×900 window so sites use their desktop
  layout) and restarts them when they die.
- It registers a device named `server` (kind `desktop`, capability
  `browse_read`) and answers its device commands from the database. Presence is
  `active` while Browse is connected and `away` otherwise.
- Browse keeps its state in `{state_dir}/browser/browse` and never
  auto-updates. Logs: `{state_dir}/browser/logs/`.

## Agent tools (skill `browse`)

| Tool | What it does |
|---|---|
| `browser_open --url URL` | Opens the page read-only and returns title, URL, tab id and text. `--allow HOST,HOST` lets the tab follow links to other sites; `--max-chars N`; `--no-text`. `--interactive` opens a tab that accepts input instead and returns its outline with refs |
| `browser_read --tab ID` | Reads an open tab again (without `--tab`, or with `last` / `1` / `2`: the latest / Nth tab this turn opened, so open + read + close work in one step); `--snapshot` returns the outline (headings, links, buttons with refs); `--max-chars N` reads past a cut |
| `browser_act --tab ID …` | One action in an `--interactive` tab: `--click REF`, `--fill REF --value TEXT [--submit]`, `--type TEXT [--target REF] [--submit]`, `--press KEY`, `--select REF --value OPTION`, `--scroll up\|down\|top\|bottom`, `--goto URL`, `--back`, `--wait-text TEXT`. Prints the new outline (`--after text\|none` to change that) |
| `browser_close --tab ID` | Closes the tab |
| `recipe_propose` | Saves a recipe note and dry-runs it (see below) |
| `recipe_run --recipe SLUG` | Runs a saved recipe now and prints its JSON |
| `pulse_propose --recipe SLUG …` | Proposes a pulse; it waits for your approval. The pulse belongs to the chat it was proposed in |
| `pulses_list` | Pulses with status, schedule, last run, last alert, errors; this chat's first (`--all` for every one) |
| `pulse_show --pulse ID` | One pulse: recipe, recent runs and events, a sample of what it last saw |
| `pulse_update --pulse ID …` | `--pause`, `--resume`, `--run-now`, `--every`/`--cron`, `--when … --expr/--criteria`, `--interrupt`/`--no-interrupt`, `--name`, `--device`; `--delete --confirm ID`. Never approves |

All of them take `--device`: `server` (Pawn's headless browser), `my-browser`
(your desktop browser through `pawnai-assistant`, only while it is online),
`any` (the server browser when it is up, else your desktop), `auto`, or a
device name or id. The default is `browse.default_device` (`server`). Pulses
use the recipe's `runs_on` the same way. Refs like `e12` come from the outline the previous call printed.

## Research

```
/research new CVEs affecting nginx 1.26 this month
/research https://nvd.nist.gov/vuln/search what is new for PostgreSQL 16?
```

`/research` (chat, portal, Matrix) or `POST /v1/jobs` with
`{"kind": "research", "question": "…", "url": "…"}` starts a background job.
The agent reads up to `browse.research_max_pages` pages (default 12) with the
browser tools and answers with a brief: Summary, Key points with `[n]`
citations, Open questions, Sources. The job writes it to
`Pawn/Reads/{date} {title}.md` with frontmatter (`pawn: read`, `question`,
`start_url`, `job`) and a **Pages opened** list taken from the browser's own
command log, so you can check the citations against what was really opened.
`browse.research_model` picks the model (default: the background model). The
job shows in the Jobs list; its result links the note.

Board shifts run the same kind of turn on a board's top gap (session
`board-shift:{shift}`, `boards.shift.max_pages`, `boards.shift.web_model`):
the brief lands under `Pawn/Reads/` too, and the pages the agent cites become
web cards on the board. See [PORTAL.md](PORTAL.md#boards) ("Shifts on the
web") for the board's Sources rules.

## Recipes and pulses

A **recipe** is a saved Browse script that reaches a page and returns JSON. A
**pulse** runs a recipe on a schedule and alerts you when the output changes.

Ask in chat, for example *"tell me when a story on the Hacker News front page
passes 500 points"*. The agent:

1. finds the data with `browser_open` / `browser_read`;
2. writes a recipe with `recipe_propose`, which saves
   `Pawn/Recipes/{slug}.md` and dry-runs it, so the agent sees the output and
   fixes the script until it is right. Feeds that load on scroll need a script
   that scrolls: a list dry run under 8 entries prints a reminder;
3. proposes a pulse with `pulse_propose` (schedule plus condition).

**Nothing runs on a schedule until you approve it**: `approve <id>` on the
`Pulse?` item in the inbox (portal, Matrix, chat), or
`pawn-server pulses approve <id>`.

A recipe note:

~~~markdown
---
pawn: recipe
name: HN front page
start_url: https://news.ycombinator.com/
origins: [news.ycombinator.com]
read_only: true
id_field: id
schema: {type: array, items: {type: object, required: [id, title, link, points], …}}
sha256: bca0776c…
---
# HN front page

## Steps

Open the front page and read the top 30 stories: id, title, link, points.

## Script

```js browse
return await page.$$eval('tr.athing', rows => rows.map(tr => ({id: tr.id, …})));
```
~~~

The script is the body of an async function. `page` is already at
`start_url`, in a tab limited to `origins` and read-only unless
`read_only: false`. It must return a list of objects, each with `id_field`, or
one object. `schema` is a small JSON Schema of that output, written from the
first good dry run (or, for older recipes, the first good pulse run): fields
present in every entry are required, and each field keeps the types it had.
Every run is checked against it, so a page that renames a field or turns a
number into text breaks the run and starts a repair, instead of quietly
feeding wrong data to the condition. A list only fails when more than half of
its entries break the schema, so one odd row (an ad without a price) passes.
You can edit `schema` by hand; it is a check, not an authority, so it is not
part of the hash. It may only use `page`: `context`, `newPage`, `browse.*`, `files.*`,
`handoff`, `network` and the like are refused, so a script can't leave its tab.

**Approval is by hash.** The hash covers the script, `start_url`, `origins` and
`read_only`, and approvals live in the database, never in the note. If you edit
any of those (in Obsidian, say), the pulse pauses and a new `Pulse?` item asks
you to approve the new version. Unattended runs (`browse_run` without
`dry_run`) refuse any hash that isn't approved.

**Each run:**

1. The browser runs the approved script. A pulse firing costs no tokens unless
   its condition is `llm` or the recipe breaks.
2. The output is compared with the last run. The first run only records a
   baseline.
3. The condition picks what alerts:

   | `--when` | Alerts on |
   |---|---|
   | `new` (default) | entries whose id was never seen (one object: any change) |
   | `changed` | new entries and entries whose fields changed |
   | `code --expr …` | new or changed entries where the expression holds, e.g. `num(price) < 200`, `num(price) < num(prev.price)`, `contains(title, 'oled')` |
   | `llm --criteria …` | the new or changed entries the background model says match, e.g. "affects nginx, PostgreSQL or FastAPI" |

   `code` and `llm` alert once when an entry starts matching, not on every later
   change while it still matches; an entry that stops matching can alert again.
   Alerts show the fields the `code` expression reads (e.g. `points: 612`).
   `code` expressions only allow fields, `prev.<field>`, comparisons, `and/or/not`,
   arithmetic and `num`, `len`, `lower`, `contains`. `num()` reads numbers out of
   text like `€ 1.299,00` or `1,299.99`.
4. Matches become one Item (kind `pulse`) listing them. `--interrupt` pulses
   also notify through Matrix (and ntfy when configured). The others, along
   with pulse notices (repairs, pauses, offline browser), are listed under
   **Pulses** in the morning note until you triage them.

**Your triage teaches `llm` pulses.** Keeping an alert (check, task, file)
or dropping it (delete, ignore) labels each entry in it (`em_labels`,
`target_kind: pulse`, whether or not emergence is on). The next time that
pulse's `llm` condition runs, its prompt shows up to eight recent kept and
dropped entries, so it stops alerting on what you keep deleting. Mute counts
as "not important" and is not shown. These labels never feed extraction
training.

**When a recipe breaks** (an error, an empty list, entries without ids, output
that no longer fits `schema`), the
background model rewrites the script from the recipe's steps, the old script,
the error, the schema and a fresh outline of the start page. The new script
must pass the same checks (schema included) and a dry run.
- **Read-only recipes:** the new script is used straight away (same origins,
  read-only, so it can do nothing the approved one couldn't), and an Item tells
  you.
- **Recipes that act on pages:** the new hash waits for your approval.

After `browse.pulses.max_repairs` repairs (default 2) and
`pause_after_failures` failed runs (default 3) the pulse pauses with an Item.
If the browser is unreachable for `offline_alert_after` runs (default 6), an
Item says so.

```bash
pawn-server pulses list
pawn-server pulses show <id>
pawn-server pulses approve <id>     # also approves a changed recipe
pawn-server pulses reject <id>
pawn-server pulses pause <id>
pawn-server pulses resume <id>
pawn-server pulses run <id>         # fire an active pulse now
pawn-server pulses delete <id>
```

Pulses fire from `pawn-server serve` next to the scheduler
(`agent_scheduler.enabled` and `browse.pulses.enabled`). Needs migrations 0038
and 0039 (`alembic upgrade head`).

### Pulses in chat

A pulse belongs to the conversation that proposed it
(`browse_pulses.origin_conversation`; the pulse tools get it as a fixed
`--conversation` argument because agents are built per conversation). You
manage it by talking there:

- **Changes are applied at once.** "Only under 400", "check every 2h", "pause
  it", "run it now", "stop pinging me": the agent calls `pulse_update`. None of
  these widen what the browser may do (that is the recipe hash, which only
  you approve), so they need no approval. Each change shows as a card under
  the answer with **Undo**. Deleting needs your yes in chat first.
- **The pulse talks back in the chat.** Alerts, repairs, pauses and an
  unreachable browser are posted as pulse cards (portal chats); an alert card
  lists the matched entries as clickable cards with **Discuss** (quotes them in
  the message box). Routine and requested runs post nothing: the chat's
  **pulse dock** (a strip under the header, one chip per pulse with its unread
  count) shows them, and opens the feed over the thread. Consecutive cards of
  one pulse fold into the latest. Alerts are still Inbox items: **Keep / Drop / Mute** on
  the card triage that same item, so the `llm` labels are recorded either way.
  Proposals and changed recipes get **Approve / Reject** on the card.
- **The agent hears about it.** Every turn in that conversation carries a
  "Pulses from this chat" note (any source: portal, Matrix, queue): the
  pulses and their state, then what happened since its last turn (alerts,
  repairs, your approvals and undos), each told once.
- Everything lands in an event log (`browse_pulse_events`: kind, actor
  agent/user/system, text, before/after for changes, the last 200 per pulse),
  which is the history in the portal's **Pulses** tab
  ([PORTAL.md](PORTAL.md#pulses)).

### Feeds

Every good run is also folded into the pulse's **feed**
(`pawn_server/core/pulse_feed.py`, migration 0040): `browse_pulse_entries`
keeps each entry's latest data, first/last seen, changed, gone and alerted
times, read/saved state and a short history of its numbers (an HN score, a
price); `browse_pulse_runs` keeps per-run counts and numeric aggregates for
charts. The diff that decides alerts is unchanged (`state.last`).

`browse_pulses.display` says how a feed renders: title and link fields, typed
columns (`text|number|link|date|image|tag`, `hidden`, `chart: spark`), default
sort, `table` or `cards`, and run charts (`count`, `new`, `field.max`…). It is
inferred from the first run and changed by the user (**Save view** in the
feed) or the agent (`pulse_update --display JSON`) without re-approval, as an
undoable `edited` event.

The agent reads feeds with `pulse_feed --pulse ID [--status unread|alerted|new|saved|gone] [--since 24h] [--q]`
and marks entries with `pulse_mark`; `pulse_show` and the "Pulses from this
chat" brief include entry lines (`title — url (score …)`), so Pawn can talk
about the content. In an answer, a fenced `pawn-block` renders a live block:

~~~
```pawn-block
{"type": "pulse", "pulse": "ID", "status": "unread"}
```
~~~

(also `table` with `rows`, `chart` with `points`, `stat` with `items`, `map`
with `points` / `trace`, see PHONE_BRIDGE.md#places-and-maps).

**Subscriptions** (`browse_pulse_subscriptions`, `pawn_server/core/pulse_subs.py`)
send a pulse's news to other chats or boards: on every alert or as a digest
(`cron`, default 08:00), optionally with **react**: in a chat Pawn runs one
turn about the entries (reads links, says what matters); on a board it runs a
board-chat turn (`BoardProfile`) that may only propose. Reactions are
rate-limited by `browse.pulses.react_min_interval_s` (1800). The agent sets
them up with `pulse_subscribe`; the Pulses tab has a **Subscribers** section,
and the dock a **Pawn reacts here** toggle. A board that subscribes shows the
pulse's alerted / saved / unread entries as **wire cards** (`wire:{entry id}`);
strings from a wire card are kept on the board (`spec.wires`, the card gets
pinned) rather than written as emergence links.

A pulse made from the CLI or Matrix has no portal chat; **Start a chat** in the
Pulses tab (or **Open chat** on its Inbox item) opens one grounded in the
pulse and its recipe note, and links it when the pulse had no conversation.

## Logging in (portal Browser tab)

The server browser has no screen, so you log it into sites from the portal:
**Browser** in the tools menu (`g b`), or **Log in** on an Inbox item Pawn
could not finish because a page wanted a person. The tab shows the server's
Chromium live and sends your clicks, scrolling and keys to it: an address
bar, back/forward/reload, its tabs (switch, open, close), paste from your
clipboard, and a **Keyboard** button that brings up the keyboard on a phone.
Sign in as you would in any browser; the cookies stay in
`{state_dir}/browser/profile`, so browser tasks and pulses use the login from
then on. Pawn never sees the password.

How it works:

- With `browse.server.live_view: on_demand` (default), opening the tab asks
  the `browser` worker to restart Chromium with a DevTools port bound to
  `127.0.0.1` (a few seconds; open tabs close, the profile and its logins
  stay). The API attaches to it, streams `Page.startScreencast` JPEG frames
  over `WS /v1/portal/browser/live` and forwards input with
  `Input.dispatchMouseEvent` / `Input.dispatchKeyEvent` / `Input.insertText`.
  When you close the tab, or after `live_idle_s` (default 300 s) without
  input, the session ends and the worker restarts Chromium without the port.
  The worker only restarts between device commands.
- `live_view: always` keeps the port open while the worker runs (no restarts,
  tabs survive); `off` disables the tab.
- The DevTools port never leaves localhost and is never sent to the browser
  that views it, but any local user on the server can reach it while it is
  open.
- One viewer at a time: opening the tab elsewhere ends the older view.
- The address bar opens `http(s)` pages only (no `file:`, `chrome:`).
- The socket authenticates with a first `{"type": "auth", "token": …}`
  message (browsers cannot set headers on a WebSocket) and closes with 4401
  otherwise. `GET /v1/portal/browser/status` says whether the view can run.
- The worker and the API talk through `{state_dir}/browser/live/want.json`
  (viewer heartbeat) and `port.json` (the DevTools URL), so it also works
  with `--browser-only` in another process.

```yaml
browse:
  server:
    live_view: on_demand   # on_demand | always | off
    live_idle_s: 300
    live_quality: 70       # JPEG quality of the frames
```

A pulse run that lands on a sign-in page (Microsoft, Google, Okta, GitHub
login hosts, or a `/login`, `/signin`, `/sso`, `/oauth` path the recipe did
not start on) or a bot check stops before its script runs with
`needs_human`. That is not counted as a failure and starts no repair; the
pulse writes one Inbox item a day, "Pawn needs you to log in for pulse …",
whose payload (`needs_human: true`, `url`, `login_url`) drives the **Log in**
button.

The Browser tab has a **Web | Tor** switch: this section is about Web; Tor is
[below](#tor). Each keeps its own connection, so switching loses nothing. On a
phone a tap clicks, a drag scrolls, and pages get a phone-sized window.

## Downloads

In the Browser tab, on the web and over Tor, a file you download waits in a
shelf under the page until you decide:

| File | Goes to |
|---|---|
| EPUB, PDF | **Save to Library**: a book ([LIBRARY.md](LIBRARY.md#books)) |
| MP3 and other audio | **Save to Library**: Music |
| Anything | **Save to folder**: a vault folder you pick; never over an existing file |
| The page itself | the bookmark button: a Library article |

Chromium shows PDFs, songs and pictures in the tab instead of downloading them;
the bookmark button then fetches the file into the shelf.

- Files wait in `{browser dir}/downloads/` and are deleted after
  `browse.downloads.keep_hours` (24). `browse.downloads.max_mb` (500) is
  checked while the file arrives.
- The type is read from the content, not the name; a mismatch is shown. The
  name is rebuilt. A book's title is read in a short-lived, limited process.
- **There is no virus scan.** The shelf says so.
- Only you can download. Everywhere else Chromium refuses it
  (`download_restrictions: 3` in the profile), so a page Pawn reads cannot put
  a file on the server.
- API: `GET /v1/portal/browser/downloads`, `POST …/{id}/library`,
  `POST …/{id}/vault`, `DELETE …/{id}`. Code: `pawn_server/core/browser/downloads.py`.

## Tor

A second Chromium, with its own profile, whose traffic all goes through a Tor
process that Pawn runs. Pawn uses it for onion sites; you use it in the Browser
tab. Laptops and phones need no Tor: the server is the gateway.

```bash
pawn-server browser setup --tor
```

This downloads the Tor Expert Bundle, checks its signature against the Tor
Browser Developers key (needs `gpgv`; a bad signature stops the setup) and
pairs the second profile. No root needed. Then switch it on in Settings → Tor,
or in the config, and restart `pawn-server serve`:

```yaml
browse:
  tor:
    enabled: true
    sites:                      # names Pawn and the start page know
      library: http://….onion
    # external_socks: 127.0.0.1:9050   # your own Tor instead of a managed one
    # bridges: ["obfs4 …"]             # where Tor is blocked
```

**Pawn.** An onion address always opens in this browser; the clear web only
with `--device tor`. `browser_open --site library` opens a named site, which is
how you ask by voice. Only you can edit the names, so a page cannot swap in a
fake address. A mistyped onion address is caught by its checksum before
anything is opened. The rules for acting are those of the web
([Limits](#limits)); pages get up to two minutes, and chats and assistants show
"Opening over Tor". Off: `browse.tor.act: false`.

**You.** The Tor view starts a **private** session: your own tabs and cookies,
erased when you leave, which Pawn cannot see.

- **New identity** closes those tabs, erases their data and asks Tor for new
  circuits.
- **Block scripts** (⋮) is like Tor Browser's safest level.
- **Use Pawn's profile** (⋮) is for logging in to a site Pawn should then use.
  **Log in** on an Inbox item opens it that way.
- `#/browser?profile=tor&url=…` links straight to a page.

**What it protects, and what not.**

| Protected | Not protected |
|---|---|
| Sites see neither your address nor the server's | Chromium can be told apart from Tor Browser: this is not its anonymity |
| Your device never contacts the site or runs its scripts | The server sees everything, and so does anyone with your portal token |
| A private session leaves no cookies | Pages **Pawn** reads go to the chat's model provider |
| Onion names never reach a DNS server | A page saved to the Library goes to the model that summarises it |

Your traffic and Pawn's go through the same Tor and may share circuits. A
clear-web link opened later from a saved note uses the server's own address.
Open the portal over HTTPS: on plain HTTP your network can watch the view, and
the tab warns about it.

Onion links behave the same everywhere: the link preview never looks the name
up, the reader reads it over Tor without a direct fallback, pictures are left
out of pages saved over Tor, and the assistants open such links in this tab.
The browser you lend from your desktop refuses them.

**Checking for leaks.** Chromium ignores switches it does not know, so after an
update run the test that records what really leaves the machine:

```bash
PAWN_TOR_LEAK_TEST=1 pytest --no-cov tests/test_browser_tor_leaks.py
```

The Tor browser uses Chromium's own password store, not the desktop keyring.
The web browser uses the keyring: while it is locked (after a reboot, before
anyone logs in to the desktop) that browser cannot load any page.

Code: `pawn_core/onion.py`, `pawn_server/core/browser/tor.py`, `routing.py`,
`live.py`. Files: `{state_dir}/browser-tor`, left out of backups like the web
browser's unless `backup.include.browser` is on.

## Your desktop browser

`pawnai-assistant` (Linux) can lend your own browser, with your logins: it
receives the same `browse_*` commands and runs them with the Browse install on
your desktop. The assistant enforces its own rules: an off-by-default "Lend
my browser to Pawn" toggle, only tabs it opened for Pawn, a prompt before
clicks and typing, and its own list of approved recipe hashes (every unknown
recipe asks you, dry run or not). It fetches recipes from
`GET /v1/devices/{device_id}/recipes/{slug}` (device token) and recomputes
the hash itself. Contract: `contracts/browse/` (`cases.json`, `hash.json`
with a test vector). Assistant-side brief:
[plans/BROWSE_DESKTOP_BRIEF.md](plans/BROWSE_DESKTOP_BRIEF.md).

## Limits

- `browser_open` tabs are **read-only**: Browse refuses input on them. Only
  `--interactive` tabs accept clicks and typing, and every tab may only load
  the page's own host plus `--allow` hosts.
- `browse.server.act: false` turns acting off on the server browser.
- The skill tells the model never to buy, pay, book, send, post, delete or
  change an account, or type passwords, unless you asked for exactly that.
- Nobody is at the server browser: a login, 2FA or captcha page ends in an
  error, and the model is told to say so. Log the profile in from the portal
  Browser tab (see "Logging in").
- Untouched tabs close after 10 minutes (Browse's default); a failed open
  closes its tab at once.
- The browser profile keeps cookies between visits. Don't log it into accounts
  unless you mean Pawn to use them.
- `browse.server.relay_port` picks the relay port when another Browse relay
  runs on the same machine.

## Device commands

`POST /v1/devices/{id}/commands` (or `device_commands.run_command`).

`browse_read`:

| op | args | result |
|---|---|---|
| `open` | `url`, optional `allowed_origins` (list), `text` (bool, default true), `max_chars` | `tab`, `url`, `title`, `status`, optional `challenge`/`warning`, and `text`, `chars`, `truncated`, optional `links` |
| `text` | `tab`, optional `max_chars` | `title`, `url`, `text`, `chars`, `truncated`, optional `links` |

`links` is up to 120 `[text, url]` pairs (absolute http(s), page order, no duplicates or same-page anchors). The agent sees them under "Links on the page" and cites story/result URLs from there.
| `snapshot` | `tab`, optional `max_chars` | `text` (the outline), `outline: true`, `chars`, `truncated` |
| `close` | `tab` | — |

`browse_act` (every op takes `after`: `snapshot` (default) \| `text` \| `none`,
and `max_chars`; the result adds the page read that way):

| op | args |
|---|---|
| `open` | `url`, optional `allowed_origins` — opens a tab that accepts input |
| `click` | `tab`, `target` (ref `e12` or a selector) |
| `fill` | `tab`, `target`, `value`, optional `submit` |
| `type` | `tab`, `text`, optional `target`, `submit` |
| `press` | `tab`, `key`, optional `target` |
| `select` | `tab`, `target`, `value` |
| `scroll` | `tab`, `to`: `up` \| `down` \| `top` \| `bottom` |
| `goto` | `tab`, `url` (must be an allowed host of the tab) |
| `back` | `tab` |
| `wait` | `tab`, `text` and/or `ms` (max 15000) |

Results carry `tab`, `done` (Browse's own report of the action) and, when the
page changed, `url`, `title`, `new_tabs`.

`browse_run`: `recipe` (slug), `sha256`, optional `dry_run` (no approval
needed; someone is asking now), `timeout_s` (max 180). The device loads the
recipe note, refuses a different hash (`recipe_changed`) or, without
`dry_run`, an unapproved one (`not_approved`), opens a tab limited to the
recipe's origins, runs the script, closes the tab, and returns `output`.

`browse_flow` (workflows, [SKILLS.md](SKILLS.md#browser-workflows)): `op`
`run|open` with `workflow`, `sha256`, `params` (≤ 20 strings) and `dry_run`;
`write|click|read` with a `tab` from `open` and a `slot` name (`write`: `text`,
`submit`; `read`: `mode`, `after_count`, `wait_ms`); `ask` (page agents,
[SKILLS.md](SKILLS.md#page-agents)) with `text`, `params`, an optional `tab`
to reuse, `new_chat` and `wait_ms`, answering `{tab, opened, read: {text,
count, started, stable, timed_out}}`; `close` with a `tab`.
There is no selector argument: selectors come from the approved note. Same
approval checks as `browse_run`; extra code `bad_slot`. Only offered when
`browse.server.act` is on.

Errors carry `code`: `browse_not_running`, `browse_error`, `needs_human`,
`timeout`, `bad_args`, `too_large`, `unsupported`, `bad_recipe`,
`recipe_changed`, `not_approved`. Results may be up to
200 kB; other device tools keep the 20 kB limit.
