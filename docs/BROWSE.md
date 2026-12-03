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
| `browser_read --tab ID` | Reads an open tab again; `--snapshot` returns the outline (headings, links, buttons with refs); `--max-chars N` reads past a cut |
| `browser_act --tab ID …` | One action in an `--interactive` tab: `--click REF`, `--fill REF --value TEXT [--submit]`, `--type TEXT [--target REF] [--submit]`, `--press KEY`, `--select REF --value OPTION`, `--scroll up\|down\|top\|bottom`, `--goto URL`, `--back`, `--wait-text TEXT`. Prints the new outline (`--after text\|none` to change that) |
| `browser_close --tab ID` | Closes the tab |
| `recipe_propose` | Saves a recipe note and dry-runs it (see below) |
| `recipe_run --recipe SLUG` | Runs a saved recipe now and prints its JSON |
| `pulse_propose --recipe SLUG …` | Proposes a pulse; it waits for your approval |
| `pulses_list` | Pulses with status, schedule, last run, last alert, errors |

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

## Recipes and pulses

A **recipe** is a saved Browse script that reaches a page and returns JSON. A
**pulse** runs a recipe on a schedule and alerts you when the output changes.

Ask in chat, for example *"tell me when a story on the Hacker News front page
passes 500 points"*. The agent:

1. finds the data with `browser_open` / `browser_read`;
2. writes a recipe with `recipe_propose`, which saves
   `Pawn/Recipes/{slug}.md` and dry-runs it, so the agent sees the output and
   fixes the script until it is right;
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
(`agent_scheduler.enabled` and `browse.pulses.enabled`). Needs migration 0038
(`alembic upgrade head`).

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
  error, and the model is told to say so.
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

Errors carry `code`: `browse_not_running`, `browse_error`, `needs_human`,
`timeout`, `bad_args`, `too_large`, `unsupported`, `bad_recipe`,
`recipe_changed`, `not_approved`. Results may be up to
200 kB; other device tools keep the 20 kB limit.
