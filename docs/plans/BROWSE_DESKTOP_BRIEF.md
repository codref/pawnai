# Brief: Browse on your desktop (pawnai-assistant)

Paste this whole file into a Claude Code session started in your local
`pawnai-assistant` checkout. It is self-contained: that agent cannot see the
Pawn server (`nvidiasol`) or the `pawnai` repo.

## Context

Pawn (`pawn-server`, reachable at `https://nvidiasol.codref.org:4000`) can now
use a real browser through **OpenCode Browse** (`browse` CLI + Chromium
extension + local relay). Until now that meant Pawn's own headless Chromium on
the server. This task adds **your desktop browser**: the Linux assistant
receives browse commands over the device command channel it already uses
(`speak`, `notify`, `timer_set`) and runs them against the Browse install on
this machine, with your logins.

On the server side this is done (pawnai, 2026-12-03):

- Device tools `browse_read`, `browse_act`, `browse_run` (contract below).
- Routing: the agent's browser tools take `--device my-browser` (a desktop
  device offering the tool, with fresh presence), `server`, or `any`
  (server first, then desktop). Pulses (scheduled recipes) can be pinned to a
  device too.
- `GET /v1/devices/{device_id}/recipes/{slug}` (device token) returns a recipe
  for `browse_run`.

What stays on the server: approval of recipes for the server browser, pulses,
research jobs. Nothing in this task changes `pawn-server`.

## The existing code to extend

- `pawn_assistant/commands/builtin/device/__init__.py` — `DeviceCommand`:
  `stream_loop` takes commands from `GET /v1/devices/{id}/commands/stream`,
  `run()` posts results, `execute(tool, args)` handles `speak` / `notify` /
  `timer_set`. Add the browse tools here (or in a sibling module it calls).
- `pawn_assistant/server_api.py` — `DESKTOP_CAPABILITIES`, `DeviceClient`
  (`update(capabilities=…)`, `post_result`, `_call`). Add
  `DeviceClient.recipe(slug)` → `GET {base}/recipes/{slug}`.
- Presence reporting already exists; keep it.

Run `uv sync --extra dev` (or the repo's usual setup) and the existing tests
first to know the baseline.

## What to build

### 1. A Browse bridge (`pawn_assistant/browse_bridge.py` or similar)

- Calls the local `browse` CLI: `browse <tool> --json '<args as JSON>'`.
  Always pass args with `--json` (multi-line `--code` is rejected by the CLI).
  Binary: `browse` on PATH, else `~/.local/bin/browse`; make it configurable.
- Output parsing: stdout is a JSON value, but `execute` may print a
  `tab: <id>` line before it and a summary (`Page: 1 navigation`) after it.
  Take the first line that starts with `{` or `[` and `json.JSONDecoder().raw_decode`
  from there; plain text (e.g. `snapshot` outlines) is returned as text.
- Exit code ≠ 0 → error; message = last line of stderr/stdout without the
  `browse: ` prefix; if it says "not connected" → code `browse_not_running`.
- `browse status --json` → `{"connected": true, …}` tells whether the relay
  and extension are up.

### 2. The three tools — mapping to Browse (same as the server browser)

`browse_read` (tabs are read-only):

- `open`: `navigate {url, readOnly: true, allowedOrigins: args.allowed_origins,
  group: "pawn", waitUntil: "load", timeout}`. If navigate fails with
  "Opened tab N, but loading … failed", close tab N, then report the error.
  If `args.text` (default true): page text via
  `execute {tab, code: <PAGE_TEXT>}` where PAGE_TEXT is

  ```js
  const r = await page.evaluate(() => ({
    title: document.title,
    url: location.href,
    text: (document.body && document.body.innerText) || '',
  }));
  return r;
  ```

  Clean the text (CRLF→LF, NBSP→space, strip trailing spaces, collapse 3+
  newlines), clip to `max_chars` (default 12000) and return `text`, `chars`
  (length before clipping), `truncated`. Copy `challenge`, `warning`,
  `pending`, `dialog` from navigate's result when present.
- `text`: page text of `tab`.
- `snapshot`: `snapshot {tab}` → `{outline: true, text, chars, truncated}`.
- `close`: `tabs {action: "close", tab}`.

`browse_act` (a tab that accepts input; every op takes `after`:
`snapshot` (default) | `text` | `none`):

- `open`: navigate with `readOnly: false`, same allowedOrigins/group.
- `click` → `click {tab, ref|selector}`; `fill` → `fill {tab, ref|selector,
  value, submit}`; `type` → `type {tab, text, ref|selector?, submit}`;
  `press` → `press {tab, key, ref|selector?}`; `select` → `select {tab,
  ref|selector, values: value}`; `scroll` → `scroll {tab, deltaY: ±800}` for
  up/down or `{tab, to}` for top/bottom; `goto` → `navigate {tab, url,
  waitUntil: "load"}`; `back` → `navigate {tab, action: "back"}`; `wait` →
  `wait_for {tab, text?|ms?, timeout: ms}`. Pass `timeout` (ms) on each.
- Result: `{op, tab, done: <Browse's own result, JSON ≤1500 chars>}` plus
  `url`, `title`, `new_tabs` when the action navigated; then the page:
  `after=snapshot` → `snapshot {tab, interactive: true}` (every control on the
  page, no prose: headers/sidebars matter for acting), `after=text` → page text.

`browse_run` (a stored recipe):

1. `GET /v1/devices/{id}/recipes/{args.recipe}` → `{slug, name, sha256,
   start_url, origins, read_only, id_field, steps, script}`.
2. **Recompute the hash yourself** (rule and test vector in `hash.json`
   below). If it differs from `args.sha256` → error `recipe_changed`. Never
   trust the `sha256` field the server returns.
3. Refuse a script containing any `forbidden_in_script` entry → `bad_recipe`.
4. Approval (see section 4) → otherwise status `denied`, code `user_denied`
   or `not_approved`.
5. `navigate {url: start_url, readOnly: read_only, allowedOrigins:
   [start_url host, …origins], group: "pawn"}`, then `execute {code: script,
   tab, timeoutMs: timeout_s*1000}`, and **always** close the tab (finally).
6. Result `{op: "run", recipe, sha256, dry_run, url, title?, output}`.

Results go back with `POST …/commands/{id}/result {status, result, message}`.
Errors: `status: "error"`, `result: {op, code}`, `message`. Max result 200 kB
(answer `too_large` if over). The server waits about 40 s for read/act and up
to ~75 s for runs, so answer within that.

### 3. Safety rules — enforce them on the laptop, not on trust

The server may be compromised or fed a malicious page; this browser holds your
real logins. The assistant is the gatekeeper:

1. **Toggle: "Lend my browser to Pawn"** (default **off**, persisted, visible
   in the HUD/tray/settings UI the assistant already has). Off → browse tools
   are not advertised and any browse command is answered `denied` /
   `user_denied`.
2. **Advertise** `browse_read`, `browse_act`, `browse_run` (on top of
   `speak`, `notify`, `timer_set`) via `PUT /v1/devices/{id}` only while the
   toggle is on **and** `browse status --json` says connected. Re-check about
   every 60 s and when the toggle changes.
3. **Only Pawn's own tabs.** Keep the set of tab ids this assistant opened for
   Pawn (from `open` results). Any command naming another tab → `denied`
   (`user_denied`): the server must never drive your own tabs. Forget ids on
   `close` and when Browse reports the tab gone.
4. **allowedOrigins** must be present and non-empty on every open; never widen
   what the command sent. Optional local allowlist/denylist of hosts (e.g.
   deny banking sites) checked before opening.
5. **Confirm actions.** `browse_act` `click`, `fill`, `type`, `press`,
   `select` ask you first (HUD prompt with Allow / Deny, short description:
   site, action, target text/value) unless the tab's host is in a local
   "trusted for actions" list or you chose "Allow on this site until
   restart". No answer within ~25 s → deny. `open`, `scroll`, `back`, `goto`
   (inside the tab's allowlist), `wait` need no prompt.
6. **Recipes need your approval on this machine**, dry run or not (a dry run
   would still execute a server-supplied script with your logins). Keep
   `approved-recipes.json` in the assistant's config dir: `{sha256: {slug,
   name, start_url, origins, read_only, approved_at}}`. An unknown hash →
   prompt showing name, start URL, origins, read-only or not, and the steps;
   Allow adds it. Show `read_only: false` recipes prominently.
7. Never type passwords: refuse `fill`/`type` whose target looks like a
   password field (Browse's snapshot names it; when unsure, require
   confirmation).

### 4. Handoff (nice to have, after the above works)

When a navigate/act result has `challenge` (bot check) or a login wall
appears, show a HUD notice "Pawn needs you in its tab (captcha/login)",
optionally run `browse handoff {tab, message, timeoutMs}` and continue when
you click Continue; on timeout answer `error` / `needs_human`.

### 5. Workflows and Watch me (`browse_flow`, `browse_demonstrate`)

Pawn's browser workflows (pawnai `docs/SKILLS.md#browser-workflows`) and the
portal's **Watch me** recorder also run on your desktop when you pick
**My browser**. The server-side reference is
`pawn_server/core/browser/workflows.py` (`run_browse_flow`) and
`pawn_server/core/browser/demonstrate.py` (`run_browse_demonstrate`); port
them, don't redesign them.

- `browse_flow` (args validated by `_validate_browse_flow`): fetch the
  workflow note like a recipe (`GET /v1/devices/{id}/recipes/{slug}` returns
  `kind`, `params`, `slots`, `run`), re-hash it (the workflow hash adds
  `kind`, `params`, `slots`, `run` to the four recipe keys), refuse a
  different hash, and keep your own approval list as for `browse_run`. Ops:
  `run` / `open` (tab at `start_url` limited to `origins`; setup script with
  a frozen `params` object in front; slot counts; `run` then does the steps),
  `write` / `click` / `read` on a slot by **name** (selectors only from the
  note; reads use the fixed `slot_read_code` script), `close`. A `write` with
  `submit` or a `click` sends: show your own confirmation as for `browse_act`.
- `ask` (page agents, `kind: page_agent`, pawnai `docs/SKILLS.md#page-agents`):
  port `_ask` in `workflows.py`. Reuse `tab` when `answer_state_code` still runs
  in it, else open a fresh tab with the setup script (`opened: true`, keep it);
  click `new_chat` when asked, wait for `ready`, take the baseline, write
  `text` into `input` with submit, then run the fixed `answer_code` script and
  answer `{tab, opened, new_chat?, read}`. It sends: confirm it like a submit.
- `browse_demonstrate` (`_validate_browse_demonstrate`): `record` opens a
  kept tab (`keepOpen: true`) at `url`, POSTs
  `{"phase": "recording", "tab", "url"}` to
  `POST /v1/devices/{id}/commands/{command_id}/progress`, then calls Browse
  `demonstrate {tab, message, timeoutSeconds}` and answers
  `{tab, url, started_url, steps, summary}`; a HUD notice "Pawn is watching:
  do the steps, then click Continue" stays up meanwhile. `pick` runs
  `pick_code(prompt, role, timeout)` in the tab (opening `url` first when no
  `tab` is given) and answers `{tab, pick}`; `close` closes the tab. Both
  wait for a person for minutes: run them off your command loop. Never send
  typed password values (Browse already blanks them).
- Advertise both only while the browser toggle is on and Browse is connected.

## Contract

These are copies of `pawnai/contracts/browse/*.json` (canonical there;
`scripts/sync-contracts.sh` in pawnai normally copies them to
`tests/contracts/`). Save them as `tests/contracts/browse/cases.json` and
`tests/contracts/browse/hash.json` and build the tests on them.

### `tests/contracts/browse/hash.json`

```json
{
  "rule": "sha256 hex of json.dumps({'script': script.strip(), 'start_url': start_url, 'origins': sorted(origins), 'read_only': bool(read_only)}, sort_keys=True) encoded as UTF-8 (Python json defaults: separators ', ' and ': ', ensure_ascii=True)",
  "forbidden_in_script": [
    "context.",
    "context[",
    "newPage",
    "browse.",
    "browser.",
    "files.",
    "handoff(",
    "demonstrate(",
    "network.",
    "pageConsole",
    "webmcp",
    "require(",
    "import("
  ],
  "recipe_endpoint": "GET /v1/devices/{device_id}/recipes/{slug} -> {slug, name, sha256, start_url, origins, read_only, id_field, steps, script}",
  "vector": {
    "script": "return await page.$$eval('tr.athing', rs => rs.map(tr => ({id: tr.id})));",
    "start_url": "https://news.ycombinator.com/",
    "origins": [
      "news.ycombinator.com"
    ],
    "read_only": true,
    "sha256": "52f8caa9380549a895e87666346e77667f9e14dc58aecb3ee7747e20e36a0e77"
  }
}
```

### `tests/contracts/browse/cases.json`

```json
{
  "about": "Browse device commands (pawnai docs/BROWSE.md). Canonical copy lives in pawnai/contracts/browse; scripts/sync-contracts.sh copies it. Never edit the copies. Every 'args' below is exactly what the device receives (already validated by the server); 'result' is what the device posts back with status ok.",
  "transport": {
    "receive": "GET /v1/devices/{device_id}/commands/stream (SSE, event: cmd, data {commands: [...]}) or GET .../commands/pending",
    "answer": "POST /v1/devices/{device_id}/commands/{command_id}/result {status: ok|denied|error, result: {...}, message: '...'}",
    "auth": "Authorization: Bearer <device_token>",
    "result_max_bytes": 200000,
    "capabilities": "advertise browse_read, browse_act, browse_run in PUT /v1/devices/{id} {capabilities: [...]} only while Browse is connected and the user lets Pawn use the browser"
  },
  "error_codes": {
    "browse_not_running": "Browse relay/extension not connected",
    "browse_error": "a Browse tool failed",
    "needs_human": "login, 2FA or captcha that nobody solved (handoff timed out)",
    "timeout": "the Browse call ran out of time",
    "bad_args": "args failed validation on the device",
    "too_large": "result over result_max_bytes",
    "unsupported": "tool not offered by this device",
    "bad_recipe": "recipe missing, malformed, or its script uses a forbidden name",
    "recipe_changed": "recipe hash differs from args.sha256",
    "not_approved": "recipe hash not approved on this device",
    "user_denied": "the user refused (send status 'denied' with this code)"
  },
  "commands": [
    {
      "tool": "browse_read",
      "args": {
        "op": "open",
        "max_chars": 2000,
        "url": "https://example.com",
        "allowed_origins": [
          "example.com"
        ],
        "text": true
      },
      "browse": "navigate {url, readOnly: true, allowedOrigins, group: 'pawn', waitUntil: 'load'} then execute page text",
      "result": {
        "op": "open",
        "tab": "474331441",
        "url": "https://example.com/",
        "title": "Example Domain",
        "status": 200,
        "text": "This domain is for use in documentation examples…",
        "chars": 917,
        "truncated": false
      }
    },
    {
      "tool": "browse_read",
      "args": {
        "op": "text",
        "tab": "474331441"
      },
      "result": {
        "op": "text",
        "tab": "474331441",
        "title": "Example Domain",
        "url": "https://example.com/",
        "text": "…",
        "chars": 917,
        "truncated": false
      }
    },
    {
      "tool": "browse_read",
      "args": {
        "op": "snapshot",
        "tab": "474331441",
        "max_chars": 4000
      },
      "browse": "snapshot {tab}",
      "result": {
        "op": "snapshot",
        "tab": "474331441",
        "outline": true,
        "text": "- heading \"Example Domain\" [level=1]\n- link \"Learn more\" [ref=e1]",
        "chars": 62,
        "truncated": false
      }
    },
    {
      "tool": "browse_read",
      "args": {
        "op": "close",
        "tab": "474331441"
      },
      "browse": "tabs {action: 'close', tab}",
      "result": {
        "op": "close",
        "tab": "474331441"
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "open",
        "after": "snapshot",
        "url": "https://en.wikipedia.org/wiki/Main_Page",
        "allowed_origins": [
          "en.wikipedia.org"
        ]
      },
      "browse": "navigate {url, readOnly: false, allowedOrigins, group: 'pawn'} then snapshot {tab, interactive: true}",
      "result": {
        "op": "open",
        "tab": "2056134798",
        "url": "https://en.wikipedia.org/wiki/Main_Page",
        "title": "Wikipedia, the free encyclopedia",
        "outline": true,
        "text": "- searchbox \"Search Wikipedia\" [ref=e1]\n- button \"Search\" [ref=e2]",
        "chars": 70,
        "truncated": false
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "fill",
        "tab": "2056134798",
        "after": "text",
        "ref": "e1",
        "value": "Hacker News",
        "submit": true
      },
      "browse": "fill {tab, ref|selector, value, submit} then execute page text",
      "confirm": "desktop: ask the user unless the tab's origin is pre-approved",
      "result": {
        "op": "fill",
        "tab": "2056134798",
        "url": "https://en.wikipedia.org/wiki/Hacker_News",
        "title": "Hacker News - Wikipedia",
        "done": {
          "submitted": true,
          "navigated": true
        },
        "text": "Hacker News (HN) is…",
        "chars": 7033,
        "truncated": true
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "click",
        "tab": "2056134798",
        "after": "snapshot",
        "ref": "e9"
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "type",
        "tab": "2056134798",
        "after": "snapshot",
        "ref": "e3",
        "text": "tv 55",
        "submit": true
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "press",
        "tab": "2056134798",
        "after": "snapshot",
        "key": "Enter"
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "select",
        "tab": "2056134798",
        "after": "snapshot",
        "ref": "e7",
        "value": "Price: low to high"
      }
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "scroll",
        "tab": "2056134798",
        "after": "snapshot",
        "to": "down"
      },
      "browse": "scroll {tab, deltaY: 800} (up: -800; top/bottom: {to})"
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "goto",
        "tab": "2056134798",
        "after": "snapshot",
        "url": "https://en.wikipedia.org/wiki/OpenCode"
      },
      "browse": "navigate {tab, url, waitUntil: 'load'}"
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "back",
        "tab": "2056134798",
        "after": "none"
      },
      "browse": "navigate {tab, action: 'back'}"
    },
    {
      "tool": "browse_act",
      "args": {
        "op": "wait",
        "tab": "2056134798",
        "after": "snapshot",
        "text": "Results",
        "ms": 2000
      },
      "browse": "wait_for {tab, text, timeout: ms}"
    },
    {
      "tool": "browse_run",
      "args": {
        "recipe": "hn-front-page",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "dry_run": false,
        "timeout_s": 60
      },
      "steps": [
        "GET /v1/devices/{id}/recipes/{recipe}",
        "recompute the hash (see hash); if it differs from args.sha256: error recipe_changed",
        "not a dry run: run only if the hash is in the device's own approved list, else ask the user (denied: user_denied)",
        "refuse scripts containing a forbidden name (bad_recipe)",
        "navigate {url: start_url, readOnly: read_only, allowedOrigins: [start host, ...origins], group: 'pawn'}",
        "execute {code: script, tab, timeoutMs: timeout_s*1000}",
        "always close the tab"
      ],
      "result": {
        "op": "run",
        "recipe": "hn-front-page",
        "sha256": "…",
        "dry_run": false,
        "url": "https://news.ycombinator.com/",
        "title": "Hacker News",
        "output": [
          {
            "id": "50736464",
            "title": "Post Quantum WireGuard…",
            "points": "286 points"
          }
        ]
      }
    },
    {
      "tool": "browse_run",
      "args": {
        "recipe": "hn-front-page",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "dry_run": true,
        "timeout_s": 60
      },
      "note": "dry run: someone is asking now (recipe_propose / recipe_run); no approval needed, but the device may still ask the user"
    }
  ]
}
```

## Done means

- Unit tests with a fake `browse` CLI (or a fake bridge): every contract
  `args` maps to the right Browse call; result shapes match `cases.json`;
  the hash vector matches; forbidden scripts are refused; tab ownership,
  toggle-off, confirmation deny/timeout and unknown-recipe paths answer
  `denied` / `user_denied`; output parsing handles `tab: N` + JSON + summary.
- Capabilities flip with the toggle and with Browse connected/disconnected.
- Manual check, with the toggle on and Browse running (ask the user to run it
  on the server, or with the shared API token):

  ```bash
  curl -s -H "Authorization: Bearer $PAWN_TOKEN" -H 'Content-Type: application/json' \
    -X POST https://nvidiasol.codref.org:4000/v1/devices/$DEVICE_ID/commands \
    -d '{"tool":"browse_read","args":{"op":"open","url":"https://example.com"}}'
  ```

  The response's `text` field shows what the agent would see. From Pawn's
  chat: "open example.com in my browser" (the agent passes
  `--device my-browser`).
- README / docs updated (toggle, confirmations, approved recipes file).
- Work on a branch; do not touch other repos.
