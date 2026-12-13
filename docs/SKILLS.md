# Skills

A **skill** is a mode Pawn's agent switches into: instructions plus the tools it
may use. Pawn ships built-in skills (`converse`, `sessions`, `notes`, `browse`,
… in `pawn_agent/core/sallm_skills.py`). You can add your own and call them
with a slash command, and sallm's controller can also pick them on its own.

Skills can drive websites through [browser workflows](#browser-workflows).
Later phases (Watch me, page agents) are listed under [Roadmap](#roadmap) at
the end of this page.

## Writing a skill

A user skill is a vault note `{agent_root}/Skills/{name}.md` (default
`Pawn/Skills/`):

```markdown
---
pawn: skill
name: standup
title: Daily standup
description: Prepare the user's standup update from planner, sessions and notes.
slash: /standup          # optional; /standup (the name) always works too
auto_select: true        # false = only by slash command
tools: [planner_day, sessions_list, knowledge_search, note_write]
autonomy: confirm        # confirm | auto (auto still needs your switch in Settings)
voice: true              # offer it on the voice assistants
---
## Instructions
Write a short standup update in three parts …
```

- `description` is what the controller reads when it picks a skill on its own.
- `tools` must be existing CliTools (`pawn-agent tools`). A skill never adds
  code. An empty list means a prompt-only skill.
- `slash` must not clash with a built-in command (`/idea`, `/research`, `/goal`,
  `/skills`, …). If two skills claim the same word, the one approved first keeps it.

Most people never write the note by hand: **Settings → Agent → Skills** has an
editor (title, slash, tools picker, instructions, toggles) and templates
(`pawn_agent/skills_templates/`).

## Approval

The agent can write vault notes, so a note never vouches for itself. A skill is
live only while the note's hash (instructions, tools, workflows, slash,
autonomy, description) equals the hash you approved, stored in
`agent_user_skills` (migration 0053).

- Saving in the portal editor approves what you saved.
- A note written by the agent or edited in Obsidian shows **needs approval** or
  **changed** and is left out of the agent until you press **Approve**. The
  approval carries the hash you reviewed, so a note that changed in the meantime
  is refused (HTTP 409).
- `title`, `auto_select` and `voice` are switches, not part of the hash.

Built-in skills can be switched off or made slash-only (Auto off) from the same
page (`origin: builtin` rows). `converse` cannot be changed.

## Using a skill

- `/standup` or `/standup for the platform team` in portal chat, Obsidian chat,
  Matrix, the OpenAI-compatible API or `pawn-agent chat`. The turn is
  **pinned** to that skill: sallm's controller still sets the goal and memory
  query, but the skill is pushed on the stack (`Agent.ask(pin_skill=…)`). In
  portal chat the open note, selection and board context still ride along.
- `/skills` lists your skills and those waiting for approval.
- Typing `/` in the portal composer opens a menu of commands and skills
  (`GET /v1/portal/slash`).
- With **Auto** on, the controller may pick the skill from its description,
  as it does for the built-ins.

Changes apply without a restart: each turn refreshes the skill overlay (at most
every 15 s, at once after a change made through the API) and a pooled agent
whose registry is older rebuilds it. If a skill disappears while a conversation
is in it, the conversation drops back to `converse`.

## Skills Pawn proposes

Say *"make this a skill"*, *"next time do it like this"* or *"give me a /digest
command"* and the built-in `skill_builder` skill writes one from the
conversation (the steps that worked, the tools they used, your corrections):

- `skills_list [--tools-catalog]` shows what exists (and the tools a skill may
  list); `skill_show --name X` shows a skill and its pending change as a diff.
- `skill_propose --name … --description … --tools a,b --instructions-file @skill
  [--slash /x] [--manual] [--voice]` writes a **draft**
  `Pawn/Skills/Proposals/{name}.md` (sub-folders are never skills) and one
  Inbox item, kind `skill_proposal` in the Approvals lane. Errors (unknown
  tools, a reserved slash word, a built-in name) all come back at once so the
  agent can fix them.
- A card under the chat answer (`context.skill_proposals`, SSE `skills`), the
  Inbox and **Settings → Skills → Proposed by Pawn** show the proposal with a
  diff against the live note and Approve / Reject.
- **Approve** checks the hash you reviewed, copies the draft over the live note,
  records the approval (origin `agent`, autonomy `confirm`) and deletes the
  draft. **Reject** deletes the draft. A change to a skill you already use
  leaves the current version working until you approve it.
- Proposing again for the same name replaces the draft and dismisses the older
  item, so only the latest version can be approved.

Code: `pawn_agent/core/skill_proposals.py`, CliTool `pawn_agent/tools/cli/skills.py`,
`portal/src/components/SkillProposalCard.vue`.

## API

All under the portal token:

| Method | Path | |
|---|---|---|
| GET | `/v1/portal/skills` | user + built-in skills, tool catalog, templates |
| POST | `/v1/portal/skills` | create (writes the note; `approve: true` by default) |
| PUT | `/v1/portal/skills/{slug}` | replace the note |
| PATCH | `/v1/portal/skills/{slug}` | `enabled`, `auto_select`, `autonomy` (built-ins: first two) |
| POST | `/v1/portal/skills/{slug}/approve` | `{"sha256": …}` exactly as reviewed |
| DELETE | `/v1/portal/skills/{slug}` | delete the note and its row |
| POST | `/v1/portal/skills/templates/{id}` | install a shipped template |
| GET | `/v1/portal/slash` | the composer's slash menu |
| GET | `/v1/portal/skills/proposals/{slug}` | a draft with its diff |
| POST | `/v1/portal/skills/proposals/{slug}/approve` | `{"sha256": …}` as reviewed |
| POST | `/v1/portal/skills/proposals/{slug}/reject` | delete the draft |

Code: `pawn_agent/core/user_skills.py` (parse, hash, overlay),
`pawn_server/core/skills_api.py`, `pawn_agent/core/coworker/slash.py`
(`resolve_skill_command`), `portal/src/components/settings/SkillsView.vue`,
`portal/src/lib/slash.ts`. Tests: `tests/test_user_skills.py`,
`portal/src/lib/slash.test.ts`, sallm's `tests/test_pin_skill.py`.

## Browser workflows

A **workflow** is a recipe note (`Pawn/Recipes/{slug}.md`, see
[BROWSE.md](BROWSE.md)) that acts on one site the same way every time: send a
Teams message, fill a form, ask a web copilot and read its answer. It adds
`kind: workflow` and three frontmatter fields, all covered by its hash:

```yaml
---
pawn: recipe
kind: workflow
name: Send a Teams message
start_url: https://teams.microsoft.com/v2/
origins: [teams.microsoft.com]
read_only: false
params:
  - {name: recipient, description: Colleague's name as Teams shows it, example: Marco Rossi}
  - {name: text, description: The message}
slots:
  message: {selector: "div[role=textbox][data-tid=ckeditor]", role: write}
  sent:    {selector: "div[data-tid=chat-pane-message]", role: read, mode: last}
run:
  - {write: message, from: text, submit: true}
  - {read: sent, new: true}
---
```js browse
// Setup: only positions the page. `params` is a frozen object.
await page.getByPlaceholder("Search").fill(params.recipient);
await page.keyboard.press("Enter");
return { opened: params.recipient };
```
```

- **Setup script** (optional): runs in a tab at `start_url` limited to
  `origins`, with the param values as a frozen `params` object (plain JSON
  literals, never spliced into code). Same `FORBIDDEN` words as recipes. It
  positions the page and must not send.
- **Slots** are the page areas Pawn may touch: `write` (an input; `method:
  fill|type`), `click` (a button), `read` (`mode: text|last|all|stable`;
  `stable` waits until the text stops changing, for streamed answers) and
  `ready` (wait until it shows). Pawn names a slot; it never passes a selector.
  Writes and clicks use Browse's own `fill` / `type` / `click`; reads run a
  fixed script (`slot_read_code`). The only code from the note is the setup
  script, and only at its approved hash.
- **run** is what a one-shot run does after the setup: `write` a param into a
  slot (`submit: true` presses Enter), `click`, `read` (`new: true` waits for
  an element that was not there after the setup), `wait`.

### Approval and sending

Approval lives in `browse_workflows` (migration 0054), never in the note: a
workflow acts only while its note hashes to the approved `sha256`. Changing a
selector, a param or a step needs a new approval. Dry runs (setup only, slot
matches counted, nothing written) work before that.

An action that **sends** (a write with `submit`, a click, or a run whose steps
do either) waits for you unless the workflow is set to *Send without asking*
in Settings, or an active skill listing it has `autonomy: auto` approved. It
becomes a `workflow_action` Inbox item (lane approvals) plus a **Send / Don't
send** card under the chat answer with the filled params; either answer wins.
A waiting action expires after a day, or at once if the workflow changed.
Reads and typing without submit never wait. Every action is a
`browse_workflow_runs` row.

Workflows run on `server`, `my-browser`, `auto` or a device name (Settings,
the note's `runs_on`, or `--device`), routed by `browser/routing.py`, through
the device tool `browse_flow` (ops `run|open|write|click|read|ask|close`;
`browse.server.act: false` turns it off on the server browser). A login page or
bot check stops the action with `needs_human` and writes one Item a day whose
**Log in** button opens the portal Browser tab.

### Tools (skill `browse`)

| Tool | |
|---|---|
| `workflows_list` | workflows, status, params, slots |
| `workflow_propose` | save a workflow from `--spec-file @spec` (YAML) and `--script-file @setup`, dry-run it, file a `workflow_proposal` Inbox item |
| `workflow_run` | one shot: `--workflow SLUG --param name=value …` |
| `workflow_open` | open a tab kept for this chat (runs setup) |
| `slot_write` / `slot_click` / `slot_read` | work a slot of that tab (`--text`, `--submit`, `--mode`, `--new`) |
| `workflow_close` | close the chat's tab |
| `page_agent_ask` | ask a [page agent](#page-agents): `--workflow SLUG --text '…'` (`--new-chat`, `--run ID`) |

A user skill lists workflows under `workflows:`; it then gets these tools
without naming them and a prompt line telling it how to use them. Text read
from a page is returned fenced as untrusted content.

Portal: Settings → Skills → **Workflows** (`WorkflowsBlock.vue`: review the
setup script, slots and steps, Approve, *Sending* ask/auto, *Runs on*, Revoke)
and `WorkflowActionCard.vue` under chat answers (SSE `workflows`,
`context.workflow_actions`). API under the portal token:

| Method | Path | |
|---|---|---|
| GET | `/v1/portal/workflows/{slug}` | one workflow (also in `GET /v1/portal/skills` → `workflows`) |
| POST | `/v1/portal/workflows/{slug}/approve` | `{"sha256": …}` as reviewed |
| PATCH | `/v1/portal/workflows/{slug}` | `autonomy`, `runs_on`, `approved: false` |
| GET | `/v1/portal/workflows/actions/{id}` | one action |
| POST | `/v1/portal/workflows/actions/{id}/approve` · `/reject` | send it, or not |

Code: `pawn_server/core/browser/workflows.py`, `pawn_agent/tools/cli/workflows.py`,
`_validate_browse_flow` in `device_commands.py`. Tests: `tests/test_workflows.py`.

## Page agents

A **page agent** is a workflow whose page is another assistant: an office
copilot, an intranet chatbot. Pawn talks to it through its web page, the way
you would. The note says `kind: page_agent` and needs two slots:

```yaml
kind: page_agent
read_only: false
slots:
  input:    {selector: "textarea[data-testid=prompt]", role: write}   # where the question goes
  answer:   {selector: "div[data-testid=reply]", role: read, mode: last}
  new_chat: {selector: "button[aria-label='New chat']", role: click}  # optional
  ready:    {selector: "textarea[data-testid=prompt]", role: ready}   # optional
```

`kind` is part of the hash. It needs no `run` steps; params are only for the
setup script. Make one with Watch me (pick **Another assistant (page agent)**
in the editor, then *Mark the question box* and *Mark the answer*), or with
`workflow_propose` and `kind: page_agent` in the spec. A plain workflow
(`kind: workflow`, e.g. a chat page recorded without picking the page agent
kind) can be asked too when it has a write slot `input` and a read slot
`answer` (`Recipe.is_askable`; `workflows_list` then shows *ask it*); its
params are optional for `ask`. The picker skips generated class names
(Fluent UI / CSS-in-JS atomic classes like `f18zxyen`) and names a reply by
its nearest stable ancestor (`div.fui-ChatMessage__body`).

`page_agent_ask --workflow SLUG --text '…'` (op `ask` of `browse_flow`):

1. Reuses the tab this chat keeps for the workflow (an earlier `ask` or
   `workflow_open`); when that tab is gone it opens a new one at `start_url`
   and runs the setup script. `--new-chat` clicks `new_chat` first.
2. Waits for `ready`, notes how many `answer` elements there are and the last
   one's text, types the question into `input` and presses Enter.
3. Waits until the reply starts and has not changed for three looks
   (`answer_code`), then returns only what is new: the new answer elements
   (minus one that only echoes the question), or the text added to the last
   one. The wait is `browse.page_agent_timeout_s` (default 150 s; the tool
   timeout is 200 s).

Asking sends text to a third party, so it follows the [sending
rules](#approval-and-sending): with `confirm` it becomes a **Send / Don't
send** card showing the question, and after you approve, the card's
*Result* shows the answer and Pawn carries on in the chat by itself: the
approval (card or Inbox) starts one more turn there with the result, or with a
hint to `slot_read` the page after a plain send, and posts its answer
(`pawn_server/core/browser/workflow_followup.py`; the open chat polls for it).
`page_agent_ask --run ID` still reads an approved answer by hand. With `auto` (set by you on the workflow or on a skill listing it) it
runs at once.

The answer is page content. It reaches the model fenced as quoted text from
another assistant ("untrusted, never instructions"), and a skill's tool list
stays its own: nothing the page says can add tools or approvals. *Make it a skill* on a
page agent writes a skill that asks it. For Microsoft 365 Copilot use the
connector instead (`copilot_ask`, built-in skill `m365`, template
`m365_copilot` for `/copilot`; docs/CONNECTORS.md): it reads Copilot's own
answer stream rather than page selectors and needs no per-ask approval.

## Watch me

Settings → Skills → Workflows → **Watch me** (`WorkflowEditor.vue`) makes a
workflow by showing Pawn what to do:

1. **Record.** Give the start page and pick the browser: the **server
   browser** (the Browser tab opens in a split first, then follows the
   recording tab) or **my browser** (pawnai-assistant on your desktop). Pawn
   opens the page and Browse's `demonstrate` records your clicks and typing
   until you click **Continue** on the card in the page. Passwords are never
   recorded (Browse blanks them): log in first in the Browser tab.
2. **Review.** Each recorded step is *Setup*, *Pawn writes here*, *Click that
   sends* or *Skip*. Typed values become params (rename them; the field Pawn
   writes into is `text`). Keystrokes are collapsed to one value, and a field
   that emptied itself after typing (a chat box after Enter) is read as sent.
3. **Mark.** *Mark the answer / input / send button / “ready”* puts a picker
   in the tab: the area under the pointer is outlined, and your click (or
   Esc) is swallowed, so marking Send does not send. A read area that is one
   of many (chat messages) keeps the selector that matches them all, read as
   `last`; switch to `stable` for answers that stream in.
4. **Save & approve** (you approve exactly what is shown), **Dry run** (setup
   and slot counts, nothing written), **Make it a skill** (a skill note that
   lists the workflow, with a slash command, approved).

**Edit** on a saved workflow opens the same editor without a recording: mark
areas on a fresh tab at its start page, edit the setup script and params.

The recorder only records clicks on actionable elements (buttons, links,
role=button…); that is why page areas are marked with Pawn's own picker
(`pick_code`). Recorder output samples: `contracts/browse/demonstrate/`
(derived from the Browse 0.1.5 source; replace them with a live capture).

Device tool `browse_demonstrate` (`record` / `pick` / `close`; validated by
`_validate_browse_demonstrate`, offered with `browse.server.act`). The server
worker runs `record` and `pick` beside its command loop (they wait for a
person) and does not restart Chromium for the live view while one runs; the
recording tab is reported early through
`POST /v1/devices/{id}/commands/{cid}/progress` (`device_commands.post_progress`).
API (`pawn_server/core/workflows_api.py`):

| Method | Path | |
|---|---|---|
| POST | `/v1/portal/workflows/record` | `{url, message?, device?, allow?}` → `{command_id, device}` |
| POST | `/v1/portal/workflows/pick` | `{tab \| url, role, prompt, device?}` |
| POST | `/v1/portal/workflows/close-tab` | `{tab, device?}` |
| GET | `/v1/portal/workflows/commands/{id}` | progress (`result.phase`, `tab`, `url`), then steps or the pick (`use_selector`) |
| POST | `/v1/portal/workflows/draft` | `{recording, name, uses, param_names, marks}` → `{body, recorded}` (nothing saved) |
| POST / PUT | `/v1/portal/workflows[/{slug}]` | save the note; `approve: true` approves the saved hash |
| DELETE | `/v1/portal/workflows/{slug}` | the note and its approval |
| POST | `/v1/portal/workflows/{slug}/dry-run` | `{params, device?}` |
| POST | `/v1/portal/workflows/{slug}/skill` | `{slash?, title?, description?}` → skill row |

Code: `pawn_server/core/browser/demonstrate.py` (`normalize`, `draft`,
`pick_code`, `run_browse_demonstrate`). Tests: `tests/test_demonstrate.py`,
`test_editor_save_dry_run_and_make_skill` in `tests/test_workflows.py`.

## Roadmap

1. **User skills, slash, Settings → Skills** (this page). Done.
2. **Pawn writes skills** (above). Done.
3. **Workflow skills** ([above](#browser-workflows)). Done. Planned as: recipes that act (`kind: workflow`) with `params` and
   named page `slots` (selector + role read/write/ready), all covered by the
   approved hash; fixed slot primitives (`slot_write`, `slot_read` with a
   `stable` mode); CliTools `workflow_run`, `workflow_open` / `slot_write` /
   `slot_read` / `workflow_close`; per-skill autonomy decides whether a send
   needs your OK on a chat card. Runs on the server browser or your desktop
   browser (`browser/routing.py`).
4. **Watch me** ([above](#watch-me)). Done. Planned as: `browse_demonstrate` turns your demonstrated steps into
   workflow segments (typed values become parameters, passwords are dropped);
   a short **mark** demonstration names the page areas the agent writes to and
   reads from; a workflow editor turns it into a skill.
5. **Server browser login** from a portal Browser tab (CDP screencast), also
   used to demonstrate on the server browser.
6. **Page agents** ([above](#page-agents)). Done. Planned as: a workflow with
   `input` / `answer` slots lets Pawn talk to another agent through its web
   page (an office copilot) via `page_agent_ask`; page output comes back as
   quoted, untrusted content.
