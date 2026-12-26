# Plan: Quality loop (flag, diagnose, repair)

Status, 2026-12-26: phases 0 and 1 are built (`docs/QUALITY.md`). Phases 2-4 are
not. Decision: **local first**. No cloud backend for now, so OpenCode Go in
phase 3 stays off the table until phase 1 data shows it is needed.

Phase 1 differs from the text below in four points: evidence is written directly
instead of buffered; an issue is `open`, `fixed` or `dismissed` until diagnosis
exists; the badge counts issues you have not seen; System chats refuse models
that are not local.

Pawn should notice its own bad answers, let the user flag the rest with one
click, find out why they happened, and propose the fix. The user approves every
change.

## Why

The example that started this is a portal chat ("create a memo", model
`ollama@neutrino-2:latest`). The whole answer was:

```
{"name"""note_read","args":{"path":"Pawn/Library/2026/….md"}}
```

What was found on 2026-12-26:

| Fact | Consequence |
|---|---|
| `read_calls` (sallm) looks for a call only after a `run` fence, `<tool_call>`, `<function=` or Gemma's tokens. A bare JSON call is missed **even when it is valid JSON**. | No call runs, no retry is asked for, and the raw text becomes the answer. |
| `_parse_json_call` reads `arguments` and `parameters`, not `args`. | A tagged call that uses `args` would run without its arguments. |
| The run is stored as `completed`. | Nothing in Pawn knows it failed. |
| Rejected and nudged steps are only written to the log. `usage_tool_calls` has names and sizes, no content. | The evidence is gone when someone looks. |
| About 20 of 828 assistant messages in the portal are empty or contain raw tool syntax (rough text search, some may be false hits). | It is not a one-off. |
| Of the 130 runs in the week of 21 December, 13 came from the portal; 74 were pulses and 32 the coworker. | Most turns have no reader. A flag button alone would miss them. |

## Principles

- **Useful without AI.** Flags, evidence and automatic checks come first and
  cost no model time.
- **One issue, many flags.** The same failure raises a counter; it does not
  open another chat.
- **Most bad answers are not code bugs.** A preference, a weak model, a missing
  tool and a parser bug need different fixes. Only the last goes to a coding
  agent.
- **Local by default.** A flagged chat can hold notes, transcripts and page
  text. It never leaves the machine as is.
- **Pawn proposes, the user applies.** Nothing commits, pushes, merges or
  restarts by itself.
- **The quality score is a report, never a target.** An agent that optimises
  its own score learns to hide failures (seen in the Darwin Gödel Machine).

## Flow

```
flag button / /flag ─┐
automatic checks ────┴─> issue (one System chat) ─> diagnosis (local, at night)
                                                        │
      ┌──────────────┬──────────────────┬───────────────┴──┐
  preference     model/setting    missing capability     code bug
      │              │                  │                  │
 About me /      suggested          Ideas note       OpenCode in a sandbox
 skill proposal  setting                              ─> diff ─> Apply
```

## Phase 0: fix the parser (`sallm-agent`)

In `src/sallm/tools/calls.py` and `runner.py`:

1. Read a bare JSON call when the **whole reply** (alone or in a `json` fence)
   is one object or a list of objects **and** the name is a registered tool.
   Both conditions are needed, so an answer that is meant to be JSON stays an
   answer.
2. Accept `args` next to `arguments` and `parameters`.
3. JSON that names a registered tool but does not parse (the example) is not
   guessed at. It gets a new shape, `json_broken`, which makes `repaired` true
   and so triggers the existing single retry nudge.
4. Add the example, the valid variants and two real JSON answers to
   `tests/fixtures/tool_calls.json`.

Done when: the example text leads to a nudge, the valid variants run, and the
two JSON answers come through unchanged.

## Phase 1: flags, evidence, checks, System chats

### Evidence

`quality_turns`, one row per agent turn, written next to `record_tool_calls` in
`pawn_agent/core/sallm_session.py`. That is the only place that sees
`result["steps"]` for every source (portal, voice, pulses, coworker). A turn that
raises never gets there, so `run_agent_turn` records those, with the error and
without steps.

- Steps: raw reply, nudge, tool calls with arguments and output (trimmed to
  4 kB each), `stopped`, final answer.
- Turn: prompt, model, profile, `native_tools`, skill, source, conversation.
- Versions: git commit and dirty flag of Pawn and sallm, read once at start.

Rows are deleted after 14 days unless an issue uses them. Deleting a chat
deletes its evidence too; the issue keeps its counter and diagnosis. Writes are
buffered and never fail a turn, like the usage ledger.

### Automatic checks

Rules on the finished turn, no model:

| Check | Fires when |
|---|---|
| `tool_syntax` | the answer contains a tool call `read_calls` recognises |
| `malformed` | a retry nudge was needed (counted; opens an issue only if the retry failed) |
| `empty` | no answer text and the user did not press Stop |
| `step_limit` | `stopped == "max_steps"` |
| `tool_failing` | the same tool failed twice and its last call failed |
| `run_failed` | the run raised; grouped by error class |

The fingerprint is `check : tool or error class`. The models seen are listed on
the issue, because "only on neutrino-2" is already half a diagnosis.

### Flagging

- A flag icon next to **Copy** in the message actions of `ChatPanel.vue`. One
  click saves. A small popover then offers a reason and a note, both optional:
  *Broken output, Wrong, Didn't do it, Wrong tool, Other*.
- Click again to remove the flag. `/flag [note]` flags the last answer and runs
  no model turn (same path as `/archive`).
- A flag on a turn an automatic check already caught joins that issue. Any
  other flag opens its own issue; **Merge into…** joins two by hand.
- Turns older than the evidence window can still be flagged. The issue says
  that steps are missing.

### System chats

An issue is a normal `portal_chats` row with `origin: {kind: "quality", ref:
issue_id}`, so tabs, side chat and model picker work as they are.

- The sidebar gets one collapsed **System** node at the bottom. These chats are
  left out of folders, tags, counts and auto-naming.
- The badge counts issues that need the user, not all issues.
- A card at the top of the chat shows what happened, count, models, first and
  last seen, the steps, and the actions: *Dismiss, Merge, Copy brief, Open
  original chat*. The card reads the issue from the API; evidence is never
  copied into messages.
- When the user writes in the chat, `_origin_context` adds an issue digest,
  fenced as untrusted text.
- About me must not learn from these chats ("you always get this wrong" is not
  a fact about the user).

Issue status: `open → diagnosed → proposed → applied → fixed`, or `dismissed`.
An issue that returns on a newer version reopens. A dismissed fingerprint needs
five new hits to come back.

### Data and API

Migration `0065_quality`:

- `quality_turns`: as above, key `run_id`, `keep` flag.
- `quality_flags`: `message_id`, `run_id`, `issue_id`, `reason`, `note`,
  `surface` (`portal` | `slash` | `check`).
- `quality_issues`: `fingerprint`, `title`, `status`, `cause`, `diagnosis`,
  `count`, `models`, `first_seen`, `last_seen`, `applied_version`, `chat_id`.

Routes under `/v1/portal/quality`: `POST|DELETE /flags`, `GET /issues`,
`GET /issues/{id}`, `POST /issues/{id}/dismiss|merge`, `GET /issues/{id}/brief`.
CLI: `pawn-server quality issues|show|brief`. Code: `pawn_agent/core/quality/`
(record, checks, issues) and `pawn_server/core/quality_api.py`.

**Copy brief** gives a Markdown brief to paste into any coding tool, so the
loop can already be closed by hand after this phase. It contains the raw
evidence, and the button says so.

Done when: flagging the example chat takes one click, a second identical
failure raises the counter, and a pulse turn with an empty answer appears under
System with nobody watching.

## Phase 2: local diagnosis and non-code fixes

Night job `quality`, inside the existing night budget, at most five issues per
night, plus a **Diagnose now** button.

1. **Replay.** Run the turn three times on the same model and three times on
   the background model (or another one when they are the same), in a throwaway
   sallm session. A tool call that matches a recorded one returns the recorded
   output. Other calls run only if the tool is on a fixed read-only list;
   anything else answers "not available in replay". No writes, no browser, no
   messages. Memory and context can differ from the original turn, so a replay
   is a hint, not proof.
2. **Rules.** Fails on every model: code, prompt or tool. Fails on one model
   only: model or setting. Never fails again: random, watch the counter.
3. **Model.** The background model gets the evidence, the replay result and the
   rule's guess, and returns `cause`, `confidence`, the step that shows it, and
   one paragraph. With low confidence the issue asks the user instead of
   proposing anything.

| Cause | Outcome | Reuses |
|---|---|---|
| `preference` | fact or skill change to approve | About me, `skill_propose` |
| `prompt_or_skill` | skill change, or code bug for a built-in skill | `skill_propose` |
| `model` | suggested setting (`native_tools`, hide model, other model), with a link to it | Settings |
| `missing_capability` | idea note with links to the chats | `Ideas/` |
| `external` | none; the message says what was down | — |
| `code` | repair (phase 3), Copy brief until then | — |

Flags without a check are grouped here by embedding similarity, as a
suggestion to merge, never automatically.

Done when: on 20 real issues labelled by the user, the cause is right in at
least 14. Below that, keep diagnosis as a hint and do not start phase 3.

## Phase 3: repair with OpenCode

**Start only if** two weeks of phase 1 data show at least five separate issues
whose cause is code. Otherwise Copy brief is enough.

### Steps

1. **Brief.** The background model writes a made-up reproduction: same failure,
   invented names, paths and text. A check in code rejects the brief if it
   shares a name, path, URL or longer run of words with the evidence. The user
   reads it and presses **Send**.
2. **Test.** OpenCode, in fresh clones of both repos, writes only a test. Pawn
   runs it; it must fail.
3. **Patch.** A second session gets the brief and the test and writes the fix.
   The test file is frozen: a patch that touches it is rejected.
4. **Check.** Pawn, not the agent, runs the new test and the full suites, and
   compares them with a baseline from the untouched clone. A new failure is run
   again alone before it counts.
5. **Review.** The issue shows the diff per repo, the test, the results and the
   usage. **Apply** runs `git apply --check`, then applies to the working tree
   of `main`, uncommitted. It refuses when a touched file has local changes.
   The user commits and restarts.

One repair at a time, 20 minutes and one retry at most, then the issue goes
back to the user with what was tried.

Never patched automatically (brief only): migrations, dependencies and lock
files, sharing, authentication, backups, and the quality module itself.

### Sandbox

OpenCode's own permission rules are not a boundary: in 1.14.20 the default
`build` agent allows everything except leaving the folder, which it asks about.
Both the agent and the tests run under `bwrap`.

Tried on 2026-12-26 with clones of both repos, the `.venv` mounted read-only
and `PYTHONPATH` pointing at the clones:

- both packages load from the clones, although sallm is installed as editable;
- `pawnai.yaml` and `~/.ssh` do not exist inside, and there is no network;
- the full Pawn suite takes 2 minutes in one process, 15 seconds as four
  parallel parts;
- the baseline is not green. Three tests fail on `main` too
  (`test_cli_queue_stats` and two in `test_sallm_registry.py`), one fails only
  in the sandbox (`test_inbox_lists_open_items`), and two failed in one run and
  passed in another (`test_browser_live.py`, `test_shares.py`). Hence the
  baseline comparison and the second run.

Still to try: the agent needs the model API and nothing else. Idea: keep the
network off and pass one Unix socket to a small proxy on the host that connects
only to `opencode.ai` (or to local Ollama). If OpenCode cannot work through it,
phase 3 needs another design, so **this is tested first**.

Clones live in `{state_dir}/quality/work/` with the latest commit only and are
deleted after the repair. No git worktrees.

### Backends

| Order | Backend | Notes |
|---|---|---|
| 1 | OpenCode + OpenCode Go | key already on this machine; $10 a month with 5-hour, weekly and monthly caps |
| 2 | OpenCode + local model | `bonsai-2:27b` (8 GB) fits one 16 GB card; `qwen4:35b-a3b` (37 GB) is larger than both cards together |
| 3 | Copy brief | always works |

When Go hits its cap the repair waits for the next window; the local model is
used only if chosen in Settings. "Use balance" stays off on the Go account, so
a loop cannot spend more than the plan.

Models are an allowlist in config. `beam-contributor` and
`iceman-contributor-free` are refused because they train on requests. Go lists
0 days of retention for most paid models, but 30 or more for Claude Haiku, GPT,
Grok and Gemini.

**Choosing the model:** build a small bench from past bugs in both repos (for
example sallm `82d9bf0`): check out the parent commit, give the agent a brief,
and run the test from the real fix. Five to ten cases are enough to see whether
a local model can do this at all.

OpenCode is pinned to the version the bench ran on. The online docs already
describe v2, where permission rules are written differently.

Done when: the bench runs end to end and one real issue goes from flag to an
applied patch.

## Phase 4: looking back

- **Weekly note**, part of the weekly review: issues fixed, issues that came
  back, and at most three suggested features, each with the chats that asked
  for it. Suggestions become idea notes.
- **Quality per model** in Usage & analytics: share of turns with a flag or a
  failed check, per model and source, only above 30 turns. This helps to pick
  the default model.
- **Regression set:** every fixed issue keeps its made-up reproduction. A
  command replays them after a model or prompt change.

## Risks

| Risk | Answer |
|---|---|
| Private text reaches a cloud model | made-up reproduction, check in code, user reads and sends it |
| Text from a web page steers the coding agent | the agent never sees the evidence, only the brief; sandbox; user reads the diff |
| The source code itself goes to OpenCode Go | unavoidable with that backend; choose the local one to avoid it |
| The Go key is readable inside the sandbox | the only exit is `opencode.ai`; the plan's caps limit the damage |
| The agent writes a test that proves nothing | test first, must fail, frozen, shown next to the patch |
| Too many issues | one chat per fingerprint, badge only for issues that need the user |
| Night GPU time | five issues per night inside the existing budget |

## Config

```yaml
quality:
  enabled: true
  evidence_days: 14
  checks: [tool_syntax, malformed, empty, step_limit, tool_failing, run_failed]
  diagnose:
    enabled: false        # phase 2
    max_per_night: 5
  repair:
    enabled: false        # phase 3
    backend: opencode-go  # opencode-go | opencode-local | brief
    models: []            # allowlist, filled from the bench
    timeout_minutes: 20
```

## Tests

`tests/test_quality.py`: each check on good and bad turns, fingerprints, reopen
and dismiss rules, evidence deleted with the chat, nothing learned by About me,
and shares that contain no flag or evidence. Later: replay never runs a writing
tool, the brief check finds copied text, Apply refuses changed files, frozen
and forbidden paths are rejected. Portal: `/flag` parsing and the System node.

## Decisions for the user

The plan assumes the first option in each case.

1. **What may go to OpenCode Go?** A made-up reproduction plus the source code,
   or nothing (local model only).
2. **Do background turns count?** Yes, pulses and coworker runs are checked
   too, or only chats.
3. **Where does Apply write?** Uncommitted on `main`, or a patch file only.

## Not included

Automatic merging or restarting, fine-tuning on flagged chats, rating every
answer with a model, thumbs up, and flagging by voice.
