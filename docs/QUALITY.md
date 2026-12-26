# Answer quality

Pawn keeps the evidence of each agent turn for a while, checks it for broken
answers, and lets you flag the rest. Each kind of failure becomes one issue with
its own chat under **System** at the bottom of the chat sidebar.

This is the information-gathering part of `docs/plans/QUALITY_LOOP.md`. Nothing
here diagnoses or repairs by itself.

Setup: `alembic upgrade head` (migration 0065), restart `pawn-server`, `make portal`.

## Flags

- The flag under an answer saves with one click. The panel then takes an
  optional reason (Broken output, Wrong, Didn't do it, Wrong tool, Other) and a
  note. **Remove flag** takes it back.
- `/flag [what went wrong]` flags the last answer. No model turn is started.
- A red flag you did not set means an automatic check caught that answer.
- A flag on a turn that a check caught joins that issue. Any other flag opens
  its own.

## Automatic checks

Rules without a model, run on every finished agent turn from any source
(portal, voice, Matrix, pulses, coworker):

| Check | Fires when |
|---|---|
| `tool_syntax` | the answer contains a call to one of Pawn's tools |
| `malformed` | the model gave up after a malformed tool call |
| `empty` | the answer has no text |
| `step_limit` | the turn reached `max_steps` |
| `tool_failing` | a tool failed at least twice and its last call failed |
| `run_failed` | the turn raised an error (not when it was stopped) |

The same failure raises the counter of its issue. The issue lists the models it
was seen on.

## Issues

The card at the top of a System chat shows the count, models, the recorded
steps of the latest turns and a link to the original answer.

- **Mark fixed**: the issue opens again if it happens in a server started after
  that moment, and says that it came back.
- **Dismiss**: it returns after five more hits, or when you flag it.
- **Merge into…**: moves the hits and the discussion; later hits follow.
- **Copy brief**: the evidence as Markdown, for a coding tool. It contains text
  from your chats and notes as it is.

You can ask Pawn about the issue in the chat. The first turn gets the evidence,
marked as data that must not be followed as instructions. System chats:

- only run on local models (`quality.local_only`): a model whose address is not
  this machine or a private network is refused. A local server that forwards to
  a cloud model still counts as local;
- are left out of folders, counts and automatic naming;
- never teach About me anything, and Pawn's own notes do not read them.

## What is kept

`quality_turns` holds the prompt, raw replies, tool calls with trimmed output,
the answer, model, skill and code versions. Turns that belong to no issue are
deleted after `evidence_days`. Deleting a chat deletes its evidence and flags;
issues that only it had go away, others keep their counter. Shares never contain
flags or evidence. Recording errors are logged and never fail a turn.

## Config

```yaml
agent:
  quality:
    enabled: true
    evidence_days: 14     # 0 = forever
    local_only: true
    checks: [tool_syntax, malformed, empty, step_limit, tool_failing, run_failed]
```

An empty `checks` list leaves only your own flags. The first three are also in
Settings → Portal.

## CLI and API

`pawn-server quality list [--all]`, `brief F-3A9C`, `status F-3A9C fixed`.

Under `/v1/portal/quality`: `GET /issues[?status=]`, `GET /issues/{id}`,
`GET /issues/{id}/brief`, `POST /issues/{id}/open|status|merge`, `POST /flags`,
`DELETE /flags/{message_id}`.

Code: `pawn_agent/core/quality/` (`checks`, `record`, `issues`),
`pawn_server/core/quality_api.py`; portal `stores/quality.ts`,
`SystemSection.vue`, `FaultCard.vue`, `FlagButton.vue`. Tests:
`tests/test_quality.py`, `portal/src/lib/flag.test.ts`.
