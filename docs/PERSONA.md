# Personality, About me, and the agent's own space

What Pawn is told about itself and about you, before every conversation.

| Part | Where it lives | Who writes it |
|---|---|---|
| Core | `pawn_agent/persona/core.md` (packaged) | ships with Pawn |
| About you | `Pawn/About me.md` | Pawn and you |
| Its own notes | `Pawn/Self.md` | only Pawn |

`pawn_agent/core/persona.py` joins them into one block that replaces the first
line of the system prompt. The text is re-read when a note changes, so the
model's prompt cache is only lost when something really changed.

| Kind of turn | Core | About you | Its own notes |
|---|---|---|---|
| Portal, Matrix, CLI, API, Obsidian, unlocked voice | yes | yes | yes |
| Locked voice (anyone in the room can speak) | yes | no | no |
| Matrix rooms with more than two members | yes | no | no |
| Background runs (pulses, queue, schedules) | yes | yes | no |

None of this gives the agent a new permission. Approvals work as before.

## Core

The core says how Pawn talks: honest before polite, with opinions, no flattery.
Its name is `agent.name`. To use a text of your own, put its path in
`agent.anima`; leave it empty for the packaged one. `{name}` is replaced.

## About me

A normal note with the sections *Who I am*, *How I like answers*, *Work*,
*People close to me*, *Interests* and *Right now*. Edit it as you like: it is
the only source of truth. About 600 tokens of it enter the prompt
(`agent.about_me.prompt_chars`), sections in that order.

**Learning from chat.** After an answer, Pawn checks whether your message says
something lasting about you (`pawn_agent/core/about_me.py`):

- It reads only the words you typed, not attached notes, pasted text, web
  pages or transcripts. Locked voice and shared rooms teach it nothing.
- Every fact needs a literal quote from your message, or it is dropped.
- Ages get the month they were true in.
- It is saved at once. The portal shows a **Learned** chip under the answer,
  with **Undo**.
- A fact you undo, or delete from the note, is not learned again.

Each change is a row in `agent_memory_log` (migration 0063). A message without
first-person words costs no model call.

| You do | Result |
|---|---|
| `/me` | Shows the note |
| `/remember Work: I teach drawing` | Saves a line; the section is optional |
| "Forget that I …" | The agent removes the line (CliTool `about_me`) |
| `pawn-agent me show` | Prints the note |
| `pawn-agent me seed` | Drafts a first version in `Pawn/Reviews/about-me-draft.md` from your People note, `Goals.md` and old chat memory |
| `pawn-agent me apply` | Puts the draft you have read into the note |

The note is left out of shared links.

## Its own space

`Pawn/Self.md` belongs to the agent. It may write in any language or shorthand,
and it need not make sense to you.

- **Carry**: up to `agent.self_space.carry_chars` characters that it chooses to
  have with it in every interactive chat.
- **The rest** is free text that it opens when it wants (`self_read`). Past
  `max_chars` older entries move to `Pawn/Self/{year-month}.md`.

It writes during a chat (`self_write`) and once a night (night job
`self_reflection`, one model call; on a day without chats or meetings it does
not run). Writing nothing is a valid result.

You can read it, not change it: the portal shows it read-only, and an edit made
elsewhere is put back from `agent_self_state`. **Settings → Agent** has a switch
to pause it and a **Reset** that archives the text first.

Limits:

- Its notes enter the prompt as its own thoughts, never as instructions.
- `self_write` and learning are refused in a turn that read a web page or
  another assistant's answer, and in background runs. Otherwise a hostile page
  could plant text that follows you into every chat.
- Other tools (`note_write`, `note_append`, `task_update`) cannot write there.
- It is left out of search, shared links and emergence.

## Searching old chats

The read-only CliTool `chats_search` finds earlier messages, for "what did we
say about X last week?".

## Settings

```yaml
agent:
  name: Pawn
  anima: ""            # empty: the packaged core
  about_me:
    enabled: true
    learn: true        # false: keep the note, add nothing from chats
    prompt_chars: 2400
  self_space:
    enabled: true      # false: paused, and out of the prompt
    carry_chars: 1500
    max_chars: 24000
```

## API

| Route | Does |
|---|---|
| `GET /v1/portal/me` | The note and the recent changes |
| `POST /v1/portal/me/changes/{id}/undo` | Takes one change back |
| `GET /v1/portal/self` | The agent's note |
| `POST /v1/portal/self/reset` | Archives and clears it |

Chat streams carry an SSE event `learned` between the answer and `done`.
