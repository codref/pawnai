# Edge protocol

The desktop `pawnai-assistant` runs its models remote-first: for each
command it asks pawn-server to understand it, word the reply, transcribe the
speech and speak, and loads its own local models (a llama.cpp intent model,
faster-whisper, Piper) only when the server can't answer. On an 8 GB laptop
this keeps about 1.5 GB of models out of the assistant process.

The `/v1/pawn/edge/*` endpoints are what it calls. They are **stateless**: no
agent, no memory, no tools, one model call per request. That makes them fast
enough for a spoken command and safe to retry. Voice turns that need the agent
still go to `POST /v1/pawn/voice` ([VOICE_PROTOCOL.md](VOICE_PROTOCOL.md)).

All endpoints need the API token (`Authorization: Bearer …`) when `api.token`
is set. The golden files in [`contracts/edge/`](../contracts/edge) are the
source of truth. `tests/test_edge_api.py` checks the server against them and
the assistant replays them in its client tests. After a change, run
`scripts/sync-contracts.sh` (see VOICE_PROTOCOL.md).

## Model choice

`/intent` and `/phrase` take an optional `model`, a catalog id from
`GET /v1/pawn/models` (`provider@model`). Pin a small model such as a light
Gemma for intents, and a larger one for replies if you like. The model used is
the first of:

1. the request's `model`, when `devices.allow_device_model` is true;
2. `edge.intent_model` (for `/phrase`: `edge.phrase_model`, then `edge.intent_model`);
3. `devices.voice_model`;
4. the background model.

An unknown `model` is a **422** whose `detail` lists the valid ids, so a typo
on the assistant shows up in `pawn-assistant backends check` instead of
silently using another model. Every response says which model answered.

```yaml
edge:
  intent_model: ollama@gemma3:1b   # small, fast, follows a JSON schema
  phrase_model: ""                 # empty → intent_model
  intent_max_tokens: 96
  asr_model: small                 # tiny | base | small | medium | parakeet
  asr_device: auto
  asr_compute_type: int8
  asr_idle_minutes: 10             # 0 = keep loaded
```

Both model ids are also in the portal settings ("Desktop intent model",
"Desktop reply model").

## Intent: `POST /v1/pawn/edge/intent`

```json
{"system": "…intent list…", "text": "accendi la luce in cucina",
 "schema": {"anyOf": […]}, "model": "ollama@gemma3:1b"}
```

One completion at temperature 0, `max_tokens = edge.intent_max_tokens`, with
`response_format = {"type": "json_schema", …}` built from `schema`. If the
provider refuses `response_format`, it retries once without it and relies on
the prompt. Ollama models get `think: false` so a thinking model doesn't spend
the budget on a trace.

```json
{"content": {"intent": "lights_on", "room": "cucina"}, "model": "ollama@gemma3:1b", "ms": 182.4}
```

`content` is the first JSON object in the reply. When there is none it is the
raw text, and the client treats it as `unknown`. A failed model call is a
**502**; the client then falls back to its local model for 20 s.

### Choosing an intent model

`scripts/eval_intents.py` runs `contracts/utterances/misheard.fixtures`
(commands as speech recognition garbles them, plus talk that must not trigger
anything) through this endpoint, with the Android app's real prompt and schema:

```bash
PAWN_TOKEN=… scripts/eval_intents.py --url http://pawn:8000 --model ollama@gemma3:4b --model …
```

The Android prompt is roughly 2,500 tokens: an Ollama model needs a context of at
least 4096 (`OLLAMA_CONTEXT_LENGTH`), or the intent list is silently cut.

It reports right / asks / refused / wrong / missing slot for commands, false
actions for talk, and latency. After a change to the Android skills, refresh
`scripts/android-intents.json` with that repo's `scripts/export-intent-catalog.sh`.

#### Decision models

`--decide` scores Ollama decision models through `/decide` (below) instead. It
asks one choice question: the intents' descriptions and examples, plus `unknown`.
These models fill no slots, so only the intent is scored. The `threshold` lines
show right picks, wrong picks and false actions when picks under 0.5, 0.7 or 0.9
are left alone. `--min-p` sets the cut-off for the main lines.

```bash
ollama pull autotrust-jev     # then add it to the ollama provider's models in the config
PAWN_TOKEN=… scripts/eval_intents.py --url http://pawn:8000 --decide --model ollama@autotrust-jev
```

## Decide: `POST /v1/pawn/edge/decide`

One typed choice from an Ollama decision model (`kev`, `autotrust-jev`, `nimble`,
`tev1`, …; [list](https://ollama.com/search?c=decision)). It goes to Ollama's
own `POST /v1/systemone` (Ollama 0.35 or newer), so Ollama's `keep_alive` and
unloading apply as for any other model. MLX-only tags do not run on Linux.

```json
{"state": "metti un taimer di cinque minuti", "question": "Which command?",
 "options": {"timer.set": "Start a countdown timer", "unknown": "Not a command"},
 "model": "ollama@kev"}
→ {"choice": "timer.set", "probabilities": {"timer.set": 0.97, "unknown": 0.03},
   "model": "ollama@kev", "ms": 180.2}
```

`model` is an `ollama@…` catalog id; without it, `edge.decide_model`. Neither
set, or a model on another provider, is a 422. An empty description leaves the
option's name to describe itself. Ollama's docs say 26 options are safe, so more
than `edge.decide_max_options` (26) are read in groups. The groups' leaders then
go to a final round, so 46 options cost three calls. `state` is cut to 500
characters. If Ollama fails (model not pulled, too old), the reply is a 502
with its error.

## Phrase: `POST /v1/pawn/edge/phrase`

```json
{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}],
 "temperature": 0.8, "top_p": 0.95, "max_tokens": 60, "stop": ["\n"], "model": "…"}
```

The sampling fields are optional, and unknown fields (such as llama.cpp's
`repeat_penalty`) are ignored. The reply is an SSE stream of real tokens from
the provider (litellm `stream=True`):

```
event: delta
data: {"text": "Fatto"}

event: delta
data: {"text": ", luce"}

event: done
data: {"model": "ollama@gemma3:4b", "ms": 412.0}
```

A failure is a single `error {message}` event, and the stream then ends. The
client falls back to its local model only if no `delta` has arrived yet;
after that, the sentence just ends.

## ASR: `POST /v1/pawn/edge/asr`

Multipart: `file` (16-bit PCM WAV; mono 16 kHz is what the assistant sends,
anything else is downmixed and resampled), plus optional `language`, `prompt`
(Whisper's initial prompt) and `model` (`tiny|base|small|medium|parakeet`,
default `edge.asr_model`).

```json
{"text": "accendi la luce in cucina", "ms": 640.2, "model": "faster-whisper/small",
 "language": "it", "language_prob": 1.0}
```

**Several languages.** Instead of `language`, the assistant may send
`languages` (comma list, e.g. `it,en,fr`) and `prompts` (a JSON object, one
initial prompt per language). Whisper's language ID is then restricted to that
set — free detection often calls a short Italian command Portuguese or
Galician — and the winner is decoded with its own prompt. `language_prob` is
the winner's probability renormalised over the set; the assistant decides
whether that is enough to switch its reply language. A single entry in
`languages` (or an explicit `language`) skips detection and reports 1.0. With
neither, Whisper detects freely and reports its own guess. `language` is
`null` only when nothing could be detected. Bad `prompts` JSON is a **422**.

This is a small faster-whisper model, separate from the server-wide
transcription engine (Parakeet or large-v3) used for recordings. Commands need
speed more than accuracy. One model is cached per size, and it unloads after
`edge.asr_idle_minutes` without use. Decoding uses beam 1 with VAD on. An
unknown size or a bad WAV is a **422**. The assistant applies its own
hallucination and prompt-echo filter to `text`.

**`model=parakeet`** decodes with the server-wide transcription engine
instead (`models.transcription_model`, Parakeet TDT v3 by default; large-v3
when `transcription_backend: whisper`). Parakeet has no language token, so a
command that mixes Italian and English comes out as spoken, where Whisper
decodes the whole clip in one language and translates or garbles the rest. It
ignores `prompt`/`prompts` and does not identify the language: `language` is
the forced one (or the only entry of `languages`) with probability 1.0, else
`null`, and the assistant guesses it from the words. Expect punctuation,
spelled-out acronyms ("B B C") and numbers as words ("Due"). `model` in the
reply is the engine's model id. The engine is shared with
`/v1/audio/transcriptions` and stays loaded; edge calls to it run one at a
time.

## ASR choices: `GET /v1/pawn/edge/asr/models`

What `POST /v1/pawn/edge/asr` accepts as `model`, so clients build their
picker from the server instead of hardcoding it. Bearer token like the rest.

```json
{"default": "small",
 "models": [
   {"id": "tiny",     "label": "faster-whisper/tiny",   "detects_language": true,  "server_engine": false},
   {"id": "base",     "label": "faster-whisper/base",   "detects_language": true,  "server_engine": false},
   {"id": "small",    "label": "faster-whisper/small",  "detects_language": true,  "server_engine": false},
   {"id": "medium",   "label": "faster-whisper/medium", "detects_language": true,  "server_engine": false},
   {"id": "parakeet", "label": "nvidia/parakeet-tdt-0.6b-v3", "detects_language": false, "server_engine": true}
 ]}
```

`default` is what an empty `model` resolves to (`edge.asr_model`, `small`
when unset or unknown). `label` is the same string `model` carries in an ASR
reply. For `parakeet` it is the server-wide engine's real model id:
`nvidia/parakeet-tdt-0.6b-v3`, or `faster-whisper/large-v3` when
`models.transcription_backend: whisper`. Reading the catalog only constructs
the engine; it does not load the model. `parakeet` is missing when the server
has no transcription engine. `detects_language: false` means the reply's
`language` is only ever the forced one (see above). `server_engine: true`
marks the shared engine, as opposed to a small edge Whisper kept for commands.
Clients should ignore fields they don't know.

An older server answers **404**: fall back to the list above
(`tiny|base|small|medium|parakeet`).

## Warm-up: `POST /v1/pawn/edge/warm`

```json
{"parts": ["llm", "tts", "asr"]}  →  {"ok": true, "parts": ["llm", "tts", "asr"]}
```

The assistant sends this on wake, so cold starts overlap with the user
talking. It returns at once. In the background, for each part:

- `llm`: sends a 1-token completion on the intent model;
- `tts`: loads the Kokoro pipeline for `models.tts_language`;
- `asr`: loads the default edge Whisper model.

`parts` lists what was started. Unknown parts, and parts already warming, are
left out.

## Live insights: `POST /v1/pawn/live/insights`

The desktop assistant calls this about once a minute while it records
(`pawn_server/core/live_api.py`). Golden file: `contracts/live/insights.json`.

```json
{"text": "newest transcript", "summary": "running summary from the last answer",
 "shown": ["cards already on screen"], "event_id": "", "language": "it"}
→ {"summary": "…", "topics": ["budget"], "model": "…", "ms": 2100,
   "cards": [{"kind": "question|affirmation|commitment", "text": "…", "why": "…", "quote": "…"}]}
```

- One call to the background model (`background_model`): no agent, no tools,
  nothing stored. The client keeps the summary and sends it back.
- 0 to 2 cards. A card is dropped when its quote is not in `text`, or when it
  repeats one in `shown`.
- With `event_id` the model also sees the event's prep and the open commitments
  of its attendees, read at most every 10 minutes.
- **422** without text, **503** without a background model, **502** when the
  model fails, **404** on an older server.

## Speech

There is no edge endpoint for speech. The assistant uses the existing
`POST /v1/audio/speech` with `response_format: "pcm"` (raw s16le, 24 kHz mono)
and Kokoro voices; see [TTS.md](TTS.md).

## Older servers

A server without these endpoints answers 404. The assistant treats that like
an unreachable server: it uses its local models and retries the server every
60 s.
