# Text-to-Speech (TTS)

The `POST /v1/audio/speech` endpoint provides OpenAI-compatible TTS powered by
[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (82M parameters, 24 kHz output).

## Supported Languages

| BCP-47 | Alias accepted | Language | Extra dependency |
|--------|---------------|----------|-----------------|
| `en` / `en-us` | — | American English | — |
| `en-gb` | — | British English | — |
| `es` | — | Spanish | — |
| `fr` / `fr-fr` | — | French | — |
| `hi` | — | Hindi | — |
| `it` | — | Italian | — |
| `pt` / `pt-br` | — | Portuguese (BR) | — |
| `ja` | — | Japanese | `pip install misaki[ja]` |
| `zh` | — | Mandarin Chinese | `pip install misaki[zh]` |

## Voices

Voices are language-specific. OpenAI voice aliases are mapped to the closest
Kokoro equivalent; native Kokoro IDs can also be passed directly.

### American English (`en` / `en-us`)

| OpenAI alias | Kokoro ID | Description |
|---|---|---|
| `alloy` | `af_heart` | American female, warm |
| `nova` | `af_bella` | American female |
| `shimmer` | `af_sarah` | American female |
| `echo` | `am_echo` | American male |
| `onyx` | `am_onyx` | American male |
| `fable` | `bm_george` | British male (fallback) |

Additional native voices: `af_nicole`, `af_sky`, `am_adam`, `am_eric`,
`am_fenrir`, `am_liam`, `am_michael`, `am_puck`, `am_santa`.

### British English (`en-gb`)

Native voices: `bf_emma`, `bf_isabella`, `bm_george`, `bm_lewis`.

### Other languages

Each language ships with its own set of voices. Pass the native Kokoro ID
directly (e.g. `if_sara` for Italian, `ff_siwis` for French).

## Configuration (`pawnai.yaml`)

```yaml
models:
  tts_language: en          # default BCP-47 language code
  tts_voice: af_heart       # default voice (OpenAI alias or native Kokoro ID)
  tts_device: cpu           # "cpu", "cuda" (freest GPU) or "cuda:N" (see notes below)
  tts_idle_timeout_minutes: 10
  hf_cache_dir: /data/hf_cache  # optional; overrides HF_HUB_CACHE for all HF model downloads
```

`hf_cache_dir` sets `HF_HUB_CACHE` at startup and controls where Kokoro model
weights, voice files, and all other HuggingFace Hub downloads are stored.
Default (when unset) is `~/.cache/huggingface/hub/`.

The setting applies globally — it affects transcription models, diarization
models, and embedding models too, not just TTS.

> **CUDA note:** Kokoro requires a PyTorch build that matches your GPU's
> compute capability. RTX 40-series and earlier work with the standard PyTorch
> wheel. RTX 50-series (Blackwell, sm_120) requires a nightly or future
> PyTorch release — use `tts_device: cpu` in the meantime.

**GPU choice and fallback.** With `tts_device: cuda` Kokoro loads on the
visible GPU with the most free memory (read from `nvidia-smi`, at least
1.5 GiB) and stays there. `cuda:N` pins one GPU. On a CUDA out-of-memory
error (typically a local LLM filling the cards) the request is retried on
another GPU that has room, then on CPU; after that Kokoro stays on CPU for
10 minutes before looking at the GPUs again. If no GPU has room when it
loads, it goes straight to CPU.

## API

### Request

```
POST /v1/audio/speech
Authorization: Bearer <token>
Content-Type: application/json
```

```json
{
  "model": "tts-1",
  "input": "Hello, world.",
  "voice": "alloy",
  "language": "en",
  "response_format": "wav",
  "speed": 1.0
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | string | — | Accepted for OpenAI compat, ignored |
| `input` | string | — | Text to synthesise (required) |
| `voice` | string | config `tts_voice` | OpenAI alias or native Kokoro ID |
| `language` | string | config `tts_language` | BCP-47 language code |
| `response_format` | string | `wav` | `wav`, `mp3`, `opus`, `aac`, `flac`, `pcm` |
| `speed` | float | `1.0` | Range 0.25 – 4.0 |

### Response

Binary audio in the requested format. Content-Type header reflects the format:

| `response_format` | `Content-Type` |
|---|---|
| `wav` | `audio/wav` |
| `mp3` | `audio/mpeg` |
| `opus` | `audio/ogg` |
| `aac` | `audio/aac` |
| `flac` | `audio/flac` |
| `pcm` | `audio/pcm` |

### Examples

```bash
# English WAV
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Hello world","voice":"alloy","response_format":"wav"}' \
  -o out.wav -w "\nHTTP %{http_code}\n"

# Italian MP3
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Ciao mondo","language":"it","response_format":"mp3"}' \
  -o out.mp3 -w "\nHTTP %{http_code}\n"

# Speed control
curl -s -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Fast speech","speed":1.5,"response_format":"wav"}' \
  -o fast.wav -w "\nHTTP %{http_code}\n"
```

## Model lifecycle

Kokoro pipelines are loaded lazily — one per language, on first use. They are
kept warm as long as requests arrive within `tts_idle_timeout_minutes`. After
that, all cached pipelines are released from memory. The next request reloads
them transparently.

```
first request (lang=en) → load English pipeline → timer armed
request (lang=it)       → load Italian pipeline → timer reset
...idle for 10 min...   → both pipelines unloaded
next request            → reload on demand
```

## XTTS-v2 and cloned voices

Kokoro stays the default engine (fast, in-process, best in English). For
listening back to text in other languages (library Listen for now), Pawn can
use **XTTS-v2** (`coqui-tts`), which speaks 17 languages (en, es, fr, de, it,
pt, pl, tr, ru, nl, cs, ar, zh, ja, hu, ko, hi) and clones a voice from a
6–30 s sample.

**Not resident.** Every XTTS job runs in its own short-lived process
(`python -m pawn_core.tts_worker`, driven by `SubprocessTTS` in
`pawn_core/tts_engines.py`). It loads the model, speaks all chunks of the job
and exits, so the OS takes back all RAM and VRAM. Only one XTTS job runs at a
time per server. Loading takes a few seconds per job; that is the price of not
keeping ~2 GB on the GPU.

**Install and licence.**

```bash
uv sync --extra xtts        # coqui-tts; torch / transformers are not changed
pawn-server tts check --load
```

XTTS-v2 weights are under the **Coqui Public Model License** (non-commercial).
Pawn will not run XTTS until you accept it. In the portal, **Settings → Speech**
has every option below: turning on *XTTS-v2 licence* shows the full licence
text (bundled verbatim in `pawn_server/core/licences.py`) and saves only after
*I accept*; *Voice per language* edits `library.voices` row by row with the
voices from `GET /v1/portal/library/voices`. The same keys in YAML:

```yaml
tts:
  voices_dir: ""             # empty: {state_dir}/voices
  xtts:
    enabled: true
    accept_license: true     # you accept the Coqui Public Model License
    python: ""               # interpreter for the worker; empty: the server's
    model: tts_models/multilingual/multi-dataset/xtts_v2
    device: cuda             # cuda:1 for the second GPU, or cpu
    speaker: Ana Florence    # built-in voice when no cloned voice is given
    timeout_s: 1800
```

The model downloads once (about 2 GB) into the Coqui cache
(`~/.local/share/tts/`).

**Voice ids** are `engine:voice`:

| id | meaning |
|---|---|
| `kokoro:if_sara` (or plain `if_sara`) | a Kokoro voice |
| `xtts:davide` | a cloned voice from `voices_dir` |
| `xtts:@Ana Florence` | a built-in XTTS speaker |
| `xtts:` | XTTS with `tts.xtts.speaker` |

Library narrations pick the voice as: the voice chosen in the Listen menu,
then `library.voices[lang]`, then `library.default_voice`, then Kokoro's
per-language default. A voice whose engine is off or cannot speak the
language is skipped, so `library.voices: {it: "xtts:davide"}` falls back to
Kokoro while XTTS is disabled. German and the other XTTS-only languages
become available as soon as XTTS is on.

```yaml
library:
  voices: {it: "xtts:davide", en: af_heart}
  default_voice: ""
```

XTTS chunks are kept under 200 characters on sentence boundaries (its
per-language limit is ~200–270; longer chunks garble).

### Cloning (CLI)

Clone only your own voice or one you have permission to use; `add` asks for
that confirmation (`--yes` skips it) and records it in `voice.json`.

```bash
pawn-server tts voices add davide --from me.wav --start 3 --end 21 --note "studio mic"
pawn-server tts voices add davide --session 2026-11-30-standup --speaker Davide --append
pawn-server tts voices list
pawn-server tts voices try davide "Ciao, questa è una prova della mia voce." --lang it --play
pawn-server tts voices show davide
pawn-server tts voices remove davide
pawn-server tts say "Testo da rileggere." --lang it --voice xtts:davide --out /tmp/a.wav --play
```

- `--from`: any format ffmpeg reads; trimmed to `--start..--end`, at most 30 s.
- `--session/--speaker`: the speaker's longest turns of at least 2 s that do
  not overlap anyone else, up to `--max-seconds` (default 20); the speaker is a
  diarization label (`SPEAKER_00`) or a display name. Session audio on S3 is
  downloaded for the cut.
- Samples are stored as 24 kHz mono, high-passed and loudness-normalised
  (`{voices_dir}/{name}/sample.wav`, `sample-2.wav` with `--append`). Clean,
  close-mic speech without music or other voices gives the best clone; two or
  three samples help more than one long one.

Code: `pawn_core/tts_worker.py`, `pawn_core/tts_engines.py`,
`pawn_server/core/voices.py`, `pawn_server/cli/tts_commands.py`; tests in
`tests/test_tts_worker.py` and `tests/test_narration.py`.
