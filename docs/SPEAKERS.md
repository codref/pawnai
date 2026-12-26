# Speakers gallery

Curated people + manual voiceprints for Pawn diarization.

## Why this exists

Older Pawn builds auto-stored every unmatched diarization turn into the
`embeddings` table (`--store-new` default). That made the gallery grow
noisy and caused wrong nearest-neighbour hits to propagate across sessions.

The Speakers gallery separates two jobs:

1. **Anonymous diarization** — who spoke when (`SPEAKER_XX` turns).
2. **Identification** — match a cluster against *approved* enrollments only.

Runtime diarization **never** writes enrollments. Training is an explicit
step after you have confirmed the person and the audio quality.

## Quick start

```bash
# Migration
alembic upgrade head

# Create people
pawn-diarize speakers create Davide
pawn-diarize speakers create Alice

# Process audio as usual (unknowns stay SPEAKER_XX)
pawn-diarize transcribe-diarize chunk.wav --session monday-standup

# After reviewing the transcript, enroll a good span
pawn-diarize speakers enroll -s Davide --session monday-standup --from SPEAKER_00

# Rematch that session (and later ones) against the gallery
pawn-diarize reidentify --session monday-standup

# Optional: wipe the old auto-accumulated embeddings soup
pawn-diarize speakers purge-legacy-embeddings --confirm
```

## Commands

| Command | Purpose |
|---------|---------|
| `speakers list\|show\|create\|rename\|deactivate` | People registry |
| `speakers enroll` | Approve a voiceprint (`--session/--from` or `--audio`) |
| `speakers enrollments` | List / `--remove` enrollments |
| `speakers reembed` | Rebuild enrollments after an embedding-model change |
| `speakers doubtful [--below 0.6]` | Sessions where a name rests on a weak match, worst first |
| `eval draft` / `eval score` | Measure transcripts against excerpts you corrected ([below](#measuring-quality)) |
| `speakers purge-legacy-embeddings --confirm` | Clear old `embeddings` rows |
| `reidentify --session` | Rematch labels from session centroids |
| `rediarize --session --confirm` | Re-run diarization + identify (keeps ASR text); clears stale `session_speaker_map` so Sessions pills match the vault Speakers table |
| `retranscribe --session --confirm` | Wipe session + full ASR + diarize from stored S3 audio |

Agent CliTools: `speakers_list`, `speakers_show`, `speakers_update`,
`speaker_enroll`, `session_reidentify`, plus vault bio tools
`people_show` / `people_ensure` / `people_append` (see [PEOPLE.md](PEOPLE.md)).
The agent must confirm quality with you before `speaker_enroll`.

## Unknown voices

After each session, voices without a name are grouped across sessions by their
voiceprint (`pawn_server/core/unknown_voices.py`). A group of at least three
sessions and five minutes of talk becomes one Inbox item in the approvals lane:

> This voice is in 6 sessions (58 min of talk), closest to Tom (0.66). Who is it?

- **Name it** (or `approve <id> Tom` in Matrix) stores the most typical
  voiceprint for that person and names the voice in every session of the group
  that matches it. A voice the gallery already knows is only named.
- If the name belongs to someone who sounds different, nothing is saved and the
  question stays open.
- **Don't ask again** leaves the voice unnamed for good.

Nobody is enrolled without an answer. One question is open at a time; the next
one comes right after you name a voice, or after the next session. Switch it
off with `speakers.ask_unknown_voices: false`. It needs `coworker.enabled`.

Only voiceprints of the model now in use are compared: old sessions made with
another model need `rediarize` first.

## Measuring quality

```bash
pawn-diarize eval draft monday-standup --start 10 --minutes 10
# correct names and words in .pawn-eval/monday-standup@10.txt
pawn-diarize eval score
```

| Column | Meaning |
|---|---|
| right name | Words found in the transcript under the right person |
| right voice | The same, whatever the label: were the voices kept apart? |
| misheard | A different word was written |
| lost / extra | Said but not written / written but not said |
| repeated | The same moment written for two people |

Five excerpts of ten minutes, from different rooms and group sizes, are enough
to see whether a change helps. `eval score FILE --session COPY` scores another
session against the same excerpt. The files hold what people said; the folder
is gitignored.

## Portal gallery

The portal Speakers tab (`#/speakers`, `?id=` selects a person) is the gallery UI. The Obsidian Train modal remains for the frozen plugin.

| Action | Endpoint |
|--------|----------|
| List (`q`, `include_inactive`) | `GET /v1/speakers` |
| Detail (enrollments, recent sessions) | `GET /v1/speakers/{id}` |
| Rename, aliases, notes, optional reidentify | `PATCH /v1/speakers/{id}` |
| Deactivate | `DELETE /v1/speakers/{id}` |
| Remove one voiceprint | `DELETE /v1/speakers/{id}/enrollments/{eid}` |
| Merge into another person | `POST /v1/speakers/{id}/merge` `{into, reidentify?}` |
| Create the People note if missing | `POST /v1/speakers/{id}/people` |

Merge moves enrollments, repoints `session_speaker_map` onto the destination, adds the source display name to the destination aliases, and deactivates the source. It does not delete the source row. Playback uses the session audio URL and seeks to the enrollment start. A rename reports how many sessions still use the previous name and can queue the same bulk reidentify job as `POST /v1/sessions/reidentify`.

Entry points: the header overflow, `g` then `p`, the session rail, and the Sessions speaker-facet context menu.

## Obsidian plugin (Sessions → Train / Reprocess)

The Pawn pane **Sessions** tab is primarily for navigating recordings
(default scope **All**, plus speaker chips and search). **Train** on a card
opens a modal that wraps the same gallery operations over HTTP. **Reprocess**
queues CLI-parity `rediarize` (default) or `retranscribe` on the diarize
worker (ASR backend + Whisper language, thresholds); the vault transcript
refreshes when the worker finishes.

| Action | Endpoint |
|--------|----------|
| List / detail | `GET /v1/sessions`, `GET /v1/sessions/{id}` |
| Create person | `POST /v1/speakers` |
| Enroll label centroid | `POST /v1/sessions/{id}/enroll` |
| Rematch gallery | `POST /v1/sessions/{id}/reidentify` |
| Display rename | `POST /v1/sessions/{id}/relabel` |
| Ignore noise label | `POST /v1/sessions/{id}/ignore` (`from`, `ignore`) |
| Mark session trained | `POST /v1/sessions/{id}/speakers-trained` (`trained`) |
| Reprocess | `POST /v1/sessions/{id}/reprocess` (`confirm`, `mode`, `backend`, `language`, thresholds) |

Sessions pills mirror the vault Speakers table (non-empty transcript text only).
Ignore a leftover `SPEAKER_XX` (eye-off in Train) or **Mark session trained** to
clear the needs-training badge without enrolling noise.

Enrollment still uses **session_state centroids** (no browser audio). Confirm
from duration + transcript sample; quality gates (`min_enrollment_seconds`,
pairwise, max enrollments) apply — the UI may offer **force** after a gate
error. Relabel is display-only and does not create a voiceprint.

## Config (`pawnai.yaml`)

```yaml
models:
  diarization_backend: pyannote   # or nemotron
  diarization_model: pyannote/speaker-diarization-community-1
  embedding_model: nvidia/speakerverification_en_titanet_large

speakers:
  identify_threshold: 0.7
  min_identify_threshold: 0.6      # floor for the threshold a job asks for
  min_cross_file_threshold: 0.45   # floor for cross_file_threshold
  ask_unknown_voices: true
  identify_margin: 0.05
  max_enrollments_per_speaker: 5
  min_enrollment_seconds: 1.5
  min_enrollment_pairwise: 0.55
  auto_enroll: false
```

Matching accepts a hit only when `best >= threshold` **and**
`best - second_best >= margin` (open-set reject otherwise).

Queue jobs can send `threshold` and `cross_file_threshold`. Values under the
two floors are raised and logged: with 0.2, strangers get names. Neither
setting changes how often the transcript switches speaker.

Turns under half a second ("yes", "ok") keep their speaker, but never feed a
voiceprint. When people talk over each other, each word goes to one speaker:
the one whose sentence it continues, else the shortest turn.

## Models

- **Embeddings (default):** NeMo TitaNet-Large. Falls back to
  `pyannote/embedding` if TitaNet cannot load. After switching models, run
  `speakers reembed` (requires stored source audio spans).
- **Diarization (default):** pyannote community-1, preferring exclusive
  speaker diarization for ASR alignment. Set `diarization_backend: nemotron`
  for NVIDIA Sortformer:
  - Prefer `nvidia/Nemotron-3-Diarization` when NeMo Speech has RoPE support
    in `TransformerEncoder` (GitHub `NVIDIA-NeMo/Speech` main; PyPI
    `nemo-toolkit==3.0.0` does **not**).
  - Without RoPE, Pawn falls back to `nvidia/diar_sortformer_4spk-v1`.
  - To use Nemotron-3 on an existing venv:
    `uv pip install 'nemo-toolkit[asr] @ git+https://github.com/NVIDIA-NeMo/Speech.git'`

## Tables

- `speakers` — people
- `speaker_enrollments` — approved voiceprints (JSONB vectors)
- `session_speaker_map` — per-session local label → person

Legacy `embeddings` is no longer written by diarize; purge when ready.
