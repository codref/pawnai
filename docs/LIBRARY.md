# Library

Web pages Pawn reads for you become a **library**: clean articles saved in the
vault, tagged and summarised, searchable by meaning, narrated on request, and
used by the night shift. This doc covers the reader, the library, Ask, Listen,
the Library console and the night job.

## Reader

A plain click on a web link in the portal opens the link preview
(docs/PORTAL.md#link-preview) **in the reader**, for every site:

1. `POST /v1/portal/link-preview/read {url}` → `link_preview.read_page()`.
   Pawn's server browser opens the page read-only (`browse_read` with
   `html: true`). It returns the rendered DOM with scripts, styles and SVG
   removed, capped at 1.2 MB, plus the text, links and `<html lang>`. It then
   closes the tab.
2. `reader.extract_article()` (trafilatura) keeps the article as Markdown:
   links and images are made absolute, and nav, sidebars and footers are
   dropped. It also keeps the metadata (title, author, date, site, image,
   page tags) and `canonical_url()` (tracking parameters dropped, the page's
   own `rel=canonical` used when it is on the same host). When extraction
   finds fewer than 60 words it falls back to the page's visible text.
3. When the browser is off (`browse.server.enabled: false`), not connected
   or does not answer, the page is fetched plainly (no scripts, 3 MB, SSRF
   checks as for previews) and extracted the same way. The response's `via`
   is `browser` or `fetch`.

Results are cached 10 minutes. `browse_read`'s device result limit is
1.6 MB to make room for the HTML; desktops that ignore `html` still follow
the contract.

The **Reader | Page** toggle shows the original: an iframe when the site allows
framing, else the card. When the read fails and the page can be framed, the
popup switches to Page by itself. Reader text size and serif/sans are kept per
browser (`lib/reader.ts`).

## Library

`POST /v1/portal/library {url, origin?, selection?, narrate?}` saves the article
from the (cached) read:

- **Note**: `{library.dir}/{YYYY}/{date} {title}.md` (default
  `Pawn/Library/…`). It has frontmatter `pawn: library`, `library_id`, `url`,
  `title`, `site`, `author`, `published`, `saved`, `status`, `tags`,
  `summary`, `collection`, `audio` and `lang`. The body has parts Pawn manages
  between `<!-- pawn:summary -->`, `<!-- pawn:listen -->` and
  `<!-- pawn:article -->` markers, plus a `## Notes` section that is yours and
  is never rewritten. A selection saved with *Save with highlight* lands
  there as a quote.
- **Row**: `library_items` (migration 0041). It holds the canonical URL
  (unique; merges keep the old URLs as aliases), status
  (`unread|read|archived`), collection and position, tags and `auto_tags`,
  summary / key points / entities / why / relevance, enrich and narration
  state, link-check state, origin and the timestamps (`saved_at`, `read_at`,
  `triaged_at`).
- Saving the same URL again refreshes the article and page metadata and keeps
  tags, status, collection and notes.
- Library notes are not run through the meeting extractor
  (`vault_scanner.is_library_note`), so saved articles never become Items.

**Enrich** (`library.enrich`, after each save when `library.auto_enrich`) makes
one call to `library.model`, or the background model when that is empty. It
returns 3–7 tags, chosen first from the tags already in use (library and
vault). Tags you removed before are never suggested again
(`{state_dir}/library_tag_rejections.json`). It also returns a 2–3 sentence
summary, key points, named entities, and a "why it matters" line with a
0–1 relevance score against `Goals.md`. The results go to the row, the note
frontmatter and the `## Summary` block, the file index, and the knowledge
index (`source_kind: library`).

## Ask

**Ask** in the reader toolbar, or *Ask about this* on a selection, opens the
page's side chat docked on the right of the popup or web tab. On a narrow
popup it overlays the reader. The chat has origin `{kind: "web", ref: URL,
library_id?, quote?}`, and reopening the page reopens the same chat. Its
first turn is grounded in `_web_origin` (`portal_api.py`):

- when the page is saved, the library note goes in inline;
- when it is not, the reader's article goes in, up to 24 000 characters.

## Listen

**Listen** is a narrated *retelling*, never a verbatim read
(`pawn_server/core/narration.py`, background job, progress on the item):

1. Script: the library model writes about `0.15 × article words` words,
   clamped to `library.narration_min_words..max_words` (300–900, about 2–6
   minutes). Its language is, in order: the one picked on Listen (the
   arrow on Listen / Narrate / bulk Narrate opens a menu: pick a language,
   then click a voice; `POST …/{id}/narrate {"lang": "it", "voice":
   "xtts:davide"}`), else `library.narration_language` (`auto` = the
   article's own), else the article's language, as long as an enabled
   engine speaks it (Kokoro: en, it, fr, es, pt, hi, ja, zh; XTTS adds de,
   pl, ru, nl, …; otherwise `tts_language`). When it differs from the
   article's, the model translates as it retells. `GET
   /v1/portal/library/voices` (alias `/languages`) lists languages, engines
   and voices, cloned ones included.
   The script is written for the ear: it
   opens with the source and author, uses short sentences and spoken
   signposts, closes on a one-line takeaway, and has no Markdown, URLs or
   tables. `clean_script` strips anything that slips through.
2. Speech: the voice is the one picked on Listen, else `library.voices[lang]`,
   else `library.default_voice`, else Kokoro's per-language default (ids are
   `engine:voice`, see [TTS.md](TTS.md#xtts-v2-and-cloned-voices)). Kokoro
   (the server's shared `TTSEngine`) speaks chunks of up to 700 characters;
   XTTS-v2 runs one short-lived worker process for the whole script (chunks
   under 200 characters, status `loading voice` while the model loads) and
   exits, freeing the GPU. Paragraphs get 0.35 s pauses either way.
3. Storage: `{library.dir}/audio/{id}.mp3`, mono 64 kb/s via ffmpeg (WAV
   when ffmpeg is missing). The script goes into the note's `## Listen`
   section, so narrations are library material too.

Status moves `queued → writing → speaking n/m → done | failed`; the audio deck
(`components/library/AudioDeck.vue`) shows it as a segmented bar, then plays
the audio with ±15 s and speed chips. Listen on an unsaved page saves it first.
`library.auto_narrate` narrates every save.

## Audio items (music, podcasts)

Besides articles, the library holds **audio items** (`kind: audio`): tracks
you upload to keep and listen to, such as music, podcasts or a talk.

- Upload: the Library console's upload button (into the open collection),
  or `POST /v1/portal/library/upload` (multipart `file`, optional
  `collection`, `tags`, `title`). Accepted: mp3, m4a, aac, ogg, opus, flac,
  wav, webm, up to `library.max_upload_mb`.
- The file is stored as is under `{library.dir}/media/{id}.{ext}` (until it
  is renamed, below); it is
  never transcribed (audio sent to `/v1/jobs/upload` still becomes a
  diarization session). Title, artist, album, track number and duration come
  from the file's tags (`mutagen` when installed, else `ffprobe`); the track
  number orders the collection. The same bytes uploaded twice give the same
  item.
- A short vault note (`pawn: library`, `kind: audio`) keeps tags, collection
  and `## Notes` working as for articles. Enrich and link checks skip audio
  items; there is nothing to narrate.
- Shelves: **Music** = audio items; **Listen** = narrated articles. The query
  language takes `kind:audio` / `kind:article`; free words also match artist,
  album, collection and file name.
- Renaming: edit the title in the inspector (or press F2), and for a track
  the Artist, Album and File fields. A new title (or artist/album) renames
  the vault note to `{date} {title}.md` and the track's file to
  `media/{artist} - {title}.{ext}` (`(2)` on a clash), and rewrites the
  note's heading. File gives a name of your own (the extension is kept).
  `PATCH /{id}` takes `title`, `artist`, `album`, `filename`, and
  `rename_files: false` to change the title only. Narration audio
  (`audio/{id}.mp3`) keeps its name.

## Voice playback

Anything in the library with audio plays on a voice assistant
(`pawn_server/core/media.py`; client: pawnai-assistant's `media` plugin).

- **Direct commands** need no model on either side. The assistant matches
  "riproduci la collezione jazz", "play my latest article", "metti la mia
  musica", "ascolta la coda di ascolto" locally and calls
  `POST /v1/devices/{id}/media/resolve {target, lang}` (device token). The
  server answers `{say, queue, pending, items, what}`: one short sentence to
  speak, the tracks to play, articles being narrated, and the matches. Pause,
  resume, next, previous, seek, stop and "what's playing" are local.
- **Targets**: `{latest}`, `{collection}` (fuzzy name), `{item_id}`,
  `{query}` (keywords, then the knowledge index), `{shelf: listen|music|unread}`,
  plus `kind`, `shuffle`, `limit`. An empty target resumes what this device
  last paused, else the Listen queue.
- **Conversation**: anything vaguer goes to the agent (skill `library`) with
  `media_find` (offer at most three options), `media_play`,
  `media_control` and `media_now`. These four and `library_search` also work
  in a locked (`chat`) voice conversation. In a voice chat they target the
  assistant you are talking to (`voice:{device_id}:…`); elsewhere `--device`
  or `auto`. The device gets `media_play` / `media_control` over its command
  stream.
- **Streaming**: queue URLs are signed, server-relative
  `/v1/media/{id}?exp=&sig=` paths (HMAC over `media|id|exp` with
  `api.token`, valid `library.media_url_ttl_s`, default 12 h). The route
  serves the vault object with HTTP Range, so seeking and resuming work. An
  expired link gives 403, which does not count toward the auth-fail ban.
- **Resume**: the player posts `POST /v1/devices/{id}/media/progress
  {item_id, position_s, state: playing|paused|stopped|finished}` every
  `progress_interval_s` and on every transport change. It stores
  `play_position_s` on the item and the device's `media_state`. `finished`
  clears the position and marks an article read.
- **Narrate, then play**: an article without audio gets a `pending_play`
  marker and status `queued`. The `serve` media loop narrates it, then
  queues `media_play` (append) with "Narration ready: …" on the device that
  asked; a failure is spoken instead.

### Browsing from devices

An assistant can show the library as well as play it. These routes are
read-only: uploads, collections, tags and archive stay in the portal. Both
take the device token (or the shared one).

- `GET /v1/devices/{id}/media/library` → `{collections, shelves, resume}`.
  `collections` are `[{name, color, count, seconds}]` in the portal's order,
  counting playable items only; empty ones are left out. `shelves` is
  `{listen, music}`, each with `{count, seconds}`. `resume` holds up to five
  items started and not finished, latest first.
- `GET /v1/devices/{id}/media/items?collection=|shelf=listen|music|q=&limit=&offset=`
  → `{items, total}`.
  - A collection keeps its track order and includes articles not narrated
    yet.
  - `q` matches keywords, then meaning, as voice does.
  - With no filter you get everything with audio, newest first. `limit` is
    at most 100.
- **Entries** are the queue entries of `resolve` (`item_id, title, kind,
  url, collection?, artist?, seconds?, start_s?`) plus `ready`,
  `position_s`, `played_at` and `saved_at`. `url` is there only when
  `ready`. An entry that isn't ready (an article with no narration yet)
  carries `narration_status` and is played through `media/resolve
  {item_id}`, which narrates it and queues it when it's done.
- The device builds its own queue from these entries: play from here, play
  next, add to queue. Golden: `contracts/voice/media_library.json`.

## Console

The **Library** tool tab (`panels/LibraryPanel.vue`, `g l`; the top bar badge
counts Intake) is an operator's workbench, not a feed:

- **Shelves** (left rail, live counts):
  - Intake: unread and never touched;
  - All;
  - Untagged / enrich failed;
  - Duplicates: same text hash, same normalised title, or the same page with
    a different query string;
  - Dead / changed: from link checks;
  - Stale: unread for more than `library.stale_days`;
  - Listen queue;
  - Archived.
  Below the shelves are **Collections** (user-ordered; drag one to reorder,
  drop rows on one to file them, right-click to rename or remove) and
  **Tags** (click to filter).
- **Table**: dense and virtual-scrolled, with sortable mono columns:
  - a status LED: cyan unread, magenta fresh, red dead, amber busy;
  - title, source, tags (dashed when Pawn picked them), saved and read ages,
    minutes, audio, a relevance bar and enrich state;
  - optional grouping by site, first tag, month or collection;
  - inside a collection, rows drag to reorder.
  Columns drop out as the pane narrows.
- **Inspector** (right):
  - INFO: editable title, status, tag editor (✕ on a Pawn tag rejects it),
    *Accept Pawn's tags*, collection, the audio deck, summary / why / key
    points, your notes, Re-read / Re-tag / Narrate, and the terminal log;
  - READ: the saved article in the reader slate.
- **Command bar**: `tag:pqc site:schneier status:unread col:Crypto lang:en
  is:audio before:2026-11 after:… words`.
- **Bulk bar** (on a selection): Tag, Untag, Collection, Read, Unread,
  Archive, Re-tag, Narrate, Delete. Every edit shows a toast with **Undo**
  (`POST /undo`, 15 minutes). Delete removes the note and audio and asks
  first; archive keeps them.
- **Duplicate resolver**: pick the one to keep. Merging folds the others'
  tags and notes into it, deletes them and remembers their URLs.
- **Tag hygiene**: every tag with its count. Rename merges when the target
  exists and rewrites all notes; delete; *Suggest merges* (spelling pairs
  plus the model's synonyms); the list of rejected tags.
- **Link check** (toolbar or nightly): `ok | dead | moved | changed`, where
  changed means less than 60% word overlap with the saved article.
- **Keys**:
  - `j/k` move, `J/K` extend, `x` select, `⌘/ctrl a` all;
  - `space` READ ↔ INFO, `enter` opens the live page;
  - `t/T` tag/untag, `c` collection, `e` archive, `r` read toggle,
    `l` narrate, `delete`;
  - `/` filter, `esc` clears the selection, `?` help.

The cyberpunk skin gives the console glowing LEDs, a neon rail and a scan
sweep on the focused row, `//` labels and the terminal log. The reader keeps
the article body calm: no neon behind text, and prose headings.
`prefers-reduced-motion` turns the animations off.

API (`pawn_server/core/library_api.py`, `/v1/portal/library`):

- `GET ""` (`q`, `shelf`, `tag`, `collection`, `sort`, `desc`, `limit`,
  `offset`), `GET /counts`, `GET /lookup?url=`;
- `POST ""`, `GET|PATCH|DELETE /{id}` (delete needs `?confirm=true`),
  `POST /{id}/enrich|reread|narrate`, `GET /{id}/audio`;
- `POST /bulk {ids, op, args}`, `POST /undo {token}`;
- `GET /duplicates`, `POST /merge {keep, ids}`;
- `GET /tags?suggest=`, `POST /tags/rename {from, to}`;
- `GET|POST /collections`, `DELETE /collections/{name}`;
- `POST /check {ids?}`.

## Agent

The agent has three CliTools (`pawn_agent/tools/cli/library.py`), used by
skill `library` (and `library_save` in `browse`):

- `library_search`: by meaning and by the console's query words;
- `library_read`;
- `library_save`.

Playback tools (`pawn_agent/tools/cli/media.py`, also in skill `library`):
`media_play`, `media_find`, `media_control`, `media_now` (see
[Voice playback](#voice-playback)).

## Day and night

- Night job `library` (`pawn_agent/core/emergence/library_night.py`, in
  `emergence.night_jobs` after `boards`):
  - each newly tagged article is embedded and compared with open subjects.
    The close ones (cosine distance ≤ 0.55, at most 4) go to the model, which
    says whether the article supports, contradicts or informs each subject;
  - supports and contradicts become `library_link` provocations for the
    morning brief, and every relation is kept on the item
    (`origin.subjects`) and in its log;
  - with `library.auto_narrate_relevant`, the two most relevant unread
    entries are narrated;
  - links older than `library.check_interval_days` are checked.
- Morning note: a **From your library** section lists the unread articles
  that bear on your goals or open subjects (with the relation) and the
  listen-queue minutes.

## Config

```yaml
library:
  enabled: true
  dir: "{agent_root}/Library"
  auto_enrich: true
  model: ""                  # empty: background model
  auto_narrate: false
  auto_narrate_relevant: false
  narration_min_words: 300
  narration_max_words: 900
  voices: {it: "xtts:davide", en: af_heart}   # engine:voice per language (plain = Kokoro)
  default_voice: ""          # engine:voice when a language has no entry
  narration_language: auto   # auto: article's language; or en, it, fr, es, pt, hi, ja, zh
  summary_language: auto     # auto: article's language; or a code (summary, key points, why)
  stale_days: 30
  check_interval_days: 7
  media_url_ttl_s: 43200     # signed /v1/media links for players and assistants
  max_upload_mb: 300         # audio uploads
```

The live fields are in Settings → Library, and `library.model` is under
Models.

## Tests

- `tests/test_library.py`: save / re-save / notes, enrich and rejections,
  bulk + undo, the query language, duplicates and merge, tags and
  collections, link checks, the API, web-origin grounding, the night job,
  the brief and the CLI;
- `tests/test_narration.py`;
- `tests/test_media.py`: audio uploads, signed URLs and Range, the
  resolver, narrate-then-play, device routes (resolve, progress, library
  browsing) and the media CliTool;
- reader and fallback cases in `tests/test_link_preview.py`;
- portal: `src/lib/library.test.ts`, `src/lib/reader.test.ts`.
