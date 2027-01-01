# Library

Web pages Pawn reads for you become a **library**: clean articles saved in the
vault, tagged and summarised, searchable by meaning, narrated on request, and
used by the night shift. This doc covers the reader, the library, Ask, Listen,
the Library console and the night job.

A link to a podcast episode (Spotify, Apple Podcasts, Pocket Casts,
Overcast, a feed) saves the episode itself: see [Podcasts](#podcasts). It is
the first of the source resolvers planned in
[plans/SOURCES.md](plans/SOURCES.md).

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

Reddit posts get their own extraction in step 2 (`reddit.article_from_page`):
the post plus its loaded comments, replies as nested quotes. A bot check is an
error, never an article (docs/PORTAL.md#link-preview).

Results are cached 10 minutes. `browse_read`'s device result limit is
1.6 MB to make room for the HTML; desktops that ignore `html` still follow
the contract.

The **Reader | Page** toggle shows the original: an iframe when the site allows
framing, else the card. When the read fails and the page can be framed, the
popup switches to Page by itself. Reader text size and serif/sans are kept per
browser (`lib/reader.ts`).

**On paper:** Pawn Reader keeps the library on a BOOX e-reader, encrypted and
offline, and sends pen marks and margin notes back: [READER.md](READER.md).

## Library

`POST /v1/portal/library {url, origin?, selection?, narrate?, html?, title?}`
saves the article from the (cached) read:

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
- **Save from the browser**: the Pawn Companion extension's *Library* (`L`)
  sends the rendered page as `html` (up to 2 MB) with the selection. The
  article is then extracted from it (`link_preview.read_supplied` →
  `reader.extract_article`) and the page is never fetched, so logged-in and
  intranet pages save as you see them. See
  [BROWSER_COMPANION.md](BROWSER_COMPANION.md).

**Enrich** (`library.enrich`, after each save when `library.auto_enrich`) makes
one call to `library.model`, or the background model when that is empty. It
returns 3–7 tags, chosen first from the tags already in use (library and
vault). Tags you removed before are never suggested again
(`{state_dir}/library_tag_rejections.json`). It also returns a 2–3 sentence
summary, key points, named entities, and a "why it matters" line with a
0–1 relevance score against `Goals.md`. The results go to the row, the note
frontmatter and the `## Summary` block, the file index, and the knowledge
index (`source_kind: library`).

## Books

EPUB and PDF files. They come from the e-reader or from a download in the
portal's Browser tab; the same file from both is one entry.

- **Downloaded** ([BROWSE.md](BROWSE.md#downloads)): Pawn keeps the file in
  `{library.dir}/books/` (left out of the search index) and shows **Open the
  PDF** or **Open the file**. It has no text of the book, so there is no Read tab.
- **On the e-reader** ([READER.md](READER.md)): the file stays there, and Pawn
  gets the text as described below.

Once the user marks something in a book, or presses
**Discuss**, the reader sends a card (title, author, contents), the marks, and
then the text, one part at a time.

- **Row**: `library_items`, `kind: book`, `url: book:{sha256[:32]}` of the
  file, so the same file is the same book wherever it lies. `media_meta.book`
  has format, pages, and how many parts exist and have arrived.
- **Text**: `library_parts` (migration 0068), a row per chapter (a PDF without
  an outline: per 20 pages) with its Markdown, hash, pages and summary.
- **Note**: a card in the vault with the summary, the contents and a
  `<!-- pawn:marks -->` section: quotes, notes and answers by chapter. The
  book's text is never in it.

A book is hundreds of times longer than a prompt should be. These rules
(`pawn_server/core/books.py`, limits as constants there) keep it out of
conversations that are not about it, and small in those that are:

| Rule | Limit |
|---|---|
| Chunks have `source_kind: book`, which `search_chunks` leaves out unless that kind is asked for. Marks and the card are found as usual | none by default |
| A chat starts from the card, the chapter's summary, the passage and the marks nearby | 5 500 characters |
| `library_read --id` gives the card and contents; `--part N --from OFFSET` a stretch | 6 000 characters |
| `library_read --find WORDS` gives passages of that book only | 6 of 500 characters |
| A `?` note gets the passage and the chapter's summary, not the book | as a chat |
| Book text is passed as untrusted, fenced | |

Chapters are summarised when the user marks or discusses them; the others at
night, up to 20 a night. The book's summary is made from those. The loop that
indexes and summarises is `run_book_loop` in `pawn-server serve`.

Books are left out of what only fits web pages: link checks, re-read,
narration, duplicates. Deleting one removes its file, parts and chunks; on the
reader it goes back to being an unlinked file and keeps its marks.

In the console: shelf **Books**, or `kind:book`. INFO shows the marks by
chapter and the contents, READ one chapter with the marks painted on it.
Pictures stay on the reader (their caption is shown). `book:` addresses in
Web notes, search and chats open the book here (`portal/src/lib/books.ts`).
Handwriting on a printed PDF page has no passage in the text, so it is listed
but not painted.

## Ask

**Ask** in the reader toolbar, or *Ask about this* on a selection, opens the
page's side chat docked on the right of the popup or web tab. On a narrow
popup it overlays the reader. The chat has origin `{kind: "web", ref: URL,
library_id?, quote?}`, and reopening the page reopens the same chat. Its
first turn is grounded in `_web_origin` (`portal_api.py`):

- when it is a [book](#books), a short start goes in and the agent looks up
  the rest. A book has one chat of its own, plus one per discussed mark;
- when the page is saved, the library note goes in inline;
- when it is not, the reader's article goes in, up to 24 000 characters;
- when the origin carries the page itself (`html` or `page_text`, sent by the
  browser companion's *Ask*), that is extracted with `reader.extract_article`
  instead of reading the URL, so logged-in pages work. On create the HTML is
  reduced to `origin.page_text` (capped), which chat listings leave out.

A fresh web side chat opens with the quote as a blockquote in the composer
(or with `#/chat/{id}?draft=…` text); the first turn then leaves the origin
quote out, since the message already carries it.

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
   The call runs with reasoning off and a capped output; a reply cut off at
   the cap fails the narration, and the player shows the reason.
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
- Shelves: **Music** = uploaded audio items; **Podcasts** = episodes saved
  from feeds (below); **Listen** = narrated articles. The query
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
- Players get a signed, Range-served link (`GET /{id}/media` →
  `/v1/media/{id}?exp=&sig=`), so a three-hour episode starts at once.

## Podcasts

Open a podcast link in the portal (or ask Pawn to save it) and the episode
goes to the library with its show notes, chapters and transcript. Pawn never
touches Spotify's own stream: it finds the show's **public RSS feed** and
downloads the publisher's MP3 from it (`pawn_server/core/sources/`, plan in
[plans/SOURCES.md](plans/SOURCES.md)).

1. **Identify** the episode on its platform. Spotify: the episode page's
   meta tags (title, show, release date, length, show notes), or the Web API
   when `sources.spotify` has an app. Spotify sends that metadata only to
   non-browser clients, hence Pawn's own User-Agent (`sources.user_agent`).
   Apple Podcasts: the iTunes lookup gives the feed and the episode's `guid`;
   older episodes fall back to the episode page. Pocket Casts / Overcast: the
   feed or Apple link on their page. A feed URL: its episodes.
2. **Find the feed**: an RSS link in the show notes first, then iTunes
   search ranked by name and publisher (copies that borrow the name, like
   "Fridman Podcast", rank below the real one), then Podcast Index when
   `sources.podcast_index` has a key. A feed counts only if the episode is in
   it.
3. **Match the episode**: `guid` when known, else title (episode numbers
   must agree) plus release date within ±36 h plus length within 5%. When
   unsure, up to three candidates come back to pick from; a show link lists
   its ten latest episodes.

No feed carries it → "can't be saved, it may only exist on Spotify". Shows
that are Spotify-only (exclusives, paid audiobooks) stay that way; there is
no DRM workaround.

Saving is a background job (`source_save`): the MP3 streams to disk
(`{state_dir}/sources/tmp`, capped by `sources.max_download_mb`) and is
uploaded under `{library.dir}/podcasts/{id}.mp3`, which backups skip unless
`backup.include.podcast_audio` (the feed can give it again). The item is a
`kind: audio` item with `media_meta.podcast` (show, feed, guid, chapters,
transcript status, alternatives); `url` is `podcast:{hash(feed, guid)}`, so a
second save of the same episode returns the first. The note gets managed
sections `shownotes`, `chapters` and `transcript` after `## Notes`; that text
feeds search, Ask, `library_read` and enrich (tags, summary).

Transcripts, first hit wins: a `<podcast:transcript>` file (VTT, SRT,
Podcasting 2.0 JSON, HTML) or a transcript page linked from the show notes,
read with the reader and kept only when it is on the show's own site and long
enough (2,000+ words for episodes of an hour or more). Chapters: the feed's
`psc:chapters` or `<podcast:chapters>` JSON, else timestamp lines in the show
notes (`(1:00:17) - Leaving OpenAI`).

- Portal: **Add from link** in the Library toolbar (key `a`; it offers a
  link on the clipboard) takes a podcast link or any page: a page is saved as
  an article, a podcast link shows the source card. The same card
  (`SourceCard.vue`) sits above the reader when you open a podcast link in
  the link preview: **Save episode** (into the open collection), the
  candidates to pick from, or why it can't be saved. While saving it follows
  the job (`downloading 64 of 157 MB` → chapters and transcript → stored,
  `lib/sources.ts`) and ends on "In your library". The Library's Podcasts
  shelf; the inspector lists chapters (click to play from there), the
  transcript source and the other places the episode lives.
- API: `GET /v1/portal/sources/claims?url=`, `POST /v1/portal/sources/resolve`
  (`{url, guid?, feed_url?}` → bundle, no download), `POST
  /v1/portal/sources/save` (202 with the job; 409 with candidates to pick).
- Agent: `library_save --url` routes podcast links here and starts the job;
  `library_save --podcast 'SHOW' --episode NUMBER|'TITLE'|latest` finds the
  episode by name in the show's own feed, with no link (`sources.resolve_podcast`);
  with candidates it asks, then calls again with `--guid` and `--feed`.
  `media_play --shelf podcasts`.
- CLI: `pawn-server sources resolve URL [--json]`, `pawn-server sources save
  URL [--collection] [--tags] [--background] [--guid --feed]`.

## Player

The portal has one player, the **Deck** (`components/deck/PlayerDeck.vue`,
`stores/deck.ts`). It floats above every tab, so music goes on while you work
elsewhere.

- **Three sizes**: a chip (collapsed), a bar (artwork, transport, position,
  volume, speed) and the console (bar plus spectrum and queue). `g m` opens
  and collapses it. Drag its header to any corner; the queue's height is
  adjustable. Narrow screens get a bottom bar and a full-height sheet.
- **Queue**: double-click or **Play** replaces it; **Play next** and **Add to
  queue** extend it. Drag rows to reorder, remove them, clear what has played,
  or save the queue as a playlist. Shuffle (a new queue starts with the chosen
  track, then all the others in random order), repeat off / all / one.
- **Keys** while the Deck has focus: `space` play/pause, `←/→` seek 10 s,
  `shift ←/→` previous/next track, `↑/↓` move in the queue, `enter` play,
  `delete` remove, `esc` collapse. The system's media keys work too.
- **One queue everywhere.** It lives on the server (table `player_queue`), so
  another browser or a phone shows the same tracks at the same second. One
  client at a time holds it and makes sound; the others are remotes and show
  who is playing, with **Play here** to move the sound. A browser that may not
  start audio by itself shows **Press to play**.
- **Assistants** share it: what a device is asked to play becomes the queue, a
  bare "play" on a device continues what you were hearing, and a command given
  in the portal or to the agent reaches whoever holds it. Queue edits made in
  the portal (reorder, remove, shuffle) do not rewrite the queue a device
  already received; added tracks are appended to it.
- **Spectrum**: real on wide screens with a mouse. On phones and tablets it is
  decorative, because routing audio through Web Audio there can silence
  playback when the screen locks.
- Narrated articles play in the Deck too (the article's audio bar is a remote
  for it). Meeting recordings keep their own player; starting one pauses the
  other.

API (`pawn_server/core/player_api.py`, `/v1/portal/player`): `GET ""`,
`POST /queue {op, rev?, …}` (`replace|add|next|remove|move|clear|clear_played|
shuffle|repeat`; a stale `rev` is 409), `POST /control {op}`, `POST /claim`,
`POST /report`, `GET /stream` (SSE `state`).

### Devices that follow the queue

The Android app is a full player on the same queue, with its own device token
(`pawn_server/core/device_player_api.py`):

- `GET /v1/devices/{id}/player`, `POST …/player/queue|control|claim|report` and
  `GET …/player/stream` mirror the portal routes; the client id is
  `device:{id}`. `queue` also takes `claim: true` (take the queue over in the
  same step, so the previous holder never starts what is meant for this device)
  and `position_s` (where a `replace` starts).
- While its stream is open a device **follows** the queue: pause, jump, append
  and "Play here" reach it through the state, and the server sends it no
  `media_*` commands for them. When the stream closes, commands are used again.
- `POST …/media/resolve` with `share: false` answers without touching the
  shared queue; `POST …/media/sign {item_ids}` gives fresh links for tracks the
  device already knows.
- `GET …/media/groups?by=album|artist|show` lists albums, artists and podcast
  shows; `GET …/media/items?by=&group=` opens one. `sort` is
  `saved|title|artist|played`.
- `…/media/playlists` has the playlist routes below. `GET|POST …/media/liked`
  reads and toggles likes, kept in an ordinary playlist named **Liked**.

## Playlists

A playlist is an ordered list of items, kept in the database only
(`library_playlists`, `library_playlist_entries`). Unlike a collection, an item
can be in several playlists, and more than once. Deleting an item takes it out
of them; merging duplicates keeps the entries on the item that stays.

- Make them in the rail's **Playlists** section (drag to order, right-click to
  play, rename, colour or delete), from a selection (**Playlist** in the bulk
  bar, or `p`), or by saving the queue.
- The agent uses `library_playlist` (list, show, create, add, remove, rename)
  and `media_play --playlist`. "Play the playlist road trip" also works by
  voice: a name that is no collection is looked up as a playlist.

API: `GET|POST /v1/portal/library/playlists`, `GET|PATCH|DELETE
/playlists/{id}`, `POST /playlists/{id}/entries`,
`POST /playlists/{id}/entries/remove`, `PATCH /playlists/{id}/entries/{entry}`.

## Listening view

For Music, Podcasts, a playlist or a collection that holds tracks, the Library
shows covers and track lists instead of the article table
(`components/library/listen/`).

- **Albums | Artists | Tracks | Collections**; a card opens its tracks, the
  button on it plays them.
- Track list: double-click or `enter` plays from there, `q` adds to the queue,
  `Q` plays next, `p` adds to a playlist, `x` selects. Inside a playlist, drag
  rows to reorder and `delete` takes one off.
- The toolbar's info button brings back the inspector; a collection can be
  switched back to the table.
- **Covers** come from the file's embedded art (needs `ffmpeg`) or the podcast
  feed, at most 512 px, served signed from `/v1/media/{id}/cover`. A track
  without one gets generated art. `pawn-server library covers` extracts them
  for tracks added before this.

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
- **Targets**: `{latest}`, `{collection}` (fuzzy name; a playlist name works
  too), `{playlist}`, `{item_id}`,
  `{query}` (keywords, then the knowledge index), `{shelf: listen|music|unread}`,
  plus `kind`, `shuffle`, `limit`. An empty target resumes what this device
  last paused (or the shared queue, if that is newer), else the Listen queue.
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
read-only: uploads, collections, tags and archive stay in the portal
(playlists and likes can be edited, see above). Both take the device token (or the shared one).

- `GET /v1/devices/{id}/media/library` → `{collections, shelves, resume,
  playlists}`. `playlists` are `[{id, name, color, count, seconds,
  cover_url?}]`.
  `collections` are `[{name, color, count, seconds}]` in the portal's order,
  counting playable items only; empty ones are left out. `shelves` is
  `{listen, music, podcasts}`, each with `{count, seconds}`. `resume` holds up to five
  items started and not finished, latest first.
- `GET /v1/devices/{id}/media/items?collection=|playlist=|shelf=listen|music|podcasts|q=|by=&group=&sort=&limit=&offset=`
  → `{items, total}`.
  - A collection keeps its track order and includes articles not narrated
    yet.
  - `q` matches keywords, then meaning, as voice does.
  - With no filter you get everything with audio, newest first. `limit` is
    at most 100.
- **Entries** are the queue entries of `resolve` (`item_id, title, kind,
  url, collection?, artist?, album?, podcast?, cover_url?, seconds?,
  start_s?`) plus `ready`, `position_s`, `played_at`, `saved_at` and an
  episode's `chapters`. `url` is there only when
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
  - Books;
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
  is:audio kind:book before:2026-11 after:… words`.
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
- `GET /{id}/parts` (a book's contents and marks, no text),
  `GET /{id}/parts/{part}` (one chapter);
- `POST /bulk {ids, op, args}`, `POST /undo {token}`;
- `GET /duplicates`, `POST /merge {keep, ids}`;
- `GET /tags?suggest=`, `POST /tags/rename {from, to}`;
- `GET|POST /collections`, `DELETE /collections/{name}`;
- `POST /check {ids?}`.

## Agent

The agent has three CliTools (`pawn_agent/tools/cli/library.py`), used by
skill `library` (and `library_save` in `browse`):

- `library_search`: by meaning and by the console's query words;
- `library_read`: an article, or a [book](#books) by part or by words;
- `library_save`.

Playback tools (`pawn_agent/tools/cli/media.py`, also in skill `library`):
`media_play`, `media_find`, `media_control`, `media_now` (see
[Voice playback](#voice-playback)). Without `--device` they drive whoever
holds the queue, else an open portal, else an assistant. `library_playlist`
manages [playlists](#playlists).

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
  - links older than `library.check_interval_days` are checked;
  - up to 20 chapters of [books](#books) are summarised, within the budget.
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

sources:                     # podcast links (see Podcasts)
  enabled: true
  max_download_mb: 1024      # one episode download
  user_agent: ""             # empty: Pawn's own (Spotify hides metadata from browser UAs)
  timeout_s: 20
  podcast_index: {key: "", secret: ""}             # optional feed search
  spotify: {client_id: "", client_secret: ""}      # optional; page metadata otherwise

backup:
  include:
    podcast_audio: false     # episodes under {library.dir}/podcasts/
```

The live fields are in Settings → Library, and `library.model` is under
Models.

## Tests

- `tests/test_library.py`: save / re-save / notes, enrich and rejections,
  bulk + undo, the query language, duplicates and merge, tags and
  collections, link checks, the API, web-origin grounding, the night job,
  the brief and the CLI;
- `tests/test_books.py`: parts and card, the search exclusion, the limits of
  chats and tools, marks, summaries, deletion;
- `tests/test_narration.py`;
- `tests/test_media.py`: audio uploads, signed URLs and Range, the
  resolver, narrate-then-play, device routes (resolve, progress, library
  browsing) and the media CliTool;
- `tests/test_playlists.py`: playlists, the shared queue (revisions, shuffle,
  takeover, device hand-over and remote control), the API and stream, cover
  extraction and the agent tools;
- `tests/test_sources_podcast.py`: the podcast resolver (Spotify, Apple,
  show and feed links, look-alike feeds, date/number matching, candidates,
  Spotify-only shows), transcripts and chapters, saving into the library,
  the download cap, backups, the API and the job;
- reader and fallback cases in `tests/test_link_preview.py`;
- portal: `src/lib/library.test.ts`, `src/lib/books.test.ts`, `src/lib/reader.test.ts`,
  `src/lib/sources.test.ts` (save progress), `src/lib/queue.test.ts`.
