# Plan: Sources (save what a link points to)

Status: phases 1–2 (podcast resolver, save job, transcripts, chapters) built
2026-12-11 and documented in [LIBRARY.md#podcasts](../LIBRARY.md#podcasts);
phases 3–5 and the other resolvers are a backlog. Device browsing
(`contracts/voice/media_library.json`) still has only Listen and Music shelves:
a Podcasts shelf there needs the assistant clients updated first. Scope: give Pawn one way to take a link to
*something* (a podcast episode, a talk, a paper, a thread), find the open copy
behind it, and save that copy with its companions (transcript, show notes,
chapters, abstract) where it belongs: usually the Library, sometimes the
diarize queue or Captures.

The reader ([LIBRARY.md](../LIBRARY.md)) already does this for one kind of
link: a web page becomes an article in Markdown plus metadata. Sources makes
that the first of several resolvers instead of the only path.

Decisions already made:

- **Open copies only.** A resolver finds a copy the publisher makes available
  (an RSS enclosure, an open-access PDF, published captions). It never strips
  DRM, never bypasses a paywall and never downloads a platform's protected
  stream. When there is no open copy (a Spotify-exclusive show, a paid
  audiobook), it says so plainly and offers to save a link card.
- **Resolve and save are two steps.** Resolving is fast and downloads nothing
  but metadata; it returns a *bundle* the user (or the agent) can look at.
  Saving runs as a background job, because the primary file can be hundreds
  of MB.
- **The bundle decides nothing about the destination.** A bundle lists the
  destinations it fits; the caller picks one. Most go to the Library, a
  meeting recording goes to the diarize queue.
- **The reader is the fallback resolver.** A URL that no resolver claims
  behaves exactly as today.
- **Following a source reuses pulses.** A resolver that knows a feed can be
  followed; new entries are resolved and saved by a pulse, not by a separate
  subscription system (phase 3).

## Concepts

### Bundle

```python
@dataclass
class Bundle:
    resolver: str             # "podcast", "reader", "arxiv", …
    identity: str             # stable id used to skip duplicates
    title: str
    source_url: str           # the link the user gave (Spotify, Apple, …)
    canonical_url: str        # the publisher's own page, when known
    primary: Asset | None     # the main file; None = link card only
    companions: list[Asset]   # transcript, notes, chapters, cover, abstract
    meta: dict                # resolver-specific (show, published, duration…)
    alternatives: list[str]   # other places it exists (Spotify, Apple, RSS)
    destinations: list[str]   # "library_audio", "library_article", "diarize", …
    unavailable: str = ""     # why there is no open copy, when there is none
    candidates: list[dict]    # near matches when the resolver was unsure

@dataclass
class Asset:
    role: str                 # "audio" | "video" | "pdf" | "article" | "transcript" | "chapters" | "cover" | "notes"
    url: str = ""             # fetched at save time
    text: str = ""            # inline content (show notes, chapters JSON)
    mime: str = ""
    size: int | None = None
    format: str = ""          # "vtt", "srt", "html", "podcast-chapters", …
```

### Resolver

```python
class Resolver(Protocol):
    name: str
    def matches(self, url: str) -> bool: ...
    def resolve(self, url: str, *, cfg) -> Bundle: ...
```

Resolvers live in `pawn_server/core/sources/` and are tried in a fixed order;
the first that `matches` wins; `reader` is last and matches everything.

### Where it plugs in

| Surface | Today | With Sources |
|---|---|---|
| Portal link preview | Reader, Save | A resolver match adds a card ("Podcast episode · Lex Fridman Podcast · 3 h 47 min · transcript found") with **Save episode** |
| `library_save` CliTool | Reader only | Routes through the registry; the agent says what it saved |
| `POST /v1/portal/library` | Reader only | Unchanged; new `/v1/portal/sources/*` routes alongside |
| Browser extension | Capture/Chat | Later: a chip on pages a resolver claims |

## Resolver backlog

| Resolver | Matches | Primary | Companions | Destination | Notes |
|---|---|---|---|---|---|
| **podcast** (phase 1) | Spotify, Apple Podcasts, Pocket Casts, Overcast, RSS/Atom feed URLs | RSS enclosure (MP3/M4A) | `<podcast:transcript>` or transcript page, show notes, chapters, cover | Library audio | Detailed below |
| youtube | youtube.com, youtu.be | Captions only by default; audio behind a setting | Captions as transcript, chapters from the description | Library audio or article; diarize on request | yt-dlp downloads sit in a grey zone of YouTube's terms, hence off by default |
| paper | arxiv.org, doi.org, Semantic Scholar | Open-access PDF (arXiv, Unpaywall) | Abstract, authors, references | Library + file index | PDF text is already indexed by `file_index.py` |
| newsletter | Substack, Ghost | Article (reader) | Post audio version when published | Library article | Mostly the reader plus an audio companion |
| discussion | Hacker News, Reddit, Lobsters | The linked article (reader) | Top comments | Library article | Comments as a managed section |
| thread | X, Bluesky, Mastodon | Thread unrolled to one note | Images | Library or Captures | Bluesky/Mastodon have open APIs; X likely needs the server browser |
| repo | github.com | README | Description, latest release notes | Library | |
| recording | Teams/Zoom/Drive share links | The recording | | **diarize queue** | Usually needs a login: server browser + `needs_human` |
| book | Gutenberg, LibriVox | EPUB/text or LibriVox MP3s | | Library | Public domain only |
| slides | SpeakerDeck, SlideShare | PDF | Linked talk video | Library | |

## Phases

1. **Podcast resolver + save job** (below). Builds the registry, the bundle,
   the streaming download and the Podcasts shelf.
2. **Transcripts and chapters for podcasts.** `<podcast:transcript>`, a
   transcript page linked from the show notes, chapter JSON.
3. **Follow a show.** A feed pulse: new episodes are resolved and saved (or
   proposed in the Inbox), listed in the morning note.
4. **Transcribe on demand.** Send an episode with no transcript to the
   diarize queue as `kind: ambient`, so no Items are extracted from someone
   else's show; the transcript comes back into the episode note.
5. **More resolvers**, in the order the backlog lists them.

---

## Phase 1–2 in detail: the podcast resolver

Worked example (checked by hand on 2026-12-10):
`https://open.spotify.com/episode/7Cc2IgwpnRm2OS32OWIPqX`

1. The Spotify page (plain GET with a browser User-Agent, 311 kB) carries
   `og:title` = "#506 – Threat of Superintelligent AI and the Future of Human
   Civilization", `og:description` = "Lex Fridman Podcast · Episode",
   `music:release_date` = `2026-12-01T23:58:00Z`, `music:duration` = `13660`,
   and the show notes in `description`, which include
   `RSS: https://lexfridman.com/feed/podcast/` and
   `Transcript: https://lexfridman.com/daniel-kokotajlo-transcript`.
   oEmbed gives only the title and `type: video` (a video podcast on Spotify;
   the feed still carries audio).
2. iTunes search for the show returns **three** "Lex Fridman Podcast" feeds:
   the real one (artist Lex Fridman), an unofficial acast copy and a summary
   show on Spreaker. A name match alone is not enough.
3. The real feed (2.1 MB, 506 items) has the episode first: exact title,
   `pubDate` 75 minutes before Spotify's date, `guid`
   `https://lexfridman.com/?p=7841`, enclosure
   `media.blubrry.com/…/lex_ai_daniel_kokotajlo.mp3`, which redirects twice
   and ends at 200, `audio/mpeg`, 164,441,264 bytes, `accept-ranges: bytes`.
   No `<podcast:transcript>` tag.

### Module layout

```
pawn_server/core/sources/
  __init__.py      registry: RESOLVERS, resolve(url, cfg) -> Bundle
  bundle.py        Bundle, Asset, SourceError, Unavailable
  fetch.py         guarded GET (reuse link_preview's SSRF guard), streaming
                   download to a temp file with sha256 + size cap + progress
  feeds.py         fetch + parse RSS (feedparser), ETag/Last-Modified cache
                   under {state_dir}/sources/feeds/
  podcast.py       the podcast resolver (identify → find feed → match episode)
  podcast_extras.py  chapters + transcript parsing (phase 2)
  save.py          bundle -> destination (library audio first)
pawn_server/core/sources_api.py   /v1/portal/sources/*
pawn_server/cli/sources_commands.py  pawn-server sources resolve|save
```

### Step 1: identify the episode

One small identifier per platform, each returning
`EpisodeHint(show, title, published, duration_s, publisher, feed_hints, notes, transcript_hints)`:

| Platform | How |
|---|---|
| `open.spotify.com/episode/{id}` | GET the page; parse `og:title`, `og:description` (`{show} · Episode`), `music:release_date`, `music:duration`, `description`. Fallback: the server browser (`browse_read`) when the plain GET is blocked. Optional: Spotify Web API (`sources.spotify.client_id/secret`) when configured. |
| `open.spotify.com/show/{id}` | Same page parsing; a show link resolves to the show (pick an episode, or follow it in phase 3). |
| `podcasts.apple.com/…/id{show}?i={episode}` | iTunes Lookup `?id={show}&entity=podcastEpisode&limit=200` returns `feedUrl` **and** `episodeGuid`: no fuzzy match needed. |
| `pca.st`, `overcast.fm` | Their public pages link the feed or the Apple id; parse, then continue as Apple/RSS. |
| A feed URL | Parse directly; the user picks an episode (or the latest). |

`feed_hints` are URLs from the show notes that look like feeds (`RSS:` label,
`/feed`, `.rss`, `.xml`, `feeds.` hosts). `transcript_hints` are links whose
label or path contains `transcript`.

### Step 2: find the feed

Try in order, stop at the first feed that **contains a matching episode**
(step 3). A feed that parses but has no match is not accepted.

1. `feed_hints` from the show notes.
2. iTunes Search `media=podcast&entity=podcast&term={show}`, ranked by:
   exact `collectionName` match, then `artistName` matching the publisher
   (from Spotify's page or the feed's `itunes:author`), and dropping names
   with extra words (`… | 5 minute podcast summaries`).
3. Podcast Index search by title, when `sources.podcast_index.key/secret` is
   set.

Nothing found → `Bundle(unavailable="No public feed found for this show; it may be Spotify-only.")`.

### Step 3: match the episode

Score every feed item:

- **guid**: exact match wins outright (Apple gives it).
- **title**: `library.similarity` on titles normalised (case, dashes,
  `#506`/`Ep. 506`/`506.` episode-number prefixes compared separately).
- **date**: within ±36 h of the hint (the example is 75 minutes apart).
- **duration**: within 5% of `itunes:duration` when both are known.

Accept the best item when title ≥ 0.9 and the date fits, or title ≥ 0.75 and
date and duration both fit. Otherwise return the top three as `candidates`
and let the user pick (the portal card shows them; the agent asks).

### Step 4: the bundle

```
resolver: podcast
identity: podcast:{sha1(feed_url + "\n" + guid)[:32]}
title: "#506 – Threat of Superintelligent AI and the Future of Human Civilization"
source_url: the Spotify link
canonical_url: item <link> (the episode page)
primary: Asset(role=audio, url=enclosure, mime=audio/mpeg, size=164441264)
companions: notes (item description, cleaned to Markdown), chapters, transcript hint, cover
meta: {show, publisher, feed_url, guid, published, duration_s, episode_no, explicit}
alternatives: [spotify link, apple link if known, feed url]
destinations: [library_audio]
```

Resolves are cached for 15 minutes by input URL (same as the reader cache),
so the portal card and the Save click do not resolve twice.

### Step 5: save (background job)

New job kind `source_save` in `pawn_server/core/jobs.py` (`JOB_KINDS`), with
progress events `resolving → downloading (n %) → storing → transcript → done`.

1. **Skip duplicates before downloading**: look up `LibraryItem.url ==
   bundle.identity`; if found, return it (`created: false`).
2. **Stream the enclosure to a temp file** under `{state_dir}/sources/tmp/`,
   hashing as it goes, capped by `sources.max_download_mb` (default 1024).
   The current upload path holds the whole file in memory
   (`await file.read(...)`, then `write_bytes(data)`), which is not fine at
   164 MB and up.
3. **Store it**: add `VaultStore.write_file(key, path, content_type)` using
   boto3 `upload_file` (multipart) in `pawn_core/vault.py`, and split
   `library.add_audio_item` into `add_audio_file(cfg, path, filename, …)`
   (the work) and the existing bytes wrapper (unchanged for uploads).
   `probe_audio` gets a path variant (mutagen and ffprobe both take a path).
4. **The item**: `kind: audio` (see decisions below), `url = identity`,
   `source_url` = the link given, `title`, `site` = show, `author` =
   publisher, `published`, `image` = episode or show cover,
   `media_meta.podcast = {show, feed_url, guid, episode_no, chapters,
   alternatives, transcript: {status, source}}`, `origin = {"source":
   "podcast", "url": …}`.
5. **The note**: the audio header as today, then managed sections
   `<!-- pawn:notes -->` (show notes) and, in phase 2,
   `<!-- pawn:transcript -->`. `## Notes` stays the user's.
6. **Enrich**: with show notes (and later a transcript) there is text to tag
   and summarise, so podcast items start `enrich_status: pending` (uploads
   stay `done`) and go through `library.enrich` like articles.

### Phase 2: transcripts and chapters

Transcript sources, first hit wins:

1. `<podcast:transcript>` on the item: VTT/SRT → Markdown paragraphs with
   `[hh:mm:ss]` stamps; JSON (Podcasting 2.0) the same; HTML through the reader.
2. A `transcript_hint` from the show notes, read with `link_preview.read_page`
   (server browser + trafilatura), kept only when it shares the feed's or the
   episode page's site and is long enough (≥ 2,000 words for a 1 h+ episode).
3. None → `transcript.status: none`, and the inspector offers **Transcribe**
   (phase 4).

Chapters, first hit wins: `<podcast:chapters>` JSON, `<psc:chapters>`, then
timestamp lines in the show notes (`(1:00:17) - Leaving OpenAI`,
`00:00 Intro`). Stored as `media_meta.podcast.chapters = [{start_s, title}]`;
the inspector lists them and a click seeks; `media_control` can later take
"next chapter".

Long transcripts: the example episode is about 40,000 words; the managed
section is capped by `MAX_ARTICLE_CHARS` (400,000), which fits. Ask with Pawn
on the episode is grounded on notes + transcript.

### API, CLI, agent

- `POST /v1/portal/sources/resolve {url}` → `{bundle}` (fast, no download).
- `POST /v1/portal/sources/save {url, candidate?, collection?, tags?}` →
  202 `{job_id}`; progress over the existing job events SSE.
- `GET /v1/portal/link-preview` adds `source: {resolver, title, summary}`
  when a resolver claims the URL, so the preview popup can show the card.
- `pawn-server sources resolve URL [--json]` and
  `pawn-server sources save URL [--collection] [--tags] [--wait]`.
- `library_save --url` routes through the registry; for a podcast it starts
  the job and replies with what it found ("Saving #506 from Lex Fridman
  Podcast, 157 MB, transcript found").

### Portal

- Link preview: the source card with show, title, date, length, size,
  "transcript found / not found", and **Save episode**; candidates as a short
  list when the match was unsure; the `unavailable` reason otherwise.
- Library: a **Podcasts** shelf (audio items with `media_meta.podcast`);
  Music becomes audio items without it. Inspector: show, chapters, transcript
  section, the alternatives as links.
- Mock: `portal/src/api/mock.ts` gets a resolved bundle and a saved episode.

### Config

```yaml
sources:
  enabled: true
  max_download_mb: 1024
  user_agent: ""            # empty: a generic browser UA
  podcast_index: {key: "", secret: ""}
  spotify: {client_id: "", client_secret: ""}   # optional, page parsing otherwise
```

`SourcesConfig` on `AgentConfig`; `max_download_mb` in the Settings registry.

### Dependencies

- `feedparser` (BSD): real-world feeds are messy; ElementTree was enough for
  the example but not for the long tail.
- `mutagen` is already used when present; ffprobe is the fallback.

### Tests (`tests/test_sources_podcast.py`)

Fixtures trimmed from the worked example (Spotify meta tags only, the iTunes
JSON with the three look-alike feeds, a 3-item feed), a fake downloader and
the fake S3 used by the library tests.

- show-notes RSS link wins over search;
- the acast copy and the summary show are rejected;
- a 75-minute date skew still matches; a wrong date with the same title does not;
- Apple `?i=` matches by guid without fuzzy scoring;
- no match → `candidates`; no feed → `unavailable`;
- duplicate identity → no download, `created: false`;
- streaming download respects the cap and computes the hash;
- chapters from show-note timestamps; VTT → Markdown transcript;
- transcript link on another site is ignored.

### Decisions (confirmed 2026-12-10)

1. **`kind: audio` plus `media_meta.podcast`, not a new `kind: podcast`.**
   About a dozen code paths branch on `kind == "audio"` (playback, rename,
   narration exclusion, shelves); keeping the kind means podcasts play,
   rename and skip narration with no changes, and only the shelves look at
   `media_meta.podcast`.
2. **Transcript in the episode note, not a separate article item.** One item
   per episode keeps search, Ask and playback in one place.
3. **Backups grow with episodes.** Backups copy the vault bucket in full; a
   few hundred MB per episode adds up. Options: keep podcast audio under a
   path `backup` skips (the feed can re-fetch it, the guid and URL are in
   the note), or leave it in. Proposed: skip by default, with a config switch.
4. **Download cap** of 1 GB per episode.
