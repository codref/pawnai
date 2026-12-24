# Plan: the Deck (global player), playlists and a listening view

Status: built 2026-12-23; see [LIBRARY.md](../LIBRARY.md#player) for how it
behaves. Differences from this plan: albums and artists are grouped in the
browser (no `/albums` or `/artists` routes), adding to a playlist is not a bulk
op, and the server tests are all in `tests/test_playlists.py`.

Decided: the queue lives on the
server so playback continues on another device; the listening view is inside
the Library; playlists are database-only and the agent must reach them. Builds on
[LIBRARY.md](../LIBRARY.md#audio-items-music-podcasts).

## Problem

- **Playback dies with the page you are on.** The `<audio>` element of a
  library track lives in `AudioDeck.vue`, inside the inspector (and the reader
  toolbar). Selecting another row stops the track.
- **No queue.** One item plays, then silence. Voice assistants already get
  queues (`media.resolve`); the portal does not.
- **Music is shown as articles.** The Music shelf is the article table, with
  read age, relevance and enrich columns. No covers, albums or artists.
- **One grouping only.** An item has a single `collection` column, so a track
  cannot be in two lists and there is no running order independent of filing.

## Principles

1. **Cyberpunk is the design target**, not a theme pass at the end. Every
   phase ships its cyberpunk styling and is not done without it. The default
   skin gets a plain, fully working version of the same layout.
2. **One sound at a time, one place to control it.**
3. **The queue follows you.** It belongs to Pawn, not to a browser.
4. **Collections file, playlists play.** Collections keep their meaning (one
   per item, used by voice and frontmatter). Playlists are new.
5. No new frontend dependency; playback controls never need a model.

## Model

| | Collection (exists) | Playlist (new) | Queue (new) |
|---|---|---|---|
| Items per list | any | any, repeats allowed | any, repeats allowed |
| Lists per item | one | many | n/a |
| Order | `position` | per entry | per entry |
| Lives in | `library_items` | two new tables | one server row |

Albums and artists are **derived** from `media_meta`, with no tables.

Migration `0059_library_playlists.py` (playlists, no vault note):

- `library_playlists`: `id`, `name` (unique), `color`, `position`,
  `cover_item_id` (nullable), `created_at`, `updated_at`.
- `library_playlist_entries`: `id`, `playlist_id` (cascade), `item_id`
  (cascade), `position` float, `added_at`.

`library.merge` must repoint entries to the kept item before deleting the
others. Deleting an item removes its entries; deleting a playlist removes no
items.

Migration `0060_player_queue.py`, one row (`player_queue`): `entries` (JSON
`[{key, item_id}]`), `index`, `position_s`, `state`, `shuffle`, `repeat`,
`holder_id`, `holder_name`, `rev`, `updated_at`.

## One queue, many devices

- Exactly one client **holds** the queue and makes sound: a browser (an id and
  a name such as *Firefox · desktop*) or a voice assistant.
- Every other open portal shows the same queue, track and position with a
  **Play here** button. Pressing it takes over at that second, and the old
  holder pauses.
- Edits (add, reorder, remove) work from any client. Each sends the `rev` it
  saw; a stale one is refused and the Deck reloads, so nothing is overwritten
  silently.
- Changes arrive over `GET /v1/portal/player/stream` (SSE, polling the
  database like the device command stream, so CliTool writes show up too).
- The holder reports position on pause, track change and every 10 s. A closed
  or sleeping holder leaves the last report, and playback continues from there.
- A browser will not start sound without a tap, so a takeover or an agent
  request shows **Press to play** when autoplay is refused.

### Voice assistants

- A bare "play" or "resume" on an assistant picks up the shared queue from the
  current track and second (today it resumes only what that device last
  played). "Continue here" through the agent does the same.
- `media.resolve` returns the queue from the current entry, so existing
  clients need no change. Their progress reports move the shared `index` and
  `position_s` while they hold it.
- Limit: tracks added in the portal *while an assistant is playing* reach it
  through a `media_play` append command. Reorders apply at the next pick-up.

## The Deck

A single `PlayerDeck.vue` mounted in `App.vue`, outside the workspace, owning
the only library `<audio>` element. Tabs, routes and sidebars never touch it.

### States

```
hidden     nothing loaded
chip       ▮▮▯ ♪ 01:12                       (collapsed, corner)
bar        [art] TITLE — artist   ⏮ ⏯ ⏭  ━━━━●───  1.0x  ≡  ▁
console    bar + cover + spectrum + queue
```

```
┌─ // DECK ─────────────────────────────── ▁ ✕ ╲
│ ┌────────┐  NIGHT CITY RUN                    │
│ │ cover  │  artist · album                    │
│ └────────┘  ▂▅▇▃▆▂▁▄▇▅▂▃▆▁                   │
│  01:12 ━━━━━━━━●─────────────────────  04:03  │
│  ⇄   ⏮   ⏯   ⏭   ↻       vol ▮▮▮▯   1.0x     │
│ // QUEUE  7 tracks · 28 min   [save] [clear]  │
│ ▶ 01  Night City Run                   04:03  │
│   02  Chrome Rain                      03:41  │
│   03  Ghost Signal                     05:10  │
╲───────────────────────────────────────────────┘
```

- Drag by the header, snap to corners, resize the queue height. Position and
  size are remembered per browser (as `lib/sidebarLayout.ts` does); the queue
  is not.
- The header names the holder (`▶ ON KITCHEN`), with **Play here**.
- Below `md` it is a bottom bar, and the console is a full-height sheet.
- `✕` stops and clears after a confirm if the queue has more than one track;
  `▁` only collapses.

### Queue

- **Play**, **Play next**, **Add to queue** on any row, album, collection,
  playlist or selection.
- Drag to reorder, remove, clear played, *Save queue as playlist*.
- Shuffle keeps the original order so turning it off restores it; repeat
  off / all / one.
- Stored on the server. After a reload it comes back **paused**.
- A deleted item drops out with a toast; an expired link (403) is re-signed
  and playback resumes at the same second.

### Behaviour

- **Resume** positions: player reports also call the existing
  `library.record_play`. Podcasts and narrations resume per item; music
  starts at 0, except the current track of the shared queue.
- **Media Session API**: hardware keys, lock screen, cover and title.
- **Narrations** (article *Listen*) play in the Deck too. `AudioDeck.vue`
  keeps its narration progress bar and becomes a remote: play, play next,
  add to queue.
- **Session recordings** keep `AudioPlayer.vue`, because it drives the
  transcript. `stores/player.ts` already arbitrates: starting one pauses the
  Deck, and the Deck pauses it.
- **Keys**: `g m` shows or hides the console. With focus inside the Deck:
  `space`, `←/→` seek, `⇧←/→` track, `↑/↓` move in the queue, `esc`
  collapse. `space` elsewhere keeps its current meaning.

## Listening view in the Library

When the shelf is Music, Podcasts or a playlist, `LibraryPanel.vue` swaps the
article table for `components/library/listen/`.

- Rail gains **Playlists** under Collections: create, rename, colour, drag to
  reorder, drop rows on one to add them.
- Segmented header: `ALBUMS | ARTISTS | TRACKS | COLLECTIONS`.
- **Grid** of covers with a play button on hover; opening one shows a header
  (cover, count, total time, *Play*, *Shuffle*) and its track list.
- **Track list**: `#`, title, artist, album, time, "in playlists" dots. The
  playing row is lit and shows level bars. Double click or `enter` plays from
  here; `q` queues, `⇧q` plays next, `p` adds to a playlist.
- A playlist's rows drag to reorder. Bulk bar gains **Play**, **Queue** and
  **Playlist**, with the usual Undo.
- A collection that holds articles too keeps a toggle back to the table.

## Visual language

Built from the existing tokens (`--pawn-neon`, `--pawn-hot`, `--pawn-mono`)
and the notched-tile idiom in `styles.css`.

- **Frame**: square, notched top-right and bottom-left, 1px neon hairline,
  outer glow, `// DECK` and `// QUEUE` labels, mono metadata.
- **Spectrum**: `AnalyserNode` on a canvas, segmented bars, neon body and hot
  peaks. Drawn only while the console is visible and playing.
- **Scrubber**: segmented track with a lit head; podcast chapters are ticks.
- **Track change**: a 200 ms glitch on the title, a scan sweep on the cover.
- **Missing cover**: generated from a hash of album and artist (grid,
  horizon, glyph in two palette colours), so nothing is a grey note icon.
- **Queue**: the current row has the neon left rail used by selected tree
  rows; played rows dim; the drop line is hot pink.
- **Calm text**: no glow behind long titles or lists. Light mode uses the
  deep-cyan tokens with no bloom.
- `prefers-reduced-motion`: no glitch, sweep or spectrum animation (static
  level bars).

One risk to settle in phase 1: routing the element through Web Audio for the
spectrum can silence playback if the browser suspends the context (mobile,
background tabs). Test this first. If it happens, use decorative CSS bars on
narrow screens and keep the real spectrum on desktop.

## Agent reach

Playlists are not in the vault, so the agent reaches them through tools, both
in portal chat and by voice.

| Ask | How |
|---|---|
| "what playlists do I have?" | `library_playlist list`, `show` |
| "play my focus playlist" | `media_play --playlist focus` (`--shuffle`, `--append`) |
| "make a playlist of the Miles Davis tracks" | `library_search`, then `library_playlist create` / `add` |
| "take this track off it" | `library_playlist remove` |
| "continue what I was listening to" | `media_play` with no target: the shared queue |
| "what's playing?" | `media_now`: holder, track, what's next |

- `media_find` returns playlists as well as items, so vague requests can offer
  one.
- `library_playlist` (`list | show | create | add | remove | rename`) joins
  skill `library`. Deleting a playlist stays in the portal.
- **Voice, no client change:** the desktop assistant already turns "riproduci
  la playlist relax" into `{collection: relax}`. When no collection matches,
  the server looks at playlist names, and also accepts `{playlist}`.
- **Locked voice turns** may find and play playlists (`media_*` are already in
  `CHAT_TOOLS`) but not edit them.
- **Where it plays:** a voice conversation means that assistant. In a screen
  chat it is the Deck if a portal is open, else the chosen assistant;
  `--device portal` or a device name overrides.
- `GET /v1/devices/{id}/media/library` gains a `playlists` key and `items`
  takes `playlist=`, for browsing on a device. This needs a `contracts/voice`
  update and a check that both assistant clients accept it.

## Covers

- Extract embedded art with `ffmpeg` (already used by narration) on upload,
  store it as `{library.dir}/media/covers/{id}.jpg`, and record
  `media_meta.cover`.
- `pawn-server library covers` backfills existing tracks.
- Podcasts use the artwork from the feed, fetched once at save time.
- Served by a signed link like the audio; the grid lazy-loads.

## API

Under `/v1/portal/library`:

- `GET|POST /playlists`, `PATCH|DELETE /playlists/{id}`
- `GET /playlists/{id}/entries`, `POST /playlists/{id}/entries
  {item_ids, after?}`, `PATCH|DELETE /playlists/{id}/entries/{entry_id}`
- `GET /albums`, `GET /artists` (grouped, with count, seconds, cover)
- `GET /{id}/cover`
- `bulk` gains `playlist_add {playlist_id}`

Under `/v1/portal/player`:

- `GET ""`, `GET /stream`
- `POST /queue {rev, op: play|next|add|remove|move|clear, …}`
- `POST /claim {holder_id, name}`, `POST /report {holder_id, position_s, state}`

`portal/src/api/mock.ts` gets the same, so the UI can be built against the
mock.

## Phases

Each one is usable on its own.

1. **The Deck and the shared queue.** Global player, server queue, Play here,
   Media Session, narrations routed to it, spectrum check, full cyberpunk
   frame. *Done when* a track keeps playing through tab changes, and a second
   browser takes it over at the same second.
2. **Playlists, agent and voice.** Migration, API, rail section, drag to add,
   reorder, save queue as playlist, the CliTools, playlist targets in
   `media.resolve`, assistant pick-up, `--device portal`. *Done when* "play my
   focus playlist" works in chat and by voice, an assistant continues the
   portal's queue, and merge and delete leave no dangling entries.
3. **Listening view and covers.** Grid, album and artist grouping, track
   list, artwork and generated covers. *Done when* the Music shelf never
   shows an article column.
4. **Browsing on devices.** Playlists in the device library routes, contract
   and client updates.

## Tests

- `portal/src/lib/queue.test.ts`: next/previous, shuffle and restore, repeat,
  reorder while playing.
- `tests/test_player_queue.py`: stale `rev`, takeover, reports from a
  non-holder, assistant pick-up and progress.
- `tests/test_media.py`: playlist targets, the collection-name fallback, which
  tools a locked voice turn gets.
- `tests/test_playlists.py`: CRUD, ordering, repeats, cascade, merge,
  progress, cover extraction.
- A visual pass in both skins, dark and light, desktop and narrow.

## Not included

Gapless playback and crossfade; an equaliser; several queues at once or two
devices playing in sync; smart (saved query) playlists, which would fit later
on the console's query language; a vault mirror of playlists.
