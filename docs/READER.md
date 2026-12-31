# Pawn Reader

An Android app for a 10" BOOX e-reader: an encrypted copy of the
[Library](LIBRARY.md) that works offline, is marked up with the pen, and sends
every mark back to Pawn as material to think with. It also reads the EPUB and
PDF files on the device; see [Books](#books).

The app is the `:reader` module of `../pawnai-assistant-android` (its design,
build and device notes are in that repository's `docs/READER.md`). This page
covers the server side.

| Piece | Where |
|---|---|
| Pairing, routes | `pawn_server/core/reader_api.py` |
| Manifest, offline edits, images, ink | `pawn_server/core/reader_sync.py` |
| What marks feed (reading ink, "?" answers, search, boards) | `pawn_server/core/annotation_flow.py` |
| Books from the device | `pawn_server/core/books.py`, table `library_parts`, migration 0068 |
| Profile of a "?" turn | `pawn_agent/core/margin_profile.py` |
| Night links | `pawn_agent/core/emergence/library_night.py` (`link_annotations`) |
| Table | `annotation_ink`, migration 0067 |
| Contract with the app | `contracts/reader/anchors.json` |

## Pairing

Portal → **Assistants** → **Pair e-reader** shows the server address, a code
and, when Pawn serves TLS itself, the certificate's fingerprint.

- The code has 8 characters, works once and lasts 10 minutes. Ten wrong tries
  void every open code. Codes live in the process: a restart voids them.
- `POST /v1/devices/pair` swaps the code for a device of kind `reader` and its
  token. That token opens `/v1/devices/{id}/reader/*` and nothing else; the
  reader never learns the shared API token.
- Readers do not count when a tool looks for "the" device
  (`resolve_device`), so pairing one does not disturb the assistants.
- Revoke the reader in the Assistants tab. It stops syncing at once and keeps
  what it already holds, still encrypted.

A self-signed certificate (`make ssl-cert`) is pinned by the app after the user
compares the fingerprint. Behind a proxy with a trusted certificate the system
checks it as usual. Plain `http://` works after a warning.

## Sync

All under `/v1/devices/{id}/reader/`:

| Route | Purpose |
|---|---|
| `GET manifest` | `{id: rev}` of every article and mark, and the collections |
| `POST items`, `POST annotations` | Details of the ids whose rev changed |
| `GET items/{id}` | The article as Markdown |
| `GET items/{id}/image?src=&width=&gray=` | One picture of that article, sized for the panel |
| `GET items/{id}/audio` | The narration, with ranges |
| `POST items/{id}/narrate`, `GET voices` | Ask for a narration |
| `POST changes` | Offline edits, in order |
| `GET books/{ref}/parts` | Hashes of the parts of a book that Pawn has |
| `PUT books/{ref}/parts/{n}` | One part: Markdown, and on a PDF where each page starts |
| `GET search?q=` | Library search, ids only |
| `GET boards`, `POST boards/{board}` | Send a mark to a board |
| `POST unpair` | The reader deletes itself |

- The manifest lists everything, so deletions need no tombstones: what is not
  in it is gone.
- `changes` can be sent twice without harm (ids come from the reader). Each
  change gets its own result, so one refused edit does not block the rest.
- Ink from the reader always wins. When a note's text changed on both sides,
  both versions are kept. A mark deleted in the portal stays deleted, unless
  the reader edited it afterwards.
- Only pictures that are in the article are fetched, through the guarded
  fetcher (`sources/fetch.py`).
- Missing things answer **410, never 404**: the IP guard bans addresses that
  collect 404s, and a sync may well ask for articles deleted meanwhile.

## Marks

A mark is an ordinary portal annotation with `target_kind: web` on the
article's address, so the portal's reader shows it like its own. Handwriting
sits beside it in `annotation_ink`: strokes, transcript, state, question and
answer. The portal draws the ink in the annotation popover
(`GET /v1/portal/annotations/{id}/ink`). Deleting the annotation deletes the
ink. Ink is never part of a share.

`run_annotation_loop` (in `pawn-server serve`) works on them:

1. **Reads the ink** with the background vision model. When the model is not
   sure, the note is `unclear` and the reader asks what it says; nothing is
   guessed. A correction made on either side is final. A model that is down is
   tried again after 5 minutes, three times. Without a vision model the ink
   waits.
2. **Answers questions.** A note starting with `?` gets one background turn
   with read-only tools (library, annotations, knowledge and note search). The
   article is passed as untrusted text. The answer goes back to the margin and
   into the annotation's side chat, where the talk can go on in the portal.
3. **Indexes** quote, note and article title for meaning search
   (`knowledge_chunks`, `source_kind: annotation`), for every web annotation,
   not only the reader's. The agent reads them with the CliTool
   `annotations_search`.

The night job links fresh notes to open threads and questions (provocation kind
`annotation_link`); the user's own words weigh more than the article's text. A
mark can be sent to a board from the reader or from the portal's popover: card
`ann:{id}`.

## Books

What Pawn does with a book is in [LIBRARY.md](LIBRARY.md#books). On the wire:

- `manifest` says `capabilities: ["books"]` and lists `books`. Until the
  reader has seen that, it holds its book edits back, so an older server never
  refuses them.
- `changes` takes `book.put` (the card, always before the marks on it) and
  `chat.open` (**Discuss**, for books and articles). `chat.open` returns the
  chat that is there already, so it can be sent twice.
- Text goes up after the edits, only the parts whose hash Pawn does not have:
  an upload that was cut continues where it stopped.
- A book is named by `book:{hash}` everywhere, never by a path. Folders of the
  device are not sent; a file's name only when it has no title of its own.
- A mark on a book has more in its anchor: `part` (the offsets count from the
  start of that part), `label` (the chapter) and, for ink on a printed PDF
  page, `pdf_page` and `pdf_at`.

## Anchors

The reader and the portal must agree on where a mark sits. `lib/anchoring.ts`
is the reference; `portal/src/lib/readerContract.test.ts` writes
`contracts/reader/anchors.json` (`UPDATE_CONTRACTS=1 npx vitest run
readerContract`), and the app's `ContractTest` must reproduce it. Run
`scripts/sync-contracts.sh` after a change.

## Tests

`tests/test_reader_api.py` (pairing, token scope, manifest, repeated and
conflicting edits, pictures), `tests/test_annotation_flow.py` (ink states,
questions, index, night links, boards), `tests/test_books.py`, the ink case in `tests/test_shares.py`,
`portal/src/lib/readerContract.test.ts`.
