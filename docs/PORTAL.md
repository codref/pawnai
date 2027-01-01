# Pawn Portal

The Pawn Portal is the chat-first web UI for Pawn. It replaces the Obsidian plugin as the main way to talk to the agent, browse the vault and triage coworker output. The Obsidian plugin is frozen: it gets no new features and will be removed once nobody depends on it.

- **Frontend:** `portal/` (Vue 3 + Quasar + TypeScript, Pinia stores, Vite build).
- **Backend:** routers under `/v1/portal/*` in `pawn_server/core/portal_api.py`, `inbox_api.py` and `settings_api.py`, mounted by `pawn_server/core/api_server.py`.
- **Storage:** PostgreSQL `portal_*` tables (migrations `0026_portal`, `0027_portal_index`; models in `pawn_server/core/portal_models.py`). The agent's own memory stays in sallm.

## Running it

```bash
alembic upgrade head               # creates the portal_* tables
make portal                        # vue-tsc + Vite build into portal/dist
pawn-server serve                  # open http://localhost:8000/portal
```

pawn-server serves the build at `/portal` from `api.portal_dir` (default `portal/dist`). Until you build it, `/portal` is simply not mounted. The portal signs in with the same `api.token` bearer token as the rest of the API, and asks for it on first load.

For development:

```bash
make portal-dev                    # Vite on :5173/portal/, proxies /v1 to :8000
VITE_PAWN_MOCK=1 make portal-dev   # in-browser mock API (portal/src/api/mock.ts), no backend
make portal-test                   # vitest + jsdom (portal/src/**/*.test.ts)
```

## Layout

- **Left sidebar: chats.** Saved chats in nested folders, with hierarchical tags (`work/acme/q4`), pin, archive and sorting by updated, created, name or tag. Its open/closed state and width are remembered per browser.
- **Search (header, centre).** One box for chats, messages, clips, annotations, vault files and diarization sessions (title and summary). `#tag` in a query filters by tag; a tag's *Search #tag* in the Tags view fills it in. Results drop down below the box: ↑/↓ move, Enter opens, Ctrl+Enter or Ctrl-click opens pinned, Esc closes and then clears. Ctrl/Cmd+K focuses it from anywhere. On a narrow window it shrinks to an icon. Code: `components/GlobalSearch.vue`, `components/SearchResults.vue`, `stores/search.ts`, `lib/searchHits.ts`.
- **Vault sidebar.** The whole vault bucket, with ages and tags. The scratchpad (`portal.scratch_dir`, default `{agent_root}/Scratch`) is always writable. You can add, edit, move and delete files and folders anywhere in the vault ([Folders](#folders)); only `.obsidian/` and Pawn's own space (`Pawn/Self.md`) are off limits. The agent keeps its own, narrower guard: it reads the whole vault and writes only under `Pawn/`, elsewhere only to notes marked `pawn: editable` ([Who may write where](#who-may-write-where)). Its header's ⋮ menu docks it **Right**, **Left, after chats** (a second column in the left drawer) or **Left, as a tab** (a Chats | Vault switch at the top of the left drawer). The pin switches between **docked** (it takes room beside the page) and **overlay**: only a slim *Vault* handle stays on the page edge, a click slides the vault over the page, and a click outside or Esc slides it back. **Hide** removes the handle too. The header vault button and `g f` show/hide it in any of these. Place, mode, tab and widths are remembered per browser (`lib/sidebarLayout.ts`); a narrow window always uses the overlay. Code: `components/VaultFlyout.vue`, `components/FilesSidebar.vue`.
- **Center: workspace.** VS Code-style tabs for chats, files, clips, Inbox, Settings, Sessions, one session, Day, Speakers and Assistants. Groups can be split side by side or floated as windows. A single-click opens an italic preview tab, which is pinned when you send, edit or double-click. The layout is saved through `GET/PUT /v1/portal/workspace`. An empty group shows Today: the next events, sessions that still need a speaker name, and Plan my day.
- **Header.** Day, Sessions (badge = sessions that still need a speaker) and Inbox. Speakers, Assistants and Settings sit in the overflow menu. `g` then `d`, `s`, `i`, `p` or `a` opens Day, Sessions, Inbox, Speakers or Assistants; `g f` shows or hides the vault. The document button creates a note and lists recent ones ([Notes](#notes)).
- **Save to.** The chip under the vault header names the folder that New note and Upload write to. Clicking a folder in the tree targets it (marked with a bar); the chip's menu resets to the scratchpad, picks the **vault root** or a recent folder. Remembered per browser.
- **Drag and drop.**
  - Chats: drop a chat or folder on any row of a folder (a folder header or one of its chats) to move it there. Empty space below the tree means the top level (Unfiled for chats). Drop a chat on a tag in the Tags view to add that tag. Drop a vault file on a folder to start a chat there with the file attached. Collapsed folders open after a short hover.
  - Files: drop a vault file on a folder to move it; it asks before replacing a file of the same name. Folders can be dragged onto another folder too (it asks first). Drop files or whole folders from your desktop on a folder to upload them there, or anywhere else in the sidebar to upload to the Save to folder. A `.zip` asks first: extract it, or keep it as a file ([Zip archives](#zip-archives)).
  - Workspace: drop a chat or vault file on a tab group to open it there; drop on an edge to split.

### Folders

The vault header has **New folder** and **Upload** (files, or a folder with everything in it). A folder's right-click menu has New folder here, New note here, Upload files / a folder here, **Rename**, **Move to…** and **Delete…**. Move, for files, folders and a multi-selection, and Extract to folder… use one picker (`components/FolderPicker.vue`, `promptFolder`) that filters every folder and creates a path you type.

- An empty folder is a zero-byte `folder/` object, so it survives a reload and syncs to Obsidian.
- Moving a folder copies its files on the server and then deletes the originals; if a copy fails, everything is put back. Tags, appearance, annotations, side chats, recent edits and open tabs follow. Share links to the moved or deleted files are revoked.
- Delete says how many files go with the folder. There is no trash for vault files. `Pawn/` itself can't be moved or deleted.
- Uploading a folder keeps its paths and names. Existing files are never replaced silently: one question covers all of them.

API: `GET|POST|DELETE /v1/portal/files/folders`, `POST /v1/portal/files/folders/move`; `POST /v1/portal/files/upload` takes `path` and `overwrite`. Tests: `tests/test_vault_folders.py`, `portal/src/lib/osFiles.test.ts`.

### Who may write where

The vault guard (`VaultStore.assert_writable`) limits the **agent**. Portal routes that act for the user run inside `pawn_core.vault.user_writes()`, a context that widens it to the whole vault. Never open that context in code an agent turn can reach. Saving one of your notes outside `Pawn/` does not add Properties to it, and its tags stay in the database, unless the note already carries Pawn's `id` or `pawn` fields.

The agent reads everything, including PDF and Word files: `note_read` extracts their text (`--pages 5-9` for a PDF) and `note_search --query` searches the file index over the whole vault. Code: `pawn_core/doc_text.py`.

### PDF files

A PDF opens in Pawn's own viewer (`components/PdfView.vue`, pdf.js) with page number, zoom and selectable text.

- **Select text** for a small bar: Annotate, Clip, Ask, Quote in chat, Copy. The right-click menu has the same actions. A clip ends with a link to the page (`[[file.pdf#page=3|…]]`) that opens the PDF there.
- **Snapshot** saves a figure or table: drag a rectangle and it is drawn again at a higher resolution, stored under `Pawn/Scratch/Snapshots/` and opened as a clip with a link to its page.
- Annotations use the same text anchors as notes. Every page holds its text from the start, so highlights and the browser's Ctrl+F reach pages that are not drawn yet.
- A scanned PDF has no text to select and says so; Snapshot still works. Password-protected files ask for the password.

pdf.js loads only when a PDF opens. `vite.config.ts` copies its character maps, fonts and decoders to `/portal/pdfjs/`.

`![[picture.png]]` in rendered Markdown shows the picture.

### Zip archives

Uploading a `.zip` in the vault sidebar asks whether to **extract into a new folder** (named after the archive, numbered when taken; the zip itself is not kept) or keep the file. A zip already in the vault has **Extract to folder…** in its right-click menu and in its tab; it asks before replacing files. Both work in any folder of the vault. Hidden files, symbolic links and paths that leave the folder are skipped and counted in the toast; password-protected archives are refused. Limits: `portal.unzip_max_files` (2000) and `portal.unzip_max_mb` (500, unpacked). API: `POST /v1/portal/files/upload-unzip` (multipart) and `POST /v1/portal/files/unzip` (`{key, folder, overwrite}`). Code: `pawn_server/core/vault_unzip.py`, tests `tests/test_vault_unzip.py`.

### Uploads behind nginx

nginx refuses request bodies over **1 MB** by default (`413 Request Entity Too Large`), before Pawn sees them. In the `server` block that proxies to Pawn set:

```nginx
client_max_body_size 512m;
proxy_read_timeout 600s;
```

### Browser tab behind nginx

The Browser tab streams over a WebSocket, which nginx does not pass on by itself: the tab then says *The live view could not connect* and Pawn logs `GET /v1/portal/browser/live … 404`. Add this next to `location /`, with the same `proxy_set_header` lines you use there:

```nginx
location = /v1/portal/browser/live {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_read_timeout 1h;
}
```

## Chats

Each portal chat (`portal_chats`) owns one sallm conversation key, `chat:{id}` for chats created in the portal. Messages are posted to `POST /v1/portal/chats/{id}/messages`, which streams the same SSE events as `/v1/pawn/chat` (`progress`, `answer`, `job`, `error`, `done`, plus `chat` when the chat is renamed). The turn runs in its own task: closing the tab or pressing Stop only ends the stream, and the answer is still stored in the chat. `GET /v1/portal/chats/{id}` returns `answering: true` until then, and a reopened chat shows the pending answer and picks it up when it lands. Restarting `pawn-server` does end a running turn.

The portal keeps its own transcript mirror, `portal_messages`. It gives every message a stable id for clips, annotations and forks, and it stores the raw user text with the context (notes, selection, images, origin, written files) in a separate `context` field instead of inside the prompt. The agent never reads the mirror; sallm remains its memory.

- **Auto-naming.** After the first answer, and again every `portal.auto_name_every` messages, the background model (`agent.default`) titles and tags the chat. It stops once you edit the title or tags (`title_auto` / `tags_auto`). Turn it off with `portal.auto_name: false`, or name chats with the model you chat with: see `agent.side_tasks_use_chat_model` under Settings.
- **Forks.** "Fork from here" creates a new chat seeded with the transcript up to that message (`pawn_agent/core/sallm_fork.py`). Only user and assistant turns are copied. Skill frames reset and Lance memory chunks are not copied.
- **Side chats.** "Ask about this" on any text opens a new chat whose `origin` records what it was spawned from (`{kind, ref, quote, anchor}`). Its first prompt is grounded in that quote, file or item.
- **Reading position.** Each chat remembers, per browser (`localStorage` `pawn.portal.chat.read`, last 300 chats), the message at the top of the viewport, the offset into it, and the highest `seq` seen. Opening the chat, or showing its tab again, lands on the first unread message (with a *New* divider) when something arrived since, else back where you left off, else at the bottom. The restore is re-applied while Markdown and images settle, until you scroll. Logic in `portal/src/lib/chatScroll.ts`.
- **Scroll rail.** `ChatScrollRail.vue` sits beside the thread: top, previous/next message (Alt+↑/↓; inside a long answer "previous" first goes back to its start), bottom (Alt+Home/End; the badge counts unread messages), and a minimap with a tick per prompt, a bar per answer (unread ones highlighted) and the viewport. Hovering the minimap names the prompt under the pointer, a click jumps to that turn, a drag scrubs. A *N new messages* pill jumps to the first unread one.
- **Clips.** A few messages, or a selection across them, saved as a `portal_clips` row. A clip can be saved to the scratchpad as a Markdown note.
- **Vault links in answers.** Screen turns (not voice) carry a system rule asking the agent to cite every vault file it read or wrote as `[[full/path]]` (`VAULT_LINKS_RULE` in `pawn_agent/core/sallm_factory.py`). As a safety net, assistant messages render with `MarkdownView` `link-paths`: bare paths in prose (`Pawn/Analyses/x.md`, fragments like `Analyses/x.md`) and inline-code spans that are a path become links when they resolve to an existing vault key; a bare file name links only to a file this chat wrote. Detection is `portal/src/lib/pathLinks.ts`; the DOM text is unchanged, so annotation anchors still match.

### Chat resources

Every vault write made during an agent run is journaled in `agent_run_writes` (migration 0057, `pawn_agent/core/run_writes.py`): `VaultStore` calls its write listeners after each `write`/`write_bytes`/`write_file`/`move`/`delete`, and the journal attributes the write to the current run (a `ContextVar` set by `run_agent_turn` in the server; `PAWN_PARENT_RUN_ID` in CliTool subprocesses, installed by `tools/cli/_boot.py`). So every tool's writes reach the answer's **Wrote** chips and the `files` SSE event, not only the four whose stdout `vault_paths.py` parses (still the fallback).

The **Resources** strip under the chat header (`ResourceDock.vue`, next to the pulse dock) lists the files the chat wrote, newest first: a chip opens the file (unseen dot until you do), **All / +N** drops a list with paths, how often the chat wrote each one, deleted files struck through, and a jump to the answer that wrote it. `GET /v1/portal/chats/{id}/resources` (`pawn_server/core/chat_resources.py`) merges the journal (moves followed to the new key) with older answers' `context.written_files`, so chats from before the journal show their files too; `GET /v1/portal/chats/{id}` carries `resource_count`.

### Archiving messages

Each answer's time line also names the model that wrote it (`gemma4:26b`, full catalog id in the tooltip). The composer's picker is only what your next message will use. Turns store `portal_messages.model` (the requested id, else the background model); messages without one (voice mirrors, older turns) show the model their `agent_runs` row recorded, looked up by `run_id` when the chat is served.

Long chats (a pulse that posts into a chat every hour, say) can archive their old part. In the composer, `/archive 2026-12-01` hides every message created before that day (your local midnight); `/archive 30d` or `/archive 2w` hides those older than that; `/unarchive` brings them all back. The commands run in the portal and never start a model turn. Archived messages get `portal_messages.archived_at` (migration 0058) and are left out of `GET /v1/portal/chats/{id}` unless `?include_archived=true`; the response carries `archived_messages` and `archived_until`, and the chat shows a bar ("N archived messages") with **Show** / **Hide** / **Unarchive**. Search still finds them (hits are marked `archived`); opening such a hit reveals the archived part and scrolls to the message. API: `POST /v1/portal/chats/{id}/archive {before}` (`YYYY-MM-DD`, ISO timestamp, or `Nd`/`Nw`) and `POST …/unarchive`. Archiving only changes what the portal shows: the agent's own memory of the conversation (sallm) is untouched.

### Flagging bad answers

The flag under an answer (or `/flag [note]` for the last one) records a bad answer. Flags and failures that Pawn's own checks find are listed under **System** at the bottom of the chat sidebar, one chat per kind of failure, with the recorded steps on a card. See [QUALITY.md](QUALITY.md).

## Notes

**New document.** The document button in the header creates a note in the scratchpad and opens it for writing, with no name prompt (`g e`, or `Ctrl+Alt+N` also while typing). The file is only created once you type something. Its menu (`g r`) has New note, New encrypted note, the latest documents you edited and Open scratchpad; Today shows the same list as a card. "Latest edited" is `portal_doc_edits` (migration 0062), written by portal saves only, so Pawn's own writes are not in it. API: `GET /v1/portal/files/recent-edits`. Click the name in the note's header to rename it.

**Autosave.** There is no Save button. Every change goes to IndexedDB in the browser first (`lib/draftJournal.ts`), then to the vault 1.5 s after you stop typing, at most every 10 s while typing, and at once on Ctrl+S, blur, tab close and page hide (`lib/draftEngine.ts`, `stores/drafts.ts`). A journal entry is removed only when the server has confirmed that exact text; unsent drafts are recovered and sent at the next start. A browser or machine crash can still lose the last few milliseconds of typing.

- The chip shows **synced**, **syncing**, **local only** (the server can't be reached; it retries) or **conflict**. Click it to save now.
- **Revert** goes back to the text from when editing started; Ctrl+Z undoes it. **Done** shows the preview.
- **Conflict**: the file changed on the server since you opened it. Autosave stops for that note until you choose Keep mine, Take theirs or Save mine as a copy.

A save is one HEAD and one PUT on S3; the file index follows 5 s after the last save.

**Properties.** `PUT /v1/portal/files` stamps Markdown notes with `id`, `title`, `created`, `updated` and `source: portal` (`pawn_server/core/note_meta.py`). Only those frontmatter lines change; `id` and `created` are never rewritten, and `title` follows the first heading until you set another one. Notes Pawn manages (`pawn:` other than `editable`) and encrypted notes are not stamped. The editor shows them in a Properties box above the text.

**Editing tools** (`CodeEditor.vue` with `prose`, `EditorToolbar.vue`, commands in `lib/mdEdit.ts`; clips use them too):

- A formatting bar: undo/redo, headings (Ctrl+Alt+1…3), bold (Ctrl+B), italic (Ctrl+I), strikethrough (Ctrl+Shift+X), code (Ctrl+E), lists, tasks, quote, link (Ctrl+Alt+K), code block, table. Each mark is a toggle and works on the selection or the word at the cursor. Ctrl+Enter ticks a task, or turns a line into one. Pasting a URL over selected text makes a link.
- `[[` lists vault files (`lib/wikiComplete.ts`) and inserts the shortest link that still finds the file.
- Ctrl+F finds and replaces.
- Line numbers count from the top of the file, frontmatter included, as in the source view; click one to copy its line, Shift+click for a range. The bar's # button hides them.
- **Live preview** beside the text, offered when the tab is at least 860 px wide; it follows the editor's scrolling. This and the line numbers are remembered per browser.
- The status line shows cursor position, selection size and word count.

**Preview and source.** The switch in a note's header shows it rendered or as its Markdown source (`components/SourceView.vue`, `lib/sourceView.ts`), frontmatter included, with line numbers and syntax colours. Click a line number to copy that line, Shift+click another one to copy the lines between; with the keyboard, Tab to the numbers, arrows to move, Enter to copy. The last choice is kept per browser. Other text files (YAML, CSV, JSON…) always open in this view. Annotations are made and shown in the preview only; opening one from elsewhere switches to it. In the preview `- [ ]` items are drawn as boxes; the text underneath is unchanged, so annotation anchors still match.

### Encrypted notes

`Name.md.enc` files are encrypted in the browser with WebCrypto (`lib/noteCrypto.ts`: PBKDF2-SHA256, 600k iterations, to AES-256-GCM, new IV per save), which needs HTTPS or localhost. One passphrase opens all of them. Neither it, the key nor the text is sent to the server, so **a lost passphrase cannot be recovered**, and it cannot be changed yet.

- **Remember on this browser** keeps a non-extractable key in IndexedDB, not the passphrase. **Lock** forgets it. Without it the key lasts until reload.
- `portal_note_crypto` holds the salt, the KDF settings and an encrypted check value, which rejects a mistyped passphrase. Each file carries its own salt and settings.
- The content is never indexed, searched, tagged, annotated, shared or attached to a chat, and `pawn_core/vault.py` refuses to write anything but a valid envelope to such a file. Unsent drafts in the browser are encrypted too.
- The note menu's **Encrypt** saves and verifies the encrypted copy, then deletes the original with its index row, knowledge chunks, tags, annotations and shares (`note_store.purge_text`). Backups, S3 versions, Obsidian copies and past chats may still hold the old text. **Decrypt** does the reverse.
- The file name, size and edit time stay visible, so new ones get the neutral name `Locked {date} {time}`.

## Link preview

A plain click on a web link in any rendered Markdown (chat answers, files,
clips, inbox items) opens it in a floating window instead of leaving the
portal. Ctrl/Cmd-, Shift- and middle-click still open a new tab. The window is
not modal: drag it by its header, resize it from any edge or corner,
double-click the header to maximize, Esc to close; its position and size are
remembered in the browser. **Minimize** turns it into a chip that can be
dragged anywhere (`LinkPreviewDialog.vue` holds the tray, `LinkPreviewWindow.vue`
one window): the page, its scroll position and its side chat stay alive, a link
opened meanwhile gets its own window, and clicking the chip restores it. Chips
last until the portal is reloaded. Links whose scheme a model garbled
(`httpshttps://…`, `https://https://…`) are repaired when Markdown renders
(`repairUrl` in `lib/markdown.ts`).

Whether a site may be shown inside another page is in its headers
(`X-Frame-Options`, CSP `frame-ancestors`), which the portal's JavaScript
cannot read, so the popup first asks `GET /v1/portal/link-preview?url=…&origin=…`
(`pawn_server/core/link_preview.py`). The server fetches the page once
(redirects followed, 512 kB read, cached 10 minutes) and returns `framable`,
the `reason` when not, and the page's title, description, image and icon.

- **Framable:** the page shows in a sandboxed iframe, with "Page looks
  blank? Open it in the browser" for sites that still refuse to render.
  Framed pages usually run logged out (browsers block third-party cookies).
- **Not framable** (many big sites: GitHub, Hacker News, NVD…), an error, or
  plain `http` inside an `https` portal: a card with the title, description,
  image and the reason, and **Open in browser**.
- **Reddit posts** (`/r/{sub}/comments/{id}`, `pawn_server/core/reddit.py`):
  reddit.com refuses framing and plain fetches. Page frames Reddit's official
  embed (`frame_url`, the post without comments, loaded by your own browser).
  Reader takes the post and the loaded comments from the server browser's page;
  when Reddit shows it a bot check, the read fails and the popup switches to the
  embed. Other Reddit pages (subreddits, `/s/` and `redd.it` short links) are
  treated like any site.
- The fetch refuses private, loopback and link-local addresses, also after
  redirects, unless `portal.link_preview.allow_private` is true.
- **Reader first** (docs/LIBRARY.md#reader): every page, framable or not, is
  read by Pawn's server browser (`POST /v1/portal/link-preview/read {url}`,
  rendered HTML → trafilatura article in `pawn_server/core/reader.py`, plain
  fetch when the browser is off or away, cached 10 minutes, no model tokens)
  and shown in the reader slate (`components/ReaderView.vue`). The **Reader |
  Page** toggle shows the original (iframe or card). The toolbar has text
  size / serif, **Listen**, **Ask** (the page's docked side chat) and **Save**
  (to the library; then a stamped `ARCHIVED // LIBRARY` badge with its tags).
  Selecting text in the reader offers *Ask about this* / *Save with highlight*.
- **Dock as tab** (header or chip button, or drop the window's header on a tab
  strip) moves the page and its open side chat into a web tab (kind `web`, ref =
  URL, route `#/web?url=…`, `panels/WebPanel.vue`) with the same preview,
  reload and Open in browser; reader links there open new web tabs.

Plan: `docs/plans/LINK_PREVIEW.md`.

## Library

Saved articles, their tags, collections and narrations: the **Library** tool
tab (`g l`, top bar badge = Intake count) is the operator's console for
cleaning and ordering them. Full doc: `docs/LIBRARY.md`.

## Right-click layer

Any element marked `v-target` gets a shared context menu (`portal/src/lib/actions.ts`): Ask about this, Quote in chat or Add to chat context, Open in a new tab, to the side or in a floating window, Fork from here, Save as clip, Annotate, and Copy text, link or path. Panels add their own actions, for example the triage verbs on Inbox items.

## Annotations

A highlight plus a note on any message, file, clip or item (`portal_annotations`, `/v1/portal/annotations`). The anchor is a text-quote selector `{exact, prefix, suffix}` with a `{start, end}` offset hint, computed in `lib/targets.ts`. On every render `lib/anchoring.ts` re-anchors it: exact match, then whitespace-normalized, then a prefix/suffix bridge, then the offset hint. If all of those fail the annotation shows as **orphaned** in the margin. It is never dropped. `lib/highlights.ts` paints highlights with the CSS Custom Highlight API, so the rendered DOM is never wrapped. An annotation can link to a side chat (`side_chat_id`, with `origin.annotation_id` on the chat).

### Web notes

Notes made with the browser companion (`target_kind: web`, docs/BROWSER_COMPANION.md) have their own tool tab, **Web notes** (More menu, `g n`, `#/webnotes`; `panels/WebNotesPanel.vue`, helpers `lib/webNotes.ts`). It lists them grouped by page, newest page first, with server search (`GET /v1/web/notes?q=`, newest 500) and tag chips (a parent tag matches its sub-tags). Each page opens in the link preview, a `web` tab or your own browser; each note can be edited, recoloured, retagged or deleted through `PATCH|DELETE /v1/web/notes/{id}`. The reader view (`ReaderView.vue`, prop `webRefs` = the page's canonical URL, read URL and requested URL) paints the page's web notes on the article text with an inline `AnnotationLayer`: the extension's anchor was measured on the live page, so the quote is found again by exact / normalized / context match (the offset hint only counts when context matches) and is listed as orphaned otherwise. Clicking a note's quote in Web notes, or a web note in search, opens the reader and scrolls to it. Marks on a book from the e-reader (`book:` address) are listed too and open the book in the Library. Edits on either side are mirrored (`annotations.applyLocal`).

### Trail

The browsing history recorded by the browser companion (docs/BROWSER_COMPANION.md#trail) has a tool tab, **Trail** (More → Trail, `g h`, `#/trail`; `panels/TrailPanel.vue`, helpers `lib/trail.ts`). Without a query it is a timeline: Today / 7 days / 30 days / All, grouped by local day, one line per page per day (time of the latest visit, visits that day, time in front, an icon when the text was kept). With a query it calls `GET /v1/web/search` and lists pages best first with a snippet. A domain link filters to that site. Each row opens the page in the link preview, a `web` tab or the browser, shows its kept text and visits, or deletes the page. **Forget…** removes the last hour or the filtered site; each day has **Forget day**. Settings → **Browser history** holds `web_trail.*` (on/off, text threshold, retention, never-record list, semantic index).

## File index and tags

`pawn_server/core/file_index.py` extracts searchable text into `portal_file_index`: Markdown and plain text, PDF (`pypdf`), DOCX (`python-docx`), and a one-line caption for images when the background model is vision-enabled (`portal.index_images`). Files over `portal.index_max_bytes` are skipped. Portal writes index the file immediately. `pawn-server serve` also reconciles the whole bucket every `portal.index_interval_seconds` (0 disables the loop), to catch Obsidian Sync and agent writes. `POST /v1/portal/files/reindex` forces a full pass.

File tags are written to the note's frontmatter `tags:` when the note is writable Markdown, and to `portal_file_tags` otherwise. Renaming a tag (`POST /v1/portal/tags/rename`) rewrites chats, clips, annotations, file-tag rows and writable frontmatter.

## Appearance

Right-click a chat, board, folder or file and choose **Appearance…** to set three things, each saved as soon as you pick it:

- **Icon**: any Material icon name. The dialog lists a curated catalog in `lib/iconCatalog.ts`, and you can type any other valid name.
- **Icon tint**: a swatch.
- **Header**: none, a solid swatch, or a gradient preset.

On the sidebar row a header is a 2px stripe beside the icon, and a folder's icon takes the header's lead colour. On an open chat, file or user board tab the header is a banner above the panel, and the tab gets a 2px line in the same colour. Folders never open as tabs, so a folder header shows only in the sidebar.

To colour a tag, right-click it in the Tags view and choose **Colour…**. Sub-tags inherit a parent's colour (`work` → `work/acme`) unless they set their own; the Tags view marks an inherited colour with a ring. Rows show up to three distinct tag colours as small overlapping dots, then `+n`, and the tooltip lists every tag. When the sidebar is narrower than 300px the tag chip is hidden and the dots stand in for it. A coloured chip gets a leading dot.

Colours are palette keys, never raw CSS. The palette is the brainmap neon swatches (`neon ice toxic volt ember red hot violet steel`) plus six gradient presets (`synthwave glacier acid sunset nightcity blackwall`). The CSS for each key lives in `styles.css` as `--pawn-sw-*`, with deeper inks for the light theme. Under the cyberpunk skin, dots and stripes get a faint glow and banners get scanlines.

Settings → Appearance (this browser only, saved in local storage, never on the server) holds the skin, the light/dark mode and the interface **font**. Default keeps Quasar's Roboto stack. The other choices are System mono (nothing to download) and seven bundled OFL fonts: Space Grotesk, Chakra Petch, Rajdhani, Oxanium, JetBrains Mono, Share Tech Mono and VT323. They come from `@fontsource` (Latin subset, weights 400 and 600) and load only when picked or previewed, so the portal never calls a font CDN. Each tile previews its own font. The pick sets `--pawn-font` (and `--pawn-font-adjust` for faces with a small x-height) on `body`. Code, timestamps and labels keep `--pawn-mono`. Code: `lib/fonts.ts`.

Storage and API:

- Tables `portal_entry_styles` (`target_kind` + `target_ref`) and `portal_tag_styles`, created by migration 0042.
- `GET /v1/portal/styles`, `PUT /v1/portal/styles/entry`, `PUT /v1/portal/styles/tag`, in `pawn_server/core/portal_styles.py`. The server rejects keys that are not in the palette (422). An empty style deletes the row.
- Tag renames carry their colours (an existing colour on the target tag wins). File moves carry their style. Deleting a chat, folder, board or file drops its style.
- Frontend: `lib/palette.ts`, `stores/styles.ts`, and `components/style/` (`AppearanceDialog`, `TagDots`, `HeaderBanner`, `EntryBanner`, `useEntryDecor`).
- Row peek: hovering a chat, board or file row in a sidebar for about half a second opens a card docked beside the sidebar (never over the list, so it can still be scrolled). The card shows every tag in its colour plus facts: folder, origin, message and side-chat counts, last activity and when it was created for chats; kind, pinned cards, notes and hidden cards for boards; path, size and when it was modified for files. Once a card is open, moving to another row or scrolling under the pointer swaps it at once. A click, drag, right-click or Esc closes it. Code: `lib/peek.ts` (`v-peek` directive), `lib/peekData.ts`, `components/RowPeek.vue`; in the cyberpunk skin it has a notched corner, a neon lead line and scanlines.

## Inbox

A link with `#/inbox?item={id}` (used by notifications) shows that item on top of the tab with its actions, whatever the filter and even when it is closed (`GET /v1/items/{id}`, id or short id).

The Inbox tab replaces the plugin's Inbox and has three chips:

- **Items.** Opens on the **Board** view (toggle Board / List, kept per browser; `components/inbox/InboxBoard.vue`, `stores/inboxBoard.ts`, `lib/inboxBoard.ts`). One call (`GET /v1/portal/inbox/board`) fills an Approvals strip (Approve / Reject, plus Feed, Ledger and Below the fold links into the list), and the columns Incoming (session cards: drag the header to move all its items; **Rest → background**; **Open**), Today (count / limit, amber past it), This week (a drop target per day), Watch (by person, with why it affects you and **Remind me**, **Track**, **Not my concern**; snoozed items under "Coming back") and Done today, and the drop zones Keep, Not important and Never again. Drops are optimistic and go through `/v1/items/bulk`; the board reloads after any triage. Keys: `j`/`k`, `1` today, `2` this week, `3` watch, `4` done, `5` keep, `m` not important, `#` delete, `z` undo. Drag and drop is native HTML5, so on a phone use the card menu. See [COWORKER.md](COWORKER.md#board-view-and-impact).
- **Items (List view).** Coworker items from `/v1/items`: filter by scope (Open, Closed, Muted, All), kind and text, and triage with Check (onto the Day checklist of the next working day; the arrow picks Today, Next Monday or a date), Keep (file to the thread), Task, Mute, and in the menu Later, Ignore and Delete, or Approve and Reject for proposals. Items can be annotated, and "Ask about this" grounds the side chat on the item's text, quote, reason and note.
  - **Lanes** (Open scope): **For you** (default), **Approvals**, **Watch**, **Ledger**, **Feed** and **All lanes**, each with its open count from `counts.lanes`. Only what you can act on lands in For you; the rest is routed when it is created (see [COWORKER.md](COWORKER.md#lanes)). A session filter shows every lane.
  - Scope **Expired** lists items that expired untouched (**Reopen** on each). **Expire older…** in the toolbar expires open items created before a day, with Undo. Cards show "mentioned again (n×)" for topics that came back, "expires in Nd", and **To my inbox** on items in other lanes; a **Below the fold** pill appears when today's budget folded items.
  - Triage is optimistic: a row leaves the list as soon as you act and comes back if the server refuses. After an action only the item count is refreshed (`counts?vault=false`), and Pawn's own item-note rewrites do not reload the list.
  - **By source** (the default) groups items under their session title (`source_title` on `/v1/items`). In the Open scope each group shows its top two items by importance (interrupt, ranker score, kind, recurrence, quote match; `lib/inbox.ts` `splitTop`). The rest fold into **Background (n)**. Group buttons: **Keep top 2** / **Mute background** (bulk mute of the folded items), **Mute session** (a source mute, see [COWORKER.md](COWORKER.md#mute-versus-delete)), and a menu with Open session, Every item from this source and Delete all from this source. In the Muted scope a muted source shows **Unmute session**.
  - **Task** opens a guided side chat (`origin.kind = item_task`, docked to the side). Its first message is sent for you, and Pawn answers with at most three questions (outcome, owner, by when) and proposed answers. Every turn carries the item (`pawn_agent/core/coworker/tasks.py` `item_snapshot`) and runs with `ItemTaskProfile` and the `item_task` skill; once you agree, the `task_commit` tool creates an emergence commitment or decision linked to the item's evidence, adds milestone checks on the Day tab, and marks the item `task`. Pressing Task again reopens the same chat. **Task?** items are night-job suggestions (`task_proposals`): Approve opens the same chat on the original item.
  - Mute, bulk mute and session mute are reversible and show an **Undo** toast; delete keeps its confirm dialog. Multi-select offers Check, Keep, Mute (Unmute in the Muted scope) and Delete. Planned and done checks show under Closed.
  - Keyboard (the keyboard icon lists them): `j`/`k` move, `c` check, `e` keep, `m` mute or unmute, `M` mute the whole session, `t` task, `#` delete, `x` select, `b` show or hide background, `o` open session, `z` undo the last mute.
- **Ideas.** `Ideas/*.md` notes with `status: inbox` (`GET/POST /v1/portal/inbox/ideas`). Keep sets `status: later`. Goal parks a thread in `Goals.md`. Task writes a TaskNotes note. Drop sets `status: dropped`. A quick-capture box writes a new idea.
- **Captures.** Research inbox atoms under `capture.inbox_dir` (`GET /v1/portal/inbox/captures`), filed or ignored through `POST /v1/captures/file`. Only the Thunderbird add-on writes these now; browser companion notes live in the **Web notes** tab (see [Annotations](#annotations)).

`GET /v1/portal/inbox/counts` feeds the header badge (inbox + approvals lanes), which refreshes live from vault events.

An item whose `source_kind` is `session` has **Open session**. That opens the session tab on its Items section (`#/session/{id}?section=items`).

## Sessions

The Sessions tab lists recordings (`GET /v1/sessions`): search, date range, speaker facets, and a needs-speakers filter. A muted session shows a **muted** badge (`muted` on the row); the session tab's menu has **Mute session** / **Unmute session**. The header badge is the unfiltered needs-speakers count. Opening a row shows the session tab: a range-capable player (signed audio URLs), the merged transcript, the analysis, open items, and the speakers rail (enroll, relabel, ignore, reidentify, reprocess). Right-click a speaker facet to open that person in the gallery.

### Rename and trash

**Rename** (row hover ✎, right-click, `r`, the session tab's menu, or double-click the tab title) sets a display title in `session_meta.title` (`PATCH /v1/sessions/{id}` `{title}`). It wins over the analysis title everywhere: list, search, tab, planner, the agent's `sessions_list`. A blank title goes back to the automatic one. The session id never changes.

**Move to trash** (row hover, right-click, `Delete`, the selection bar, or the tab menu; `DELETE /v1/sessions/{id}`, bulk `POST /v1/sessions/trash`) is a soft delete. The session leaves every list and search, and its items, observations and orphaned subjects leave the Inbox and boards through a source mute (only if you had not muted it already). A notification offers **Undo**. The trash icon in the toolbar shows the trash (`GET /v1/sessions/trash`) with **Restore** (`POST /v1/sessions/{id}/restore`, which undoes only what trashing changed), **Delete forever** (type the session id; `DELETE /v1/sessions/{id}/purge?confirm={id}`) and **Empty trash** (`POST /v1/sessions/trash/empty` `{confirm: "empty"}`). An open session tab of a trashed session shows a banner with the purge date.

After `sessions.trash_days` (default 30, in Settings → Portal) the `session_trash` loop in `pawn-server serve` (every `sessions.purge_interval_seconds`, default 3600; shown in Diagnostics → Scheduler activity) deletes the session for good: segments, analyses, `session_state`, captures, graph triples, speaker map, `vault_notes`, coworker items with their notes, emergence sources/windows/observations/links, knowledge chunks, the vault transcript note, screenshot files and the session's S3 audio objects that no other session references. Voiceprints enrolled from it, People notes, side chats and subjects (which stay muted) are kept. A trashed session that gets new segments (the recorder kept writing to that id) is restored instead of purged. Logic: `pawn_agent/core/session_lifecycle.py`; migration 0052. CLI: `pawn-server sessions rename ID "Title"`, `pawn-server sessions trash list|add|restore|purge ID --confirm ID|purge --expired`. The agent's `session_delete` trashes (`--permanent` purges now) and `session_rename` renames.

Audio: `/v1/sessions/{id}/audio/{index}` streams each recording file with HTTP Range (FLAC, WAV, Ogg/Opus, WebM, MP3, M4A; files without an extension are sniffed). Chunked recordings play as one timeline: each file's global offset comes from `session_state.file_offsets`, filled at transcribe time, or on first use by reading the FLAC STREAMINFO / WAV header from S3. When a header can't be read, the offset is estimated from segment times and the player shows `≈ timing`. Backfill old sessions with `pawn-server portal repair-file-offsets --all` (add `--force` to re-probe). Signed audio links expire after 6 h. An expired link gets `403`, not `401`, so it never counts toward the auth-fail auto-ban, and the player re-signs it and resumes where it was.

## Day

The Day tab is the planner (`GET /v1/planner/day` and `GET /v1/planner/range`). Day and week share one time grid. Drag moves or resizes an event; a linked session is a badge on the event, not a second block. The editor saves title, time, attendees, focus, the linked session and notes. **Plan my day** opens a side chat for that date (`origin.kind = day`). The agenda's **Checks** list (`components/DayChecklist.vue`) shows that day's checks and, on today, carried-over ones; see [PLANNER.md](PLANNER.md). A vault note with `pawn: event` shows **Open in Day** in the file tab. The Obsidian Day tab is the legacy surface; see [PLANNER.md](PLANNER.md).

## Drops

The Drops tab (`panels/DropsPanel.vue`, key `q` anywhere for the quick-drop dialog `components/QuickDropDialog.vue`) is a timeline of quick drops: one short text saved at once as a vault note (`Pawn/Drops/{date}/{HHMMSS} {slug}.md`) plus a `portal_drops` row. Drops come from the portal, the voice assistants ("hey pawn, annota …", see [plans/QUICK_DROP.md](plans/QUICK_DROP.md)), chat (`/drop`, the `note_drop` tool) and Matrix. The `drops` loop in `pawn-server serve` (`portal.drops_interval_seconds`) asks the background model where each new drop belongs; the proposal shows as a dashed ghost with **Accept** / **Reject**. Drag a drop onto a thread header to join it, or onto another drop to nest under it. API: `/v1/portal/drops` (`pawn_server/core/drops_api.py`, logic in `pawn_server/core/drops.py`).

**Reminders.** A drop with a time is also a reminder (migration 0064: `remind_at`, `remind_state` pending → fired → done, or failed). Set one by voice ("ricordami tra due ore di chiamare Anna"), with **remind me** in the composer or the quick-drop dialog, or with the alarm menu on any drop (presets, **Pick a time…**, **Remove reminder**). The **Reminders** strip at the top lists every open reminder whatever day is shown, plus those fired in the last day, with **Done**, **Snooze** and **Ask about**; a `?` marks a time the server had to guess. The `reminders` loop (`portal.reminders_interval_seconds`, default 30 s; Diagnostics → Scheduler shows it) fires each due reminder once: as a `notify` device command on the assistant that captured it, or the most recently active desktop assistant (HUD window + speech), and if no assistant takes it within 15 s, on the phone channels (`coworker.notify` ntfy, Matrix). With no channel at all it waits for an assistant to come online; a reminder late by more than 10 minutes says so. API: `GET /v1/portal/drops?reminders=true`, `POST …/{id}/done`, `POST …/{id}/snooze` `{minutes}` or `{remind_at}`, `PATCH …/{id}` `{remind_at}` (ISO; no offset means `coworker.timezone`; `null` turns it off), and `remind_at` / `when` on `POST /v1/portal/drops`.

**Ask about.** The speech-bubble button on a drop, a thread header, the selection (click drops' dots to select them) or the whole day opens a side chat (`origin.kind = drops`, `ref` = comma-separated drop or thread ids). Its first turn carries the drops' text, times and reminder state (`drops.origin_digest`), and their notes as pointers. Anywhere else the agent reads drops with the `drops_list` tool (`--since`, `--query`, `--thread`, `--reminders`) and sets reminders with `note_drop --remind-at` / `--when`.

Filter the timeline with **All / Notes / Reminders**.

## Speakers

The Speakers tab is one gallery (`?id=` selects a person). The list searches name, alias and id, and can include inactive people. The detail renames, edits aliases and notes, plays an enrollment from the session audio, removes a voiceprint, merges into another person, and deactivates. **People note** opens `People/{id}.md` or creates it (`POST /v1/speakers/{id}/people`). A rename can queue reidentify for the sessions that still use the previous name. See [SPEAKERS.md](SPEAKERS.md).

## Pulses

The Pulses tab (`#/pulses?id=`, **More → Pulses**, `g u`; `panels/PulsesPanel.vue`) is the overview of pulses ([BROWSE.md](BROWSE.md#pulses-in-chat)): status (waiting, active, paused, rejected), schedule, condition, last run and alert, open alert count, and its chat. The detail approves or rejects (through the pulse's open Inbox item, which closes), pauses, resumes, runs now (at the next tick of the pulse loop), deletes, shows the recipe (origins, access, fields, version approved or not), the event history with **Undo** on changes, and its **feed** (`components/blocks/PulseBlock.vue`): counters that filter (entries, unread, new in the last run, alerted, saved, gone), run charts, and the entries as a sortable, filterable table (per-column filters, column picker, multi-select, NEW / Δ / ALERT / GONE badges, sparklines of tracked numbers) or as cards. Links open the link preview (Read with Pawn) and mark the entry read; row actions discuss in chat, save, mark read. **Save view** keeps sort, columns and view as the pulse's display spec. Below it, **Subscribers** (other chats and boards, alert or digest, Pawn reacts) and a folded **Configuration & history**. **Change…** does not open a form: it opens the pulse's chat with a draft, where Pawn applies the change. API: `pawn_server/core/pulses_api.py` under `/v1/portal/pulses` (`GET`, `GET /{id}`, `POST /{id}/pause|resume|run|approve|reject`, `DELETE /{id}`, `POST /events/{id}/undo`, `POST /{id}/chat`, `GET /{id}/entries`, `POST /{id}/entries/mark`, `GET /{id}/series`, `PATCH /{id}/display`, `GET|POST /{id}/subscriptions`, `DELETE /subscriptions/{id}`).

Blocks (`components/blocks/`: `DataTable`, `EntryCard`, `MiniChart`, `Sparkline`, `StatTile`, `PulseBlock`, `BlockView`; helpers in `lib/blocks.ts` and `lib/pulseDisplay.ts`) are reusable: `MarkdownView` renders ` ```pawn-block ` JSON fences (`pulse`, `table`, `chart`, `stat`, `map`) as live blocks in answers; `map` draws a phone's places with Leaflet (`components/places/PlacesMap.vue`, helpers in `lib/places.ts`, see PHONE_BRIDGE.md#places-and-maps).

In a chat, pulse cards (`components/PulseCard.vue`) render from `context.pulse` (a card the pulse posted between turns) and `context.pulse_events` (changes the agent made in the turn, also sent as the SSE `pulses` event). Cards read the pulse's live state from `stores/pulses.ts`, so an old card offers only what makes sense now. A chat with pulses (`pulse_count` on `GET /chats/{id}`, counting subscriptions too) shows the pulse dock (`components/PulseDock.vue`) and polls `GET /v1/portal/chats/{id}/messages?after_seq=` every 30 s while visible and idle. Inbox pulse items have **Open chat** and **Open in Pulses**.

## Brainmap

A brainmap is a visualization type: a dark-cork board where cards are pinned up and red string shows how they connect. It always uses the cyberpunk look, whatever skin is set. Each board is one tab (`#/brainmap/{board}?focus={node}`). The built-in board, `items`, holds open Items and the emergence web around them. It is no longer in the More menu or the pinned list, because every open item at once was unreadable. It opens from **Show web** on an Inbox item, which shows that item's web: the cards within two strings of it, at most 25 (`GET …/items?web=item:{id}`, `brainmap.ego`). A banner names the item, and **Show all items** switches to the full board. The web includes:
- the threads, questions, decisions, commitments, predictions and hunches that an Item's observation feeds
- the people involved
- the session tape the Item came from

Every gesture is a verdict that Pawn learns from (`em_labels`, surface `brainmap`):

| Gesture | Effect |
|---|---|
| Drag a card | Pins it where you put it. Double-click lets it drift again. Positions and the viewport are saved per board on the server. |
| Drag a card's push-pin onto another card | Ties a string. Item ↔ subject links the observation (you pick the role: supports, against, mentions, updates, resolves). Subject ↔ thread files the subject under the thread. Item ↔ item starts a lasso. |
| Click a string | Shows what it means and who tied it. **Cut** removes it, and routing will not tie that pair again. With scissors (`X`) one click cuts. |
| Ghost string (dashed cyan) | Pawn's suggestion (nearest subject by embedding). ✓ ties it, ✂ snips it. |
| Queue (`Q`) | Walks every ghost string and proposed card: `Y` ties or accepts, `N` snips or burns, `→` skips. |
| Shift-drag on bare cork | Lasso: tie the cards into a new thread, or file them under an existing one. |
| Card verbs | Items keep their triage verbs. Proposed threads and hunches get **Accept** / **Burn**. Threads can **pull the thread**, which spills evidence that is not on the board as scraps. |

**Why a card is there.** A string can carry one line saying why the card bears on the other end (`em_links.why`, migration 0048). It is written by the `boards` night job and by board dreaming. The line shows when you click the string, and on the evidence card itself (items, scraps, wires) as a FOR / AGAINST line taken from its strongest string. The board chat's snapshot includes it as `why here:`.

**Stacks.** The same point raised in several meetings is one card, not several. When a board is built, scrap cards that are near-identical (cosine ≥ 0.8) and share a speaker or a string fold under one card (`pawn_server/core/board_stack.py`). The card shows ×N and "said N× · M sessions · K people", the other wordings in a tooltip, and paper behind it; the folded cards' strings move to it. Pinned and focused cards are never folded. The graph's `aliases` maps each folded id to its stack. Nothing is stored.

Clicking a card opens its dossier. It shows the text, quote, owner and due date, assumption health, the subject's state, an evidence timeline and its history. **Jump** opens the session and plays from that second. `G` focuses the selected card's web (1 or 2 hops), `F` fits the board and `/` searches.

The code is in two parts:
- **Engine** (`portal/src/lib/brainmap/`, with tests): force layout, string geometry, graph helpers and tie rules. The board registry in `boards.ts` maps a board id to its legend and tie rules.
- **UI** (`portal/src/components/brainmap/`): the board, cards, strings, dossier and queue.

API, under `/v1/portal/brainmaps/{board}`:
- `GET` returns the graph (`statuses`, `kinds`, `focus`, `limit`; on `items` also `show_filed` and `web`)
- `GET …/spill/{subject_id}`
- `POST …/strings` `{from, to, role}`
- `DELETE …/strings/{edge_id}`
- `POST …/suggestions/{id}` `{verdict: confirm|snip}`
- `POST …/lasso` `{title | into, node_ids}`
- `GET`/`PUT …/layout`

Card verbs reuse `/v1/items/{id}/action` and `/v1/emergence/subjects/{id}/status|council`. The status call sends `surface: "brainmap"`, so accept and burn are labelled as board verdicts. Layout lives in `portal_boards` (migration `0033`). When `emergence.enabled` is off, the board still shows Items, goal threads, people and tapes, but strings are read-only.

### Boards

You can make your own boards, like chats. They live in the chat sidebar's **Boards** section (the `+` makes one) and can be pinned, tagged, filed in a folder (they then show inside it), archived and deleted. Links, parents and subjects stay in the emergence tables. The board only stores what is on it, note cards, layout and its chat (`portal_boards`, migration `0034`).

**The ledger, the tray and the activity log** (migration `0049`, `pawn_server/core/board_ledger.py`, plan `docs/plans/BOARDS_V2.md`). A board's cards are rows in `portal_board_entries`, each in one state:
- **tray**: sent to the board and not sorted yet. It is not drawn on the wall. Every drop goes here: the picker, dragging onto a board, the Inbox's **Send to a board**, and a lens's new matches.
- **placed**: on the wall. Cards you choose when you make a board (a lasso, search results), an accepted pin proposal, and **Keep it on this board** go straight here.
- **discarded**: off the board, with the reason (**Take off the board** says "taken off by you"). A lens never brings a discarded card back; you can.

A board without a question is a **draft** (`state`); a question board is `open`. **T** (or the **Tray** button at the bottom left, gold when cards wait) opens the board's desk:
- **Tray**: place cards on the wall or discard them with a reason, one at a time or picked together (**Place all** too).
- **Activity**: everything done on the board, by you or by Pawn, newest first (`portal_board_log`): drops, sorting, notes, ties, cuts, lassos, proposal verdicts, lens edits, and the night job's links, hunches and note. **Undo** reverses moves of cards, note cards and Pawn's links (cut, with a reject label). Undo is refused while a later change to the same card stands. Ties, cuts and lassos are a record only; undo them on the board.
- **Discarded**: the thrown-out cards with their reasons, and **Back to the tray**.
- **Shifts**: Pawn's shifts on the board with their reports and **Undo shift** (below).

An item in a board's tray counts as sent there, so it leaves the Items board. A question board's evidence and a subscribed pulse's wire cards are still drawn from the emergence tables on every load; shift ratings are kept in `portal_board_ratings`.

**Views: Case, Matrix, Web** (plan phase 2; `CaseFile.vue`, `MatrixView.vue`, engine `lib/brainmap/case.ts`). A strip above every user board switches views (**V** cycles); the board remembers the last one (`portal_boards.view`, `PATCH {view}`). A question board opens in **Case**, other boards in **Web**.
- **Case** is the board as a case file. The question sits on top with its state, the claim the evidence favours ("Leaning: …", or the verdict and its confidence once shifts keep one), and **Since you last looked**: new facts and claims plus what Pawn and the lens did since `seen_at` (`meta.since`, counted from the log; **Mark seen** clears it). Below, one column per claim (the question's `hypothesis` children), ranked the way analysis of competing hypotheses does it: least evidence *against* first, then most *for*; restatements weigh as extra sources. Each column has **For** and **Against** sides with at most 5 facts each, ranked by diagnosticity × corroboration (**+N more** unfolds). A fact that bears on two claims is drawn once, beside its strongest string, with an "also AGAINST …" chip for the other; hovering lights the claims it touches. No strings are drawn: the position says how a card relates. Cards show their `why`, source (meeting, chat, capture, wire, note) and date (`meta.at`), speaker, and one pip per source. Hunches are dashed columns with **Keep as a claim** / **Burn**; **New claim** adds one (`POST …/claims`). Shelves below hold evidence **On the question** (tied to it, not to a claim), **Not sorted yet** (on the board, tied to neither) and **Context** (threads, decisions). A draft (or blank) board shows a question field: setting one makes it an `open` question board (`POST …/question`, which also rephrases). A lens has no question. Click a card for its dossier, shift-click to select it for the chat; the wall's own gestures (pull the thread, pin elsewhere, focus) switch to Web on that card.
- **Matrix** is the evidence × claims grid: ✓ fits, ✗ against, ★ settles, with each claim's weighted totals and a **Tells apart** column (a fact that fits every claim tells nothing apart). Sorted by that by default, or by sources or A–Z.
- **Web** is the cork wall as before.

**Shifts: Pawn works the case** (plan phase 3; `pawn_server/core/board_shift.py`, migration `0050`, `ShiftBar.vue`). A shift is one working session by Pawn on a board, recorded in `portal_board_shifts` and run as a `board_shift` job. It runs:
- after a drop, debounced (`boards.shift.drop_debounce_s`, 20 s), as a small intake shift (a quarter of the budget);
- when you press **Work this board** in the strip above the board;
- at night, from the `boards` night job, on every open or draft board whose autonomy is not off, newest first, under `boards.night_max_calls` / `night_max_minutes`.

A shift investigates (finds candidate evidence Pawn already has), sorts the tray (place, merge as a restatement, discard with a reason), rates each fact against each claim (`portal_board_ratings`: for, against, resolves, neutral; drawn as strings where none exists), then weighs the claims: the verdict (leading claim, confidence, summary, what changed, gaps) is kept on the board, claims with no support for `retire_after_shifts` are retired, and new ones are added up to `max_open_claims`. When the leader holds for `settle_shifts` shifts the board is **concluded**: the verdict goes into the question's note (`## Verdict`) and the morning brief. New evidence against a concluded verdict **reopens** it. After `stall_shifts` shifts with no change the board is **stalled** and asks you one thing; night shifts skip it until you reopen it or add something. A draft shift sorts the cards into themes and proposes questions with how much of the board each covers; once one covers `draft.promote_coverage` it becomes the question (full autonomy), otherwise Case shows **Use this question** on each candidate.

The strip shows the board's state, "Pawn is working: …" with **Pause** (stops the shift and keeps what it did), **Work this board**, **Reopen** (concluded or stalled), and **Autonomy**: *Full* (everything applied, logged and undoable), *Propose* (placements wait as ghosts and claims as hunches), *Off* (no shifts), or *Default* (`boards.autonomy`). Every step is a log entry with the shift's id. The desk's **Shifts** tab lists shifts with their report; **Undo shift** reverses every step of one, except entries you changed since. Unless an intake shift changed nothing, its report is posted to the board chat. API: `POST /v1/portal/boards/{b}/shifts` (start), `GET …/shifts` (`{shifts, running}`), `GET …/shifts/{id}`, `POST …/shifts/stop`, `POST …/shifts/{id}/undo`, `POST …/reopen`, `PATCH {autonomy}`. Settings → **Boards** holds the budgets and thresholds.

**Shifts on the web, and saved articles** (plan phase 4; `pawn_server/core/board_web.py`, `board_sources.py`, migration `0051`). A full shift (not an intake shift) runs one research turn on the board's top gap with the `browse` skill, up to `boards.shift.max_pages` pages (a draft reads up to `boards.draft.max_pages` on its best candidate question). Only pages the browser really opened count. Pages Pawn cites become **web cards** (`read:{id}`: title, quote, site, date, link out), and every page opened is kept in `portal_board_reads` (`cited`, `read`, `refused`) and logged as `page_read` / `page_refused` with its URL. The turn's brief goes under `Pawn/Reads/`, linked from the shift report. Saved Library articles come in as **article cards** (`lib:{id}`), when the Library night job tied them to the question or one of its claims, or when they share most of the question's or a gap's words. Like every found card, both go through the tray.
- **Sources** (the strip's *Sources* button, `BoardSourcesDialog.vue`): *Open* (any site but the blocked ones) or *Only the allowed sites*, an allow and a block list (a site covers its subdomains), the web pages per shift for this board (`budget.max_pages`; 0 keeps the board off the web), and the sites read so far with **Block**. **Only these sources from now on** allows just the sites whose pages are still on the wall. In the Activity tab, a page row has **Never this site**. The global rules are `boards.shift.domains`. The rules go into the research prompt and a page on a refused site never becomes a card; the browser itself is not blocked. When most of the last shifts' web cards were thrown out, the shift report suggests *Only these sources*; Pawn never switches by itself. API: `GET …/reads`, `PUT …/sources`, `POST …/sources/deny {site}`, `POST …/sources/allow-only`, `PATCH {budget}`.
- **A stuck board reshapes first.** After `stall_shifts` shifts with no change Pawn narrows the question (logged as `question_set`) or splits it into two or three new question boards with the cards each would use (`split`; undo archives them). Only if nothing moves again does the board stall and ask you. A question with fewer than two claims gets board dreaming (`dream_board`), logged as `claim_add`.

**Learning from your corrections** (plan phase 5; `pawn_server/core/board_learn.py`). Each piece of shift work is one log row, and becomes one `em_labels` row (`target_kind: board_shift`, `surface: board_shift`): **reject** when you undo it, or overrule it on the desk (discard a card Pawn placed or found, put back one it discarded); **accept** when it still stands after `boards.label_after_days` (the boards night job sweeps and embeds them). The latest rejects go into the next sort prompt ("the user undid these calls before"). A board ranker (logistic regression over the card's embedding and the kind of work, `{state_dir}/emergence/board_ranker.json`) is retrained each night; once it has `boards.learn_min_labels` labels it leaves out found candidates it scores below `boards.learn_floor`, and the shift report counts them. `boards.learn: false` turns it all off.

**Case wall** (plan phase 5; `CaseWall.vue`, `GET /v1/portal/boards/wall`, `boards.wall`). More → **Case wall** (`g w`, `#/brainmap/wall`) shows one tile per board: state (boards that need you first), question, the leading claim or answer with its confidence, cards, tray, last shift and autonomy. Red string joins boards that have the same cards on their walls, thicker for more. A card on several boards shows **also on "…"** chips (`meta.also_on`), which open the other board on that card. The header says how much Pawn has learnt from your undos.

| Kind | What is on it |
|---|---|
| **Blank** (`manual`) | Only what you pin. Boards made before 2026-12-07 also show one hop of what those cards feed (`spec.expand`; new boards are created with `expand: false`, and a spec edit keeps the setting) |
| **Lens** (`lens`) | A saved query (`spec`: `q`, `people`, `subject_ids`, `subject_kinds`, `item_kinds`, `sources`, `threads`, `days`, `include_muted`). On load, at most every 10 minutes (`refreshed_at`), its new matches drop into the tray; editing the query refills it on the next load. A lens made before migration 0049 put its first matches straight on the wall (`spec.legacy_place`). Muted sessions, items and subjects stay out unless `include_muted` is on (New board dialog, or the **Muted hidden / shown** button on the board) |
| **Question** (`question`) | An `em_subjects` question the night shift works on (below) |

Other ways to start one:
- **Lasso** → *spin them off into a new board*, or *select them for the chat*.
- **Dossier** → *Pin to a board…*, *Open as board* (a lens on that subject and its children), *Investigate overnight* (a question board on it).
- **Search on a board** → More → *Board from search results*.
- **Chat header** → *Board from this chat*: the chat becomes the board's chat and its first turn asks Pawn to propose the cards it is about.

**Sending cards to a board.** On any board (the Items board too), `P`, the card's **Send to a board** verb, the dossier's *Pin to a board…* or the selection bar opens one picker. By default it brings the card's strings along: the subjects, people and tapes it is tied to (`webFor` in `lib/brainmap/graph.ts`), never its sibling items. A quicker way is to drag a card: a tray of boards (pinned first, then most recent, plus *New board…*) appears at the bottom, and so do the sidebar's board rows. Drop the card on one and it springs back while it, or the whole selection if it is selected, goes there with its strings. From the Inbox, the **Send to a board** button on an item (click it, or drag it onto a sidebar board), the context menu, and **To board** on a multi-selection do the same. An item lists the boards it is on.

**Filed items.** An open item pinned to a live (not archived) user board is *filed*: it leaves the Items board, and so do the people, tapes and subjects that only it tied to. Filter → *Items sent to boards (N)* (`?show_filed=true`) shows them again with a **FILED** stamp. Flying to a filed item (`focus`) still shows it. Take it off that board, or archive the board, and it is back on Items. Nothing is stored for this: it comes from the boards' `pins` (`boards.filed_item_ids`).

On a user board, **Take off the board** hides a card, and note cards can be tied to any card (a string to a note only says what it is about; it needs no emergence).

**Board chat.** A user board docks its chat on the right (`C` toggles it; the width is remembered). Click or shift-click cards to select them: the selection strip shows what the next message asks about. Every turn, not only the first, carries a snapshot of the board (selected cards first, then the rest by degree, capped at about 8,000 characters) and runs with the `board` skill under `BoardProfile`. Pawn never changes the board: `board_propose` writes ghost **strings**, **note cards**, **groups** (a new thread over some cards) and **pins**, which appear dashed on the board and in the queue. Accepting goes through the same tie / lasso / pin code as a gesture, so it becomes a training label with surface `board_chat`; burning a string is a `link` reject. The answer lists how many ghosts it left (`context.board_proposals`). `board_read --node ID` gives the model one card's evidence.

**Question boards** (needs `emergence.enabled`). Making one creates (or reuses) a question subject with `fields.board`, and writes its `Pawn/Questions/` note. Meetings that touch it reach it through routing and the directed pass, which always offers board questions (`emergence.board_directed_slots`). Each night the `boards` job looks back `board_backfill_days` for evidence, judges the nearest `board_max_candidates` observations in one call and links the relevant ones (strings you cut are never re-made), dreams among the board's own evidence (hunches hang off the question), posts **While you slept** into the board chat, and raises a `board_update` provocation when the board moved. Cards and strings added since you last looked carry a gold **NEW** stamp; the banner shows them and **Mark seen** clears them (`seen_at`).

API, under `/v1/portal/boards`:
- `GET` (`?archived=`) lists boards, `items` first
- `POST` `{title, kind, spec?, nodes?, folder_id?, tags?, chat_id?, question?, subject_id?}`
- `GET`/`PATCH`/`DELETE …/{board}`
- `POST …/{board}/pins` `{node_ids, place?}`: a drop into the tray, or with `place: true` straight on the wall
- `POST …/{board}/remove` `{node_ids}`: discard ("taken off by you"); note cards are removed
- `GET …/{board}/tray` (`?state=tray|discarded`): the entries with their cards; `POST …/{board}/tray` `{node_ids, to: place|discard|tray, why?}` sorts them
- `GET …/{board}/log` (`limit`, `before`, `actor`, `target`) and `POST …/{board}/log/{id}/undo`
- `POST …/{board}/seen`
- `POST …/{board}/question` `{question}`: give a draft its question (it becomes an `open` question board) or rephrase it; refused on a lens
- `POST …/{board}/claims` `{title}`: a claim (`hypothesis` child of the question, origin `user`)
- `POST …/{board}/chat` (the board chat, created on first use)
- `GET …/{board}/proposals`, `POST …/{board}/proposals/{id}` `{verdict: accept|reject}`

The graph (`GET /v1/portal/brainmaps/{board}`) of a user board adds `meta` (title, kind, chat, subject, `seen_at`, `state`, `tray_count`, `view`, `verdict`, `since`) and `proposals`. Evidence cards carry `meta.at` (when it was said) and scraps `meta.source_kind`. Ghost strings are suggestions with `prop:` ids (the suggestion route accepts them), ghost cards are nodes with `meta.proposal_id`, and note cards are `note:{id}`. The board's animation loop stops while its tab is hidden or the window is in the background.

## Settings

The Settings tab edits an allowlisted subset of config without touching `pawnai.yaml` and, for most fields, without a restart. The fields and their groups are defined in `pawn_server/core/settings_registry.py`.

- **Override file.** Changes are written atomically to `{state_dir}/settings.override.yaml` (next to `{state_dir}/background_model`). `load_config` merges it on top of everything else, so CliTool subprocesses see the same values.
- **Precedence.** With an auto-discovered `pawnai.yaml`: overrides > env vars > YAML > defaults. With an explicit config path (`--config` or `PAWN_AGENT_CONFIG`): overrides > YAML > env vars > defaults.
- **API.** `GET /v1/portal/settings` returns fields with their value, source (`override`, `env`, `yaml` or `default`), YAML value and the next three fire times for cron fields. Secrets are only reported as set or not set. `PATCH` validates against a candidate config (422 per field), writes the file, applies live fields in place and lists fields that need a restart. `DELETE /v1/portal/settings/{path}` removes one override. `GET /v1/portal/settings/status` reports the version, DB and Alembic state, queue stats, the loaded config file and the state dir.
- **`agent.default`** goes through the same path as the `/model` chat command, so both stay in sync.
- **Side tasks use the chat's model** (`agent.side_tasks_use_chat_model`, off by default). A chat also starts small one-shot model calls: naming it, and tools such as `library_save` summaries or working out a reminder time. They run on the background model, which can make a local server load a second model. With this on they run on the model of the turn that started them. Image captions keep the background model when the chat's model cannot see images, `library.model` still wins for the Library, and work that no turn started (night jobs, pulses, indexing) is not affected. About me learning always uses the turn's model.
- **Model catalog** (Settings → Models, `ModelCatalogView.vue`). Lists every model by provider, under the name of the server that answers (Sallama or Ollama). **Fetch models from server** (local providers; `agent.providers.<name>.fetch_models`) replaces a hand-kept list with the chat models the server has installed. **In picker** hides a model from the pickers (`agent.hidden_models`); it keeps working where it is already set, and the default model is always shown. A configured model the server does not have is marked *not installed* and left out of the pickers. The composer asks for the list again each time its picker opens (at most every 30 s). API: `PATCH /v1/portal/settings/catalog` `{hidden: {id: bool}, fetch: {provider: bool}}`, `POST /v1/portal/settings/catalog/refresh`.
- **Emergence group.** The main `emergence:` knobs: the enable flag, the per-window model, observation types, triage and quote thresholds, windows, few-shot and ranker, the directed pass, the night cron, jobs and budget, provocations per morning and hunches per night. `emergence.enabled` and `emergence.night_cron` need a restart. The night cron uses `coworker.timezone`.
- **Search.** The box at the top of the nav, or `/`, searches every group by label, path, help text and choices. Results from all groups show in one list, and the nav shows a match count per group. A result's group chip, or Enter when only one field matches, opens the field in its group.
- **Diagnostics → Scheduler activity** (`GET /v1/portal/settings/scheduler`, `pawn_server/core/diagnostics.py`): heartbeats of the scheduler and coworker loops, the built-in crons (briefing, weekly review, emergence night shift) with next fires and last result, durable schedules, pending proposals, recent fires, recent background `agent_runs` and the `agent_scheduler:` config. It refreshes every 15 s while shown. Heartbeats come from `pawn_agent/core/worker_status.py` and cover this process only. A worker started with `--scheduler-only` shows as "not in this process", but its fires and runs still appear because they come from the DB.
- **Diagnostics → Configuration** (`GET /v1/portal/settings/config`): the running `AgentConfig` flattened to path = value and filterable. Keys that look like credentials, and passwords inside URLs, are masked. Paths saved as portal overrides are badged, and editable paths link to their field.
- **Diagnostics → Usage & analytics** (`GET /v1/portal/settings/analytics?range=24h|7d|30d|90d`, `GET …/analytics/calls`; `pawn_server/core/analytics.py`, `portal/src/components/settings/AnalyticsView.vue`). See [Analytics](#analytics).
- **Diagnostics → Storage & health** (`GET /v1/portal/settings/storage[?refresh=true]`, `pawn_server/core/storage_health.py`): live health checks first (database reachable and at migration head, connections, long queries, each S3 bucket reachable, vault asymmetric-storage keys, disk space on the state and backup disks, queue dead letters and pauses, stalled or failing worker heartbeats, backup age and last failure). Then the sizes: database size, server and pgvector versions, cache hit ratio and the largest tables (rows, data, indexes, dead rows); per bucket (vault, audio, backup) the object count, bytes, list latency, versioning, newest/oldest object and a by-folder breakdown; and the state dir, Matrix store, backups and Hugging Face cache on disk. Bucket listings and directory walks are cached in `{state_dir}/diagnostics/storage.json` for an hour. The page's Refresh button recomputes them; the checks are always live.
- **Diagnostics → Backups** (`GET`/`POST /v1/portal/settings/backups`): last good backup, **Back up now** (202, 409 while one runs; polls every 5 s while running and shows the phase), the schedule, folder, off-box copy, retention and included sections, the `backup_runs` history, and the archives on disk and in `backup.s3`. Restores are CLI-only. See `docs/BACKUP.md`.
- **Diagnostics → Browser extension** (`GET /v1/portal/extension`, `…/download?browser=chrome|firefox`, `POST …/installs/{id}/reload`, `DELETE …/installs/{id}`; `pawn_server/core/extension_dist.py`): the extension build this server ships, a zip download, and every install that reported in the last days with its version, *latest*/*outdated* (file hash), online state and whether it lends the browser; **Reload** makes that install reload itself within 30 s. See `docs/BROWSER_COMPANION.md#updates-from-the-portal`.

## Analytics

Settings → Diagnostics → **Usage & analytics** shows how Pawn is used over 24 hours, 7, 30 or 90 days. It has:

- **Headline tiles**: tokens (in, out and reasoning), estimated cost, LLM calls, agent turns, tool calls, browser commands and background jobs. Each tile shows the change against the previous period of the same length.
- **Tokens over time**: hourly or daily bars, stacked by model (the top five, then "other"), in `agent_scheduler.timezone`.
- **Models**: calls, tokens, average and p95 latency, errors, cost and when each model was last used.
- **Where the tokens go**: tokens and calls by source and purpose. Sources are `api`, `matrix`, `scheduler`, `coworker`, `tool`, `background`, `edge` and so on. A purpose is `agent_turn`, or the Pawn module that made a one-shot call (`coworker.extract`, `emergence.passes`, `library`, `pawn-portal-autoname`). For a CliTool subprocess it is the tool's name.
- **Tool calls**: per CliTool, the calls, failure rate, average and p95 duration, average output size and the skill it was used under most.
- **Agent runs**: from `agent_runs`, by source and status, with durations, step-limit stops and the 20 latest failures.
- **Busiest conversations**: linked to their portal chat.
- **Background jobs**: from `vault_tasks`, by kind and status.
- **Browser**: `device_commands` per browser and command (`browse_read`, `browse_act`, `browse_flow`, `connector`, …), with latency, failures and expiries. Also pulse runs and alerts, workflow actions by status, and Trail visits, time on pages and top hosts. Other assistant device commands are listed apart.

Click a row to see the raw calls behind it. A call made in a portal chat links back to that chat.

**The usage ledger.** Tokens and tool calls come from `usage_llm_calls` and `usage_tool_calls` (migration 0056), written by `pawn_agent/core/usage.py`. Runs, jobs and browser activity come from their own tables, so they are counted for history that predates the ledger too.

How calls are recorded:

- Every LLM call goes through `sallm.llm.complete`, which calls a usage hook (`sallm.llm.set_usage_hook`). `edge_api` streams through LiteLLM directly and records its calls itself.
- `usage_scope(...)` is a context variable that tags each call with its source, purpose, run id and conversation. `run_agent_turn` opens one per turn.
- CliTool subprocesses have no scope of their own. Their calls are attributed to the parent run through `PAWN_PARENT_RUN_ID`, with `source: tool`.
- Tool calls are taken from each turn's steps. sallm adds a per-tool `elapsed_ms` to each step.
- Rows are buffered and inserted by a background thread every ~2 s. A database error drops the batch with a warning and never fails a turn.

**Config** (`analytics:`, in Settings → Portal):

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Record new rows. Past rows stay readable when this is off. |
| `retention_days` | `365` | Rows older than this are deleted once a day. `0` keeps them forever. |
| `store_conversation` | `true` | Keep the conversation key on each row. Off: rows carry only the run id. |

All three need a restart. `PAWN_USAGE_DISABLED=1` turns recording off for one process. The test suite sets it.

**Cost.** A catalog model can carry a price per 1M tokens:

```yaml
agent:
  providers:
    openrouter:
      models:
        - profile: deepseek.yaml
          price_input: 0.27
          price_output: 1.10
```

The cost column appears only when at least one model has a price. Unpriced and local models count as 0. Prices are in whatever currency you use.

## Importing existing chats

Conversations that predate the portal (Obsidian plugin chats, Matrix rooms, the OpenAI-compatible API) live only in sallm. Import them once with:

```bash
pawn-server portal import --dry-run        # list what would be imported
pawn-server portal import                  # chat: and matrix: sessions → folder "Imported"
pawn-server portal import -p matrix: --folder Matrix --tag matrix
pawn-server portal import --all --limit 20 # every session with chat turns, 20 most recent
```

- Each imported chat keeps its sallm session id as its conversation key, so replying from the portal continues the same memory.
- Only user and assistant chat turns are mirrored. Tool calls, tool results and ingest rows stay in sallm.
- The vault context that plugin chat injected into user prompts is split off. The message shows as typed, and the context is kept in the message's `context` (`prompt_context`, `active_note`).
- By default only `chat:` and `matrix:` keys are imported. `note:` tasks, `voice:`, `coworker:` and diarization-session keys are automation; include them with `--prefix` or `--all`.
- Sessions already in the portal are skipped, so the command is safe to re-run. `--folder ''` imports without a folder.

The logic lives in `pawn_server/core/portal_import.py`.

## Config

```yaml
api:
  portal_dir: portal/dist          # built SPA served at /portal
portal:
  scratch_dir: "{agent_root}/Scratch"
  recent_limit: 50
  default_chat_sort: updated
  index_interval_seconds: 300      # 0 disables the reconcile loop
  index_images: true
  index_max_bytes: 25000000
  auto_name: true
  auto_name_every: 6
  link_preview:
    enabled: true
    timeout_s: 8
    allow_private: false           # true: also preview LAN addresses
sessions:
  trash_days: 30                   # restorable window; 0 purges on the next pass
  purge_interval_seconds: 3600     # 0 disables the purge loop
```

## Browser

The server browser, live (`g b`, or **Log in** on an Inbox item that needs a
person): a frame stream of Pawn's headless Chromium with an address bar, its
tabs, and your mouse, keys and paste sent back, so you can log the server
profile into sites from anywhere. See [BROWSE.md](BROWSE.md#logging-in-portal-browser-tab).
**Web | Tor** switches to the browser behind the server's Tor, for onion sites:
private by default, with New identity and Block scripts
([BROWSE.md](BROWSE.md#tor)). Files you download in either wait in a shelf
until you save them to the Library or a vault folder
([BROWSE.md](BROWSE.md#downloads)). `BrowserPanel.vue`, `components/browser/`.

## Assistants

The Assistants tab manages the voice assistants (Linux laptop, Android phone): presence, the active voice conversation, recent commands, phone-approved access requests, a test command, register (token shown once), rename and revoke, plus the shared wake-word clips and models. Voice turns are mirrored as chats in the `Voice` folder. API `GET /v1/portal/assistants` plus `/v1/devices/*` and `/v1/assistants/wake/*`. See [ASSISTANTS.md](ASSISTANTS.md).

## Tests

- Backend: `tests/test_portal_api.py`, `tests/test_portal_inbox.py`, `tests/test_portal_settings.py`, `tests/test_portal_import.py`, `tests/test_file_index.py`, `tests/test_sessions_api.py`, `tests/test_planner.py`, `tests/test_speakers_api.py`, `tests/test_assistants.py`, `tests/test_brainmap.py`, `tests/test_portal_pulses.py`, `tests/test_analytics.py` (aggregation, routes), `tests/test_usage_ledger.py` (hook, scopes, buffer, prune).
- Frontend: `make portal` (type check and build) and `make portal-test` (includes the brainmap engine tests in `portal/src/lib/brainmap/*.test.ts` and the mock board in `portal/src/api/mockBrainmap.test.ts`).
