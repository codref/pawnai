# Plan: Matrix notifications you can open on a phone

Status: built 2026-12-30, tested on this machine; not yet tried on a phone.

Changed after review: Obsidian links are gone. A message has a dead drop, a Pawn
link or both; without a public address it has no link. `vault.obsidian_vault_name`
and `GET /v1/meta` were removed with them.

## Goal

A Matrix interruption carries two links that work on a phone:

```
Pawn: commitment on Hiring
Send the revised offer to Marta by Friday
Reply: file a1b2 | task a1b2 | later a1b2 | ignore a1b2
Read (30 days) · Open in Pawn
```

- **Read**: a dead drop. No login, no password, expires after 30 days.
- **Open in Pawn**: the portal, on that exact item or note, where you can act on
  it. The portal asks for its token once per browser.

## How it works today

- `pawn_server/core/notify.py` turns every link into `obsidian://open?...`.
  `vault_tasks._notify_matrix` does the same on its own path.
- Pulse alerts pass a web address, which also gets wrapped as an Obsidian link
  and is broken.
- The morning message links `Pawn/Today.md`, but the brief it announces is
  written to `Pawn/Daily/{date}.md`.
- `sharing.public_url` is already set to `https://nvidiasol.codref.org:4000`,
  sharing is on, and `/portal/`, `/s` and `/v1/share/open` answer from there.
  No proxy change is needed.
- The portal can already open a note from a link (`#/file?key=`), but not an
  inbox item.

## Decisions

1. **One public address.** Reuse `sharing.public_url` instead of adding a second
   setting. Accept it with or without a trailing `/portal`. If it is empty,
   send no link.
2. **New share kind `item`**, instead of sharing the item's note. The note can be
   removed when an item closes, and it holds related notes and ids that should
   not go out.
3. **No password, 30 days, frozen.** The page shows what was true when Pawn
   interrupted you, even if the item is filed later.
4. **Which messages get a drop:** inbox items, people updates, pulse alerts, the
   morning brief, the weekly review and vault results. Call alerts and reminders
   get only the portal link: they are short-lived, and a 30-day public copy of
   meeting notes is not worth it.
5. **Off by default in the code**, switched on for this install, because these are
   public links that nobody reviews first.

## Changes

### 1. Links (`pawn_server/core/notify_links.py`, new)

- `portal_link(cfg, item_id=, key=)` returns `{base}/portal/#/inbox?item={id}`
  or `{base}/portal/#/file?key={key}`.
- `links_for(cfg, kind, link, item_id)` returns the portal link, the drop, and
  the web page for a pulse.
- `notify()` and `vault_tasks._notify_matrix` both use it. Matrix gets Markdown
  links `[Read (30 days)](<...>)`, so underscores in a token cannot break the
  address. ntfy gets the portal link only, since its server may be a third party.
- The morning message links the daily note.

### 2. Drops for notifications

- Settings, shown under Settings → Sharing: `sharing.notify_drops` (bool, off)
  and `sharing.notify_ttl` (`30d`, cut to `sharing.max_ttl` if longer).
- `share_docs.build_item`: an allowlist of text, context, quote, thread, owner,
  due date, reason, source title and date. Never the payload, ids, related notes
  or paths. The drop ends if the item is deleted or its session is trashed.
- `notify()` creates the drop with `password_mode="none"` and
  `options.origin = "notify"`. No migration.
- No drop, portal link only, when the text looks like it holds a credential
  (`warnings_for`), when the note is not shareable, or when creation fails. The
  message always goes out.
- If no channel takes the message, the new drop is revoked.
- The agent still has no way to create a link: `queue_push` cannot ask for one.

### 3. Portal

- `#/inbox?item={id}` shows that item at the top of the Inbox with its actions,
  whatever the filter and even if it is closed. Needs `GET /v1/items/{id}`.
- Dead drops tab: icon for `item`, a **Notifications** filter so automatic drops
  do not bury the ones you made, and opening one goes to the inbox item.
- Share page: `item` uses the existing section layout; check it at 390 px width.

### 4. Tests and docs

- `tests/test_notify.py`: both links, no public address, pulse web address, ntfy
  without a drop, credential text, failed creation, revoke when undelivered.
- `tests/test_shares.py`: leak test for `item`, 30-day expiry and its cap,
  deleted item, trashed session.
- `docs/SHARING.md` ("Only the portal creates links" changes), `docs/COWORKER.md`,
  `docs/MATRIX_BOT.md`, `docs/PORTAL.md`, `AGENTS.md`, and the public guide page.

### 5. Switch on and check

Set `sharing.notify_drops` in Settings, run `make portal`, restart
`pawn-server serve`, then send one real interruption and open both links on the
phone.

## Order

1. Portal links in both senders, and the pulse and morning link fixes. Useful alone.
2. `#/inbox?item=`.
3. The `item` drop, settings and Dead drops filter.
4. Docs, then switch on.

## Risks

- **Anyone who gets the link can read it for 30 days.** It is a 256-bit token, but
  it sits in the Matrix room history, so everyone in the notify room can open it.
  Revoke one, or all, from the Dead drops tab.
- **The link passes through the S3 queue** and is deleted once delivered. A failed
  delivery stays in the queue's dead-letter folder until it is emptied.
- **Old messages keep their Obsidian links.** Only new ones change.
