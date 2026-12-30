# Sharing: dead drops

A dead drop is a read-only public link to one thing: a **chat**, a **vault
file** (Markdown, text, image or PDF), a **library item**, a **session
transcript** or an **inbox item**. It is off until you turn it on.

## Turn it on

```yaml
sharing:
  enabled: true
  public_url: https://pawn.example.org:4000   # put into new links
  # default_ttl: 7d
  # max_ttl: 90d
  # allow_no_expiry: false
  # default_password: true
  # max_asset_mb: 300
  # access_log_days: 90
  # notify_drops: false      # dead drops in Matrix notifications
  # notify_ttl: 30d
```

The same fields are in the portal under **Settings → Sharing**. Run
`alembic upgrade head` (migration 0061) and `make portal` first.

## Use it

**Share…** is in the right-click menu (chats, files, sessions), in a tab's menu
and in the Library inspector. The dialog shows exactly what the recipient will
get and warns when the text looks like it holds a credential. Defaults: expires
in 7 days, generated password, frozen.

- **Frozen**: the content as it was when you shared it. Files are copied to
  `{state_dir}/shares/{id}/`.
- **Live**: follows later changes until the link ends.
- **Burn after N opens**: every successful open counts, a reload included.

The link and password are shown once. Send them on different channels.

**Dead drops** (`g x`) lists every link: opens, access log, expiry, lock state,
new link, new password, revoke, **Burn all**. Without the portal:
`pawn-server shares list|revoke ID|revoke-all`.

## Notifications

With `sharing.public_url` set, every notification links to the portal: the inbox
item (`#/inbox?item=`) or the note (`#/file?key=`). The address works with or
without `/portal` at the end. Without it, notifications have no links.

`sharing.notify_drops` (**Dead drops in notifications**) adds **Read**, a frozen
drop without a password that lives for `sharing.notify_ttl` (30 days, never
longer than `max_ttl`). It is meant for reading on a phone.

- Inbox items, people updates, pulse alerts, the morning and weekly notes and
  vault results get one. Call alerts and reminders get only the portal link.
- If the content seems to hold a credential, cannot be shared, or the drop
  fails, the message goes out with the portal link alone.
- Only Matrix gets the drop. ntfy gets the portal link. A message that could not
  be queued has its drop revoked.
- Anyone in the notification room can open it. These drops are under
  **Notifications** in the Dead drops tab; **Burn all** ends them too.

Logic: `pawn_server/core/notify_links.py`; tests: `tests/test_notify_links.py`.

## What leaves

| Kind | Included | Never included |
|---|---|---|
| Chat | title, both sides' text, images you attached | injected context, tool trail, model and run ids, archived messages, annotations, side chats, files the chat wrote |
| Vault file | Markdown body, or the image / PDF | frontmatter, comments, linked and embedded notes, paths |
| Library | title, source link, summary, article, narration, audio | your `## Notes`, relevance to goals, tags, collection |
| Inbox item | text, context, quote, thread, owner, due date, why you were notified (not for pulses), name of the source | payload, ids, related notes, paths |
| Session | title, date, turns with speaker names (or "Speaker 1, 2…") | source audio, screenshots, annotations, items, speaker ids |

Inline `pawn-block` tables, charts and stats are shown; `pulse` and `map`
blocks are not.

## Security

- The link token is 256 random bits; only its sha256 is stored. It sits after
  `#`, so it never appears in proxy logs. Passwords are scrypt hashes.
- Wrong password: 403. Five per address in 15 minutes, then 429; twenty in all
  locks the drop until you unlock it. Unknown links are 404 and count towards
  the API's scan ban.
- A successful open gives the page a one-hour grant. Revoke, a new link or a
  new password end it at once.
- Deleting, moving or trashing the original in Pawn revokes its drops. Every
  open also checks that it still exists, which covers deletes made in Obsidian.
- The page at `/s` is a separate bundle with a strict content security policy:
  no raw HTML, nothing loaded from other hosts, no access to the portal token.
- Links are created by you in the portal and, when switched on, by the server for
  its own notifications. The agent has no tool for it.
- An inbox item's drop ends when the item is ignored or deleted, or its session
  goes to the trash. Filing it keeps the drop.

**Not covered:** the server holds the plain text (this is not end-to-end
encryption), and anyone with the link and password can copy what they read.

## Behind nginx

Set `api.trust_proxy` so limits and the access log see real addresses. The
public routes are `/s`, `/portal/assets/` and `/v1/share/`. If the rest of
Pawn does not need to be reachable from outside, allow only those three from
the internet and keep the portal and API on your LAN or VPN.
