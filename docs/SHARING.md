# Sharing: dead drops

A dead drop is a read-only public link to one thing: a **chat**, a **vault
file** (Markdown, text, image or PDF), a **library item** or a **session
transcript**. It is off until you turn it on.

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

## What leaves

| Kind | Included | Never included |
|---|---|---|
| Chat | title, both sides' text, images you attached | injected context, tool trail, model and run ids, archived messages, annotations, side chats, files the chat wrote |
| Vault file | Markdown body, or the image / PDF | frontmatter, comments, linked and embedded notes, paths |
| Library | title, source link, summary, article, narration, audio | your `## Notes`, relevance to goals, tags, collection |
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
- Only the portal creates links. The agent has no tool for it.

**Not covered:** the server holds the plain text (this is not end-to-end
encryption), and anyone with the link and password can copy what they read.

## Behind nginx

Set `api.trust_proxy` so limits and the access log see real addresses. The
public routes are `/s`, `/portal/assets/` and `/v1/share/`. If the rest of
Pawn does not need to be reachable from outside, allow only those three from
the internet and keep the portal and API on your LAN or VPN.
