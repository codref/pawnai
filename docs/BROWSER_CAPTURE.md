# Snippet capture API (`/v1/captures`)

Ordered text and image snippets appended to a vault note (or a Research inbox
atom, or a session transcript's Annotations). Its client today is the
[Thunderbird add-on](THUNDERBIRD_CAPTURE.md); agents and scripts can use it too.

The browser extension no longer uses it: since 0.4 it is the **Pawn
Companion**, which drops notes as portal annotations on the page. See
[BROWSER_COMPANION.md](BROWSER_COMPANION.md).

Vault writes sync into Obsidian through Sync Engine.

## Targets

| Target | What happens |
|--------|----------------|
| New page (default) | Creates `Pawn/Captures/{YYYY-MM-DD} {title}.md` with `pawn: capture`. Later saves append to the same path. |
| Planner event… | Upserts a `pawn: event` note under `Pawn/Events/` (`kind: event`; title/start/end + snippet body). See [PLANNER.md](PLANNER.md). |
| Research… | One inbox note per snippet under `capture.inbox_dir` (default `Pawn/Captures/Inbox/`). Optional collection + hint. When `capture.auto_enrich` is true, enqueues a `capture_enrich` job per new note. |
| Recent capture | Append to an existing note under `Pawn/Captures/`. |
| Session | If `vault_notes` maps the session to a transcript, snippets are spliced into that note’s `## Annotations` section (preserved on transcript push). Otherwise a capture note is created with `session_id` in frontmatter. |
| Other note | Append to a vault path. Allowed under `Pawn/`; outside that root the note needs `pawn: editable`. |

Images are stored at `Pawn/Captures/assets/{snippet-id}.png` (or jpg/gif/webp)
and embedded with Obsidian wikilinks. Each block is wrapped in
`<!-- pawn-snippet:{id} -->` … `<!-- /pawn-snippet:{id} -->` so retries are
idempotent and the panel can delete a saved row.

Coworker does not extract dump capture notes. Research enrich is a separate
`capture_enrich` job (sallm ReAct with the `research_capture` skill).

## Research enrich

Config (`capture:` in `pawnai.yaml`):

```yaml
capture:
  inbox_dir: "{agent_root}/Captures/Inbox"
  enriched_dir: "{agent_root}/Research"
  entity_path_template: "{enriched_dir}/{collection}/{entity}.md"
  model: ""            # catalog id; empty → background / agent.default
  auto_enrich: true
  auto_file: false     # true → agent may set status: filed when confident
  instructions: ""
```

Collections are **not** declared in config. They emerge as folders under
`enriched_dir`. A client may leave collection blank (agent proposes) or
pick an existing folder from `GET /v1/captures/collections`.

After enrich, inbox notes have `status: proposed` (or `filed` when auto_file
succeeds). Triage in the Obsidian Inbox **Captures** chip (Items-style cards):
**File** / **Ignore** / **Open** (`POST /v1/captures/file`). Filing links the
capture under the entity note’s `## Captures` section without moving the inbox
file.

Enrich updates capture frontmatter only via the `capture_update` CliTool
(parse + YAML dump), not `note_write`, so captions that contain `:` stay valid
Obsidian properties. Job results for `capture_enrich` store the answer body
only (`strip_tool_trail`); the Jobs tab strips any legacy `[tool]` prefix
before markdown render.

## HTTP API

Bearer token (`api.token`), same as the Obsidian plugin.

### `GET /v1/meta`

Returns `{ "obsidian_vault_name": "…" }` from `vault.obsidian_vault_name` so the
browser panel can build Obsidian open links. Empty string when unset.

### `GET /v1/sessions?limit=&q=`

Recent diarization sessions from the database, plus `transcript_path` when
mapped in `vault_notes`.

### `GET /v1/captures?limit=`

Recent markdown notes under `{agent_root}/Captures/` (assets excluded).
Each row includes `path`, `title`, optional `session_id`, and when present
`source_url` plus `anchors` (page overlay metadata).

### `GET /v1/captures/anchors?page_key=&site=`

Reverse lookup for in-page overlays. Scans recent Captures (+ research inbox)
frontmatter for matching `anchors[].page_key` (optional `site` filter, e.g.
`teams`). Returns `{ object, data: [{ path, title, snippet_id, site, page_key,
message_id, deep_link, fallback }] }`.

### `GET /v1/captures/collections`

Existing collection folder names under `capture.enriched_dir` (discovered from
the vault, not from config).

### `POST /v1/captures`

```json
{
  "target": {
    "kind": "new",
    "title": "Teams agenda",
    "source_url": "https://…",
    "path": null,
    "session_id": null,
    "collection": null,
    "hint": null
  },
  "snippets": [
    {
      "id": "a1b2c3d4e5f6a7b8",
      "kind": "text",
      "text": "…",
      "source_url": "https://…",
      "captured_at": "2026-10-07T10:00:00Z",
      "anchor": {
        "site": "teams",
        "page_key": "19:…@thread.v2",
        "message_id": "1563480968434",
        "deep_link": "https://teams.microsoft.com/l/message/…",
        "fallback": {
          "author": "Robert Bryant",
          "text_quote": "No reply yet…",
          "approx_time": "6:36 PM"
        }
      }
    },
    {
      "id": "c0ffee00c0ffee00",
      "kind": "image",
      "data_base64": "…",
      "media_type": "image/png",
      "captured_at": "2026-10-07T10:01:00Z"
    }
  ]
}
```

`kind` on the target: `new` | `capture` | `note` | `session` | `research`.
Response includes `path`, `mode` (`append`, `annotations`, or `research`),
`written`, `skipped`, and `images`. When overlays were registered (`new` /
`capture` / `research` only), also `anchors`. Research also returns `paths`,
`enrich_paths`, `enrich`, and optionally `jobs`.

Optional per-snippet `anchor` is merged into the capture note’s frontmatter
`anchors:` list (deduped by `snippet_id`). Prefer `deep_link` as `source_url`
when the client omits one.

Image payloads are capped at 4MB (same as chat vision).

## Anchors (deprecated)

`GET /v1/captures/anchors` and the `anchor` field on snippets served the old
extension's Teams overlay badges, removed in 0.4. The endpoint still answers
but has no client.

### `POST /v1/captures/file`

File or ignore a research inbox note:

```json
{ "path": "Pawn/Captures/Inbox/…md", "collection": "movies", "entity": "blade-runner" }
```

Or `{ "path": "…", "ignore": true }`.

### `DELETE /v1/captures/snippets/{id}?path=`

Removes one marked block from the note and deletes its asset under
`Pawn/Captures/assets/` when present. The Obsidian plugin replaces
`<!-- pawn-snippet:… -->` markers in the source editor with a chip that
calls this endpoint (local edit first; asset cleanup still runs if the
markers are already gone).

## Implementation

- Server: [`pawn_server/core/captures.py`](../pawn_server/core/captures.py),
  [`pawn_server/core/capture_config.py`](../pawn_server/core/capture_config.py),
  [`pawn_server/core/capture_enrich.py`](../pawn_server/core/capture_enrich.py)
- Config: `CaptureConfig` on `AgentConfig` (`pawn_agent/utils/config.py`)
- Skill: `research_capture` in [`pawn_agent/core/sallm_skills.py`](../pawn_agent/core/sallm_skills.py)
- Routes: [`pawn_server/core/api_server.py`](../pawn_server/core/api_server.py)
- Tests: [`tests/test_captures_api.py`](../tests/test_captures_api.py)
- Browser extension (no longer a client): [BROWSER_COMPANION.md](BROWSER_COMPANION.md)
- Thunderbird counterpart: [THUNDERBIRD_CAPTURE.md](THUNDERBIRD_CAPTURE.md)
- Obsidian Captures chip: [`obsidian-plugin/pawn/src/inbox/`](../obsidian-plugin/pawn/src/inbox/)
