# Backups

`pawn-server backup` writes a **full archive** of everything Pawn keeps, so one
file can rebuild a server. The same engine runs from the CLI, from a cron loop
inside `pawn-server serve`, and from **Settings → Diagnostics → Backups** in the
portal. Code: `pawn_server/core/backup/`.

## What goes in

| Section | Source | Archive path |
|---|---|---|
| `db` | PostgreSQL (`db_dsn`) | `db/pawn.dump` (pg_dump custom format) or `db/copy/*.csv.gz` + `db/copy/meta.json` |
| `vault` | `vault.s3` bucket/prefix: notes, `Pawn/…`, library articles | `s3/vault/<key>` |
| `audio` | top-level `s3:` bucket/prefix: session audio, screenshots, uploads | `s3/audio/<key>` |
| `state` | `agent.sallm.state_dir` (`.sallm/`): sallm chat memory (SQLite + Lance), `settings.override.yaml`, `background_model`, library media, voices, wake models | `state/<path>` |
| `matrix_store` | `matrix_bot.store_path`: the bot's E2EE keys | `local/matrix_store/<path>` |
| `browser` | `{state_dir}/browser` (Chromium, Browse, profile). **Off** by default: `pawn-server browser setup` re-creates it | `state/browser/…` |
| `secrets` | the loaded `pawnai.yaml`. **Off** by default (it holds tokens) | `local/config/pawnai.yaml` |
| — | `api.ssl_certfile` / `api.ssl_keyfile` when set | `local/certs/<file>` |

Left out on purpose: queue topics (transient; when a queue shares the audio
bucket its topic prefix is skipped), the backup folder itself,
`{state_dir}/diagnostics`, and model caches (Hugging Face, Ollama).

Every archive is a **full copy**. Audio is usually most of it, so size
retention (`keep_last`) and the disk with that in mind. `pawn-server backup run
--dry-run` prints the estimate.

## Layout and integrity

An archive is an uncompressed tar named `pawn-backup-YYYYMMDDTHHMMSSZ.tar`
(the dump is already compressed, audio is compressed media). Each member is
staged in full before it is appended, so a failed download never leaves a
truncated member. `manifest.json` is the last member: Pawn version, trigger,
include flags, per-section counts and bytes, warnings, and the size and
sha256 of every member. The file is written as `….tar.partial` and renamed
only once the manifest is in, so any `pawn-backup-*.tar` on disk is complete.
A sidecar `….tar.json` holds the same manifest for quick listing.

SQLite files in the state dir (sallm `state.db`) are copied through SQLite's
online backup API, so WAL content is included and the copy is consistent.
Lance vector files are copied as they are; a backup taken while the agent
writes memory may miss the newest vectors (sallm re-embeds on demand).

`pawn-server backup verify FILE` re-hashes every member against the manifest
and checks the dump header.

## Database

`backup.pg_dump` chooses how:

- `auto` (default): `pg_dump` on PATH, then `docker exec pawn-diarize-postgres
  pg_dump`, then the Python COPY fallback. A method that fails (for example a
  pg_dump older than the server) falls through to the next one with a
  warning.
- a path to `pg_dump` (or its directory), e.g. `/usr/lib/postgresql/17/bin/pg_dump`
- `docker:<container>`
- `copy`: Python only. One `COPY … TO STDOUT (FORMAT csv, HEADER)` per public
  table in a single `REPEATABLE READ` transaction, plus the alembic revision,
  sequence values and extensions in `db/copy/meta.json`.

The password goes to `pg_dump` through `PGPASSWORD` and never appears on a
command line (`docker exec -e PGPASSWORD` passes the variable by name).

## Configuration

```yaml
backup:
  enabled: false            # cron loop in `pawn-server serve` (--no-backup turns it off)
  cron: "30 3 * * *"
  timezone: UTC
  dir: ""                   # empty → {state_dir}/backups
  keep_last: 7              # 0 keeps all
  remote_keep_last: 0       # 0 → keep_last
  s3:                       # optional off-box copy of each archive (+ its .json)
    bucket: ""
    prefix: pawn-backups/
    endpoint_url: null
    access_key: null
    secret_key: null
    region: null
  pg_dump: auto
  include: {db: true, vault: true, audio: true, state: true, matrix_store: true, browser: false, secrets: false}
  max_age_hours: 36         # Storage & health warns past this
```

Everything except `backup.s3` credentials is editable in the portal Settings
under **Backup**. Env vars follow the usual pattern
(`PAWN_BACKUP__S3__BUCKET`, …). Use a bucket (ideally another provider or
region) that is not the vault or audio bucket.

## Commands

```bash
pawn-server backup run --dry-run          # what would go in, with sizes
pawn-server backup run                    # write one archive now, upload, prune
pawn-server backup run --only db,vault    # sections: db,vault,audio,state,matrix_store,browser,secrets
pawn-server backup run --include-secrets  # also pawnai.yaml
pawn-server backup list                   # local + remote archives, recent runs
pawn-server backup verify FILE
pawn-server backup prune
pawn-server backup restore FILE --confirm [--only …] [--force] [--to-vault-bucket B] [--to-audio-bucket B]
```

One backup runs at a time (a lock on `{dir}/.lock`): the cron loop skips a
fire while another backup holds it, and the portal button answers 409. Each
attempt is a `backup_runs` row (migration 0044) when the database is
reachable; progress shows on the Backups page and in the `backup` heartbeat.

## Restore

Restore is CLI-only and refuses to run unless:

- `--confirm` is passed;
- the archive verifies;
- `pawn-server serve` is not answering on `api.port` (or `--force`);
- for `db`, the target database is empty (no rows outside `alembic_version`),
  or `--force`.

Runbook for a new machine:

1. Install Pawn, write `pawnai.yaml` (or take it from `local/config/` if the
   archive has it), start Postgres: `docker compose -f docker/docker-compose.yml up -d postgres`.
2. `pawn-server backup verify FILE`
3. `pawn-server backup restore FILE --confirm`
   - `db`: a pg_dump archive is loaded with `pg_restore --clean --if-exists`
     (same PATH / docker resolution as dumping); a COPY archive first runs
     `alembic upgrade <revision>` and then loads each table with foreign-key
     triggers off (needs a superuser role, as in the bundled container) and
     restores sequences.
   - `vault` / `audio`: objects are uploaded to the configured buckets (or
     `--to-*-bucket`); objects that already exist with the same size are
     skipped unless `--overwrite-objects`.
   - `state` / `matrix_store`: the current contents are moved to
     `<dir>.pre-restore-<timestamp>` first (the backup folder stays put).
   - `files`: TLS files and the config go to `{state_dir}/restored/`; the
     live `pawnai.yaml` is never overwritten.
4. `alembic upgrade head`, then start `pawn-server serve`.

## Health

**Settings → Diagnostics → Storage & health** warns when the last good backup
is older than `max_age_hours`, when the last run failed, when scheduled
backups are off, and when the backup disk has less free space than the last
archive needs. See `docs/PORTAL.md` (Diagnostics).
