# Pawn demo

An isolated Pawn with invented data. It feeds the screenshots and the browser demo of the
public site (`../hugo-pawnai`). Nothing here reads or writes the live system.

| | Live | Demo |
|---|---|---|
| Server | 8000 | 127.0.0.1:8100, token `pawn-demo` |
| Database | 5433 | 127.0.0.1:5434 (`pawn-demo-postgres`) |
| Storage | the real bucket | 127.0.0.1:9100 (`pawn-demo-s3`) |
| State, portal build | `.sallm/`, `portal/dist` | `~/.local/share/pawn-demo/` |

Shared with live: only the local model server on 11434.

**Run every command through `demo/run.py`** (the Makefile does). Parts of Pawn read `pawnai.yaml`
from the current folder, so a command started in the checkout would use the live database.
`run.py` moves to the demo folder, drops `PAWN_*` variables and stops if `guard.py` finds
anything that points at live.

```bash
cd demo
make up migrate portal
R="../.venv/bin/python run.py python"
../.venv/bin/python run.py python demo/make_audio.py
$R demo/seed_sessions.py enroll && $R demo/seed_sessions.py transcribe && $R demo/seed_sessions.py correct
$R demo/seed_work.py vault && $R demo/seed_work.py sessions   # about 6 minutes a meeting
make serve                                                     # another terminal
make seed shots
$R demo/shots/companion.py                                     # the browser extension
```

The browser demo on the site is the real portal playing back a recording of this server:

```bash
$R demo/browser/record.py ~/projects/hugo-pawnai/static/demo/data
cd ../portal && PAWN_SITE=~/projects/hugo-pawnai npx vite build --config vite.webdemo.config.ts
$R demo/browser/check.py http://127.0.0.1:1414/demo/           # site preview running
$R demo/browser/zones.py http://127.0.0.1:1414/demo/           # same pages on any date, in any time zone
$R demo/shots/clips.py                                         # films the browser demo
```

Neither build empties its folder: remove `static/demo/` by hand before the last build of a release.
Pawn's own browser for the demo: `../.venv/bin/python run.py pawn-server browser setup`.

- `story/`: people, meeting scripts, notes, calendar, chats. All dates are relative to today.
- `seed_sessions.py correct`: the diarizer merges some of the synthetic voices. Four meetings are
  corrected from the script; do not use them for screenshots of the transcript itself.
- `shots/shots.yaml`: one entry per screenshot. `leaks.py` fails a shot that shows a private word.
- There is no reset target. To start over, remove the containers with their volumes and the
  `state` and `audio` folders by hand.
