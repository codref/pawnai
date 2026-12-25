"""Record what the demo server answers, for the browser demo on the website.

Usage: ``python demo/run.py python demo/browser/record.py <site>/static/demo/data``

Writes ``tape.json`` (every read the portal makes, see portal/src/api/demo.ts)
and the audio and pictures next to it. The same leak check as the screenshots
runs over the whole tape before anything is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leaks import find  # noqa: E402

BASE = "http://127.0.0.1:8100"
TOKEN = "pawn-demo"

http = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120)
out = Path(sys.argv[1])
tape: dict[str, dict[str, Any]] = {}
missing: list[str] = []


def q(value: Any) -> str:
    return urllib.parse.quote(str(value), safe="")


def key_of(path: str) -> str:
    """The same spelling as tapeKey() in demo.ts."""
    u = urllib.parse.urlsplit(path)
    pairs = sorted(urllib.parse.parse_qsl(u.query, keep_blank_values=True), key=lambda p: p[0])
    query = urllib.parse.urlencode(pairs, quote_via=urllib.parse.quote_plus, safe="*-._")
    return urllib.parse.unquote(u.path) + (f"?{query}" if query else "")


def get(path: str) -> Any:
    r = http.get(path)
    if r.status_code != 200:
        missing.append(f"{r.status_code} {path}")
        return {}
    if "json" not in r.headers.get("content-type", ""):
        tape[key_of(path)] = {"file": keep(r.content, r.headers["content-type"])}
        return {}
    tape[key_of(path)] = {"body": r.json()}
    return r.json()


def keep(data: bytes, kind: str) -> str:
    """Store media under its hash; meeting audio is speech, so 48 kbit is plenty."""
    ext = {"audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav", "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/svg+xml": "svg"}.get(kind.split(";")[0], "bin")
    name = f"{hashlib.sha256(data).hexdigest()[:16]}.{ext}"
    (out / name).write_bytes(data)
    if ext in ("mp3", "wav"):
        small = name.rsplit(".", 1)[0] + ".m.mp3"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(out / name), "-map", "0:a", "-map_metadata", "-1", "-ac", "1", "-b:a", "48k", str(out / small)], check=True)
        (out / name).unlink()
        return small
    return name


def each(paths: list[str]) -> list[Any]:
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(get, paths))


def media_links(value: Any) -> Any:
    """Point signed media links at the kept file."""
    if isinstance(value, dict):
        return {k: media_links(v) for k, v in value.items()}
    if isinstance(value, list):
        return [media_links(v) for v in value]
    if isinstance(value, str) and value.startswith("/v1/media/"):
        r = http.get(value)
        return f"/demo/data/{keep(r.content, r.headers['content-type'])}" if r.status_code == 200 else ""
    return value


# Pawn searched the real web for the invented company and found real ones.
STRANGERS = re.compile(r"sprig-official|\bsprig\.com|linkedin\.com|google\.com/search|bing\.com|producthunt\.com|//x\.com", re.I)


def clean(value: Any) -> Any:
    """Without what other people's pages said to Pawn's browser, and without strangers."""
    if isinstance(value, dict):
        if "args" in value and "result" in value:  # a device command
            value = {**value, "result": None}
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value if not (isinstance(v, dict) and STRANGERS.search(json.dumps({**v, "result": None})))]
    if isinstance(value, str) and STRANGERS.search(value):
        return "\n".join(line for line in value.split("\n") if not STRANGERS.search(line))
    return value


def main() -> None:
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    today = now.date()

    chats = get("/v1/portal/chats")["chats"]
    each([
        "/v1/pawn/models", "/v1/portal/folders", "/v1/portal/tags", "/v1/portal/styles", "/v1/portal/clips",
        "/v1/portal/annotations", "/v1/portal/workspace?name=default", "/v1/portal/inbox/counts", "/v1/portal/inbox/board",
        "/v1/portal/inbox/ideas", "/v1/portal/inbox/ideas?status=inbox", "/v1/portal/inbox/captures?scope=inbox", "/v1/captures/collections",
        "/v1/sources/muted", "/v1/portal/settings", "/v1/portal/settings/status", "/v1/portal/settings/scheduler",
        "/v1/portal/settings/config", "/v1/portal/settings/storage", "/v1/portal/settings/backups", "/v1/portal/extension",
        "/v1/portal/skills", "/v1/portal/slash", "/v1/sessions/trash", "/v1/web/notes", "/v1/web/visits", "/v1/web/trail/config",
        "/v1/portal/shares", "/v1/portal/browser/status", "/v1/portal/library/counts", "/v1/portal/library/duplicates",
        "/v1/portal/library/tags", "/v1/portal/library/voices", "/v1/portal/files/recent-edits", "/v1/portal/files/recent-edits?limit=30",
        "/v1/portal/files/crypto", "/v1/portal/boards/wall", "/v1/portal/boards", "/v1/portal/drops",
        *[f"/v1/portal/settings/analytics?range={r}" for r in ("24h", "7d", "30d", "90d")],
        *[f"/v1/portal/search?q={w}" for w in ("kestrel", "march", "battery", "ruth", "enclosure", "ines")],
        *[f"/v1/portal/library?shelf={s}" for s in ("intake", "all", "untagged", "duplicates", "dead", "stale", "listen", "music", "podcasts", "archived")],
    ])
    each([p for c in chats for p in (f"/v1/portal/chats/{c['id']}", f"/v1/portal/chats/{c['id']}/resources")])
    each([f"/v1/portal/annotations?target_ref={q(c['id'])}" for c in chats])

    library = get("/v1/portal/library?limit=200&status=all").get("items") or get("/v1/portal/library?limit=200")["items"]
    tape["/v1/portal/library?limit=200&status=all"] = {"body": {"items": library, "total": len(library)}}
    each([f"/v1/portal/library/{i['id']}" for i in library])
    each([f"/v1/portal/library/{i['id']}/media" for i in library if i.get("audio_path")])
    for p in get("/v1/portal/library/playlists").get("playlists", []):
        get(f"/v1/portal/library/playlists/{p['id']}")

    files = [{"path": f} if isinstance(f, str) else f for f in get("/v1/portal/files?recursive=true")["files"]]
    folders = {""} | {str(Path(f["path"]).parent) for f in files} | {str(p) for f in files for p in Path(f["path"]).parents}
    each([f"/v1/portal/files?prefix={q(f)}" for f in sorted(folders - {".", ""})] + ["/v1/portal/files"])
    texts = [f["path"] for f in files if f["path"].endswith((".md", ".enc", ".base"))]
    each([f"/v1/portal/files/content?key={q(p)}" for p in texts] + [f"/v1/portal/files/tags?key={q(p)}" for p in texts])
    pictures = [f["path"] for f in files if f["path"].endswith((".png", ".jpg", ".webp"))]
    each([f"/v1/portal/files/content?key={q(p)}&raw=true" for p in pictures])

    open_items = "statuses=new%2Cnotified%2Csnoozed&limit=50&offset=0"
    each([f"/v1/items?{open_items}{lane}" for lane in ("", *(f"&lane={x}" for x in ("inbox", "approvals", "watch", "ledger", "feed", "fold")))])

    sessions = get("/v1/sessions")["data"]
    for s in sessions:
        sid = s["session_id"]
        each([f"/v1/sessions/{sid}", f"/v1/sessions/{sid}/transcript", f"/v1/sessions/{sid}/transcript?words=1", f"/v1/items?source_ref={sid}&limit=100"])
        body = http.post(f"/v1/sessions/{sid}/audio-url").json()
        for u in body.get("files", []):
            u["url"] = f"/demo/data/{keep(httpx.get(urllib.parse.urljoin(BASE, u['url']), headers=http.headers if u['url'].startswith('/') else {}, timeout=120).content, 'audio/wav')}"
        tape[f"POST /v1/sessions/{sid}/audio-url"] = {"body": body}
    each([f"/v1/speakers/{q(s['id'])}" for s in get("/v1/speakers")["data"]] + ["/v1/speakers?include_inactive=true"])

    monday = today - timedelta(days=today.weekday())
    days = [today + timedelta(days=n) for n in range(-14, 8)]
    span = lambda a, b: [f"/v1/planner/range?from={a}&to={b}", f"/v1/planner/events?from={a}&to={b}"]  # noqa: E731
    each([f"/v1/planner/day?date={d}" for d in days] + [p for w in (-2, -1, 0, 1) for p in span(monday + timedelta(weeks=w), monday + timedelta(weeks=w, days=6))])
    each([f"/v1/portal/drops?date={d}" for d in days])

    assistants = get("/v1/portal/assistants")
    for d in assistants.get("assistants") or assistants.get("devices") or []:
        did = d.get("device_id") or d.get("id")
        each([f"/v1/portal/assistants/{did}/commands?limit=50", f"/v1/devices/{did}/places"])
    each(sorted({f"/v1/web/pages/{v['page']['id']}" for v in tape["/v1/web/visits"]["body"].get("visits", [])}))

    for p in get("/v1/portal/pulses").get("data", []):
        each([f"/v1/portal/pulses/{p['id']}{s}" for s in ("", "/entries", "/series")])
    boards = [b["name"] for b in tape["/v1/portal/boards"]["body"]["boards"]]
    for b in boards:
        each([f"/v1/portal/brainmaps/{b}", f"/v1/portal/brainmaps/{b}/layout"])
        if b != "items":
            each([f"/v1/portal/boards/{b}{s}" for s in ("", "/tray?state=tray", "/tray?state=discarded", "/log?limit=100", "/shifts?limit=20", "/reads")])
    subjects = set(re.findall(r'"subject_id": "([0-9a-f-]{36})"', json.dumps([tape[f"/v1/portal/brainmaps/{b}"] for b in boards if f"/v1/portal/brainmaps/{b}" in tape])))
    each([f"/v1/emergence/subjects/{s}" for s in sorted(subjects)])

    # Whatever a visit to every page asked for and the list above lacks (check.py).
    extra = Path(__file__).with_name("extra-reads.txt")
    if extra.is_file():
        each([line for line in extra.read_text().split() if key_of(line) not in tape])

    # Visitors start on the chat of the front page, not on whatever was open here.
    first = next(c["id"] for c in tape["/v1/portal/chats"]["body"]["chats"] if c["title"].startswith("Kestrel delay"))
    tape["/v1/portal/workspace?name=default"]["body"]["layout"] = {
        "version": 2,
        "tabs": [{"id": f"chat:{first}", "kind": "chat", "ref": first, "pinned": True, "sticky": False, "groupId": "main"}],
        "groups": [{"id": "main", "activeId": f"chat:{first}", "float": None}],
        "root": {"type": "group", "id": "main"},
        "focused": "main",
    }
    for r in tape.values():
        if "body" in r:
            r["body"] = media_links(r["body"])
    text = json.dumps({"at": now.replace(hour=8, minute=50, second=0, microsecond=0).isoformat(), "responses": {k: clean(v) for k, v in tape.items()}}, ensure_ascii=False, separators=(",", ":"))
    home = str(Path.home())
    text = text.replace(os.environ["PAWN_DEMO_HOME"], "/srv/pawn").replace(home, "/srv")
    text = re.sub("davide", "nora", text.replace("Davide", "Nora"))  # an example name in help texts
    assert not STRANGERS.search(text), STRANGERS.search(text)
    leaks = find(text, ("pawnai.yaml",))
    if leaks:
        for word in leaks:
            at = text.lower().find(word.rstrip('…').lower())
            print(f"LEAK {word}: …{text[max(0, at - 90):at + 60]}…")
        raise SystemExit(3)
    (out / "tape.json").write_text(text)
    print(f"{len(tape)} answers, {len(text) // 1024} KB, media {sum(f.stat().st_size for f in out.iterdir() if f.name != 'tape.json') // 1024} KB")
    for m in missing:
        print("  not available:", m)


if __name__ == "__main__":
    main()
