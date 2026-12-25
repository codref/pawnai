"""Fill the running demo server through its HTTP API.

    demo/run.py python demo/seed.py [STEP ...]     (default: every step in order)

Meetings come first, from seed_sessions.py and seed_work.py. Every step checks
what is already there, so it can be repeated.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from datetime import timezone
from typing import Any, Callable

import httpx
from common import API, HEADERS, RUNTIME, at, cfg, story
from sqlalchemy import create_engine, text

desk = story("desk")
http = httpx.Client(base_url=API, headers=HEADERS, timeout=600)


def call(method: str, path: str, body: Any = None, **kw: Any) -> Any:
    out = http.request(method, path, json=body, **kw)
    if out.status_code >= 400:
        raise RuntimeError(f"{method} {path}: {out.status_code} {out.text[:300]}")
    return out.json() if out.content else None


def sql(statement: str, **values: Any) -> None:
    with create_engine(cfg().db_dsn).begin() as db:
        db.execute(text(statement), values)


def utc(day: int, hhmm: str) -> Any:
    return at(day, hhmm).astimezone(timezone.utc).replace(tzinfo=None)


def titles() -> None:
    """The names Nora gave the meetings, and their local start times."""
    for m in story("meetings"):
        call("PATCH", f"/v1/sessions/{m['id']}", {"title": m["title"]})
        # The portal shows created_at without a zone as local time.
        sql("update transcription_segments set created_at=:t where session_id=:s", t=at(m["day"], m["time"]).replace(tzinfo=None), s=m["id"])


def events() -> None:
    have = set()
    for e in story("events"):
        start, end = at(e["day"], e["start"]), at(e["day"], e["end"])
        day = start.date().isoformat()
        if day not in have:
            existing = {x["title"] for x in call("GET", f"/v1/planner/day?date={day}").get("events", [])}
            have.add(day)
        if e["title"] in existing:
            continue
        body = {k: e[k] for k in ("title", "attendees", "location", "topics")}
        call("POST", "/v1/planner/events", {**body, "start": start.isoformat(), "end": end.isoformat()})


def checks() -> None:
    day = at(0, "09:00").date().isoformat()
    have = json.dumps(call("GET", f"/v1/planner/day?date={day}"))
    for line in desk["checks"]:
        if line not in have:
            call("POST", "/v1/planner/checks", {"text": line, "day": day})


def folders() -> dict[str, str]:
    have = {f["name"]: f["id"] for f in call("GET", "/v1/portal/folders")["folders"]}
    for f in desk["folders"]:
        if f["name"] not in have:
            made = call("POST", "/v1/portal/folders", {"name": f["name"]})
            have[f["name"]] = (made.get("folder") or made)["id"]
        call("PUT", "/v1/portal/styles/entry", {
            "kind": "folder", "ref": have[f["name"]], "icon": f["icon"], "icon_tint": f["tint"],
            "header": {"kind": "gradient", "preset": f["gradient"]},
        })
    for tag, color in desk["tags"].items():
        call("PUT", "/v1/portal/styles/tag", {"tag": tag, "color": color})
    return have


def chats() -> None:
    where = folders()
    have = {c["title"]: c for c in call("GET", "/v1/portal/chats")["chats"]}
    for c in desk["chats"]:
        if c["title"] in have:
            continue
        made = call("POST", "/v1/portal/chats", {"title": c["title"], "folder_id": where[c["folder"]], "tags": c["tags"]})
        cid = (made.get("chat") or made)["id"]
        for prompt in c["turns"]:
            began = time.monotonic()
            with http.stream("POST", f"/v1/portal/chats/{cid}/messages", json={"message": prompt, "model": c.get("model")}) as out:
                if out.status_code >= 400:
                    raise RuntimeError(out.read().decode()[:300])
                kinds = [line[7:] for line in out.iter_lines() if line.startswith("event: ")]
            print(f"  {c['title']}: {time.monotonic() - began:.0f}s, {'error' if 'error' in kinds else 'answered'}", flush=True)
        call("PATCH", f"/v1/portal/chats/{cid}", {"title": c["title"], "tags": c["tags"], "pinned": bool(c.get("pinned"))})
        when = utc(c["day"], c["time"])
        sql("update portal_messages set created_at = :t + (seq * interval '2 minutes') where chat_id=:c", t=when, c=cid)
        sql("update portal_chats set created_at=:t, updated_at = :t + interval '6 minutes' where id=:c", t=when, c=cid)


def library() -> None:
    have = {i["url"] for i in call("GET", "/v1/portal/library?limit=200")["items"]}
    for a in desk["articles"]:
        if a["url"] in have:
            continue
        made = call("POST", "/v1/portal/library", {"url": a["url"]})
        item = made.get("item") or made
        call("PATCH", f"/v1/portal/library/{item['id']}", {"collection": a["collection"], "tags": a["tags"]})
        print("  " + a["url"], flush=True)


def reread() -> None:
    """Read again what a site refused to a plain fetch: the browser gets the article."""
    for i in call("GET", "/v1/portal/library?limit=200")["items"]:
        if i["kind"] == "article" and (i.get("word_count") or 0) < 300:
            out = call("POST", f"/v1/portal/library/{i['id']}/reread")["item"]
            tags = next(a["tags"] for a in desk["articles"] if a["url"] in (out["url"], out.get("source_url")))
            call("PATCH", f"/v1/portal/library/{i['id']}", {"tags": tags})
            print(f"  {out['title']}: {out.get('word_count')} words", flush=True)


def presence() -> None:
    for d in call("GET", "/v1/devices")["devices"]:
        if d["platform"] != "server":
            call("POST", f"/v1/devices/{d['device_id']}/presence", {"state": "active" if d["kind"] == "phone" else "idle"})


def web() -> None:
    if not call("GET", "/v1/web/notes?limit=5").get("notes"):
        for n in desk["web_notes"]:
            anchor = {"exact": n["quote"], "prefix": "", "suffix": "", "start": 0, "end": len(n["quote"])}
            call("POST", "/v1/web/notes", {"url": n["url"], "title": n["title"], "anchor": anchor, "body_md": n["body"], "tags": n["tags"], "color": n["color"]})
    rows = [
        {"id": f"demo-{i}", "url": url, "title": title, "visited_at": at(day, hhmm).isoformat(), "dwell_s": dwell, "transition": "link", "device": "Desk computer"}
        for i, (url, title, day, hhmm, dwell) in enumerate(desk["trail"])
    ]
    call("POST", "/v1/web/visits", {"visits": rows})


def drops() -> None:
    for line in desk["drops"]:
        call("POST", "/v1/assistants/drops", {"text": line, "lang": "en"})


def devices() -> None:
    have = {d["name"] for d in call("GET", "/v1/devices")["devices"]}
    for d in desk["devices"]:
        if d["name"] not in have:
            call("POST", "/v1/devices/register", d)


def skills() -> None:
    call("PATCH", "/v1/portal/skills/m365", {"enabled": False})  # no Microsoft account here
    have = json.dumps(call("GET", "/v1/portal/skills")["user"])
    for name in ("follow_up", "standup"):
        if name in have:
            continue
        call("POST", f"/v1/portal/skills/templates/{name}")


def talk(cid: str, prompt: str) -> list[dict[str, Any]]:
    """One chat turn; returns the events."""
    events: list[dict[str, Any]] = []
    with http.stream("POST", f"/v1/portal/chats/{cid}/messages", json={"message": prompt}) as out:
        if out.status_code >= 400:
            raise RuntimeError(out.read().decode()[:300])
        for line in out.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def chat_once(title: str, folder: str, turns: list[str], tags: list[str], day: int, hhmm: str) -> str:
    """A chat with these turns, dated *day* *hhmm*. Skipped when it exists."""
    for c in call("GET", "/v1/portal/chats")["chats"]:
        if c["title"] == title:
            return c["id"]
    made = call("POST", "/v1/portal/chats", {"title": title, "folder_id": folders()[folder], "tags": tags})
    cid = (made.get("chat") or made)["id"]
    for prompt in turns:
        began = time.monotonic()
        talk(cid, prompt)
        print(f"  {title}: {time.monotonic() - began:.0f}s", flush=True)
    call("PATCH", f"/v1/portal/chats/{cid}", {"title": title, "tags": tags})
    when = utc(day, hhmm)
    sql("update portal_messages set created_at = :t + (seq * interval '2 minutes') where chat_id=:c", t=when, c=cid)
    sql("update portal_chats set created_at=:t, updated_at = :t + interval '6 minutes' where id=:c", t=when, c=cid)
    return cid


def extras() -> None:
    """Pawn itself proposes a pulse and a skill and researches a question."""
    # A small model sometimes only talks about it. Ask again from the start.
    skills = call("GET", "/v1/portal/skills")
    done = {
        "Supplier update, the way Elena likes it": "supplier" in json.dumps([skills["proposals"], skills["user"]]),
        "IP65 or IP67 for a greenhouse?": any("Pawn/Reads/" in str(f) and "IP6" in str(f) for f in call("GET", "/v1/portal/files?recursive=true")["files"]),
    }
    for c in call("GET", "/v1/portal/chats")["chats"]:
        if done.get(c["title"]) is False:
            call("DELETE", f"/v1/portal/chats/{c['id']}")
    for c in desk["extra_chats"]:
        if c["turns"][0].startswith("/research") and done.get(c["title"]) is not True:
            time.sleep(60)  # the chat before it is still writing its memory; the job would find the file locked
        chat_once(c["title"], c["folder"], c["turns"], c["tags"], c["day"], c["time"])


def pulse() -> None:
    """A pulse proposed with Pawn's own tools, approved as Nora would, run, and then talked about.

    The demo's small model does not manage to write the page script, so the
    script is in desk.json; everything after that is the product.
    """
    p, chat = desk["pulse"], desk["pulse"]["chat"]
    if not call("GET", "/v1/portal/pulses")["data"]:
        cid = chat_once(chat["title"], chat["folder"], [], chat["tags"], chat["day"], chat["time"])
        with tempfile.NamedTemporaryFile("w", suffix=".js") as f:
            f.write(p["script"])
            f.flush()
            tool = [sys.executable, "-m", "pawn_agent.tools.cli.recipes"]
            talk_to = ["--conversation", f"chat:{cid}"]
            subprocess.run([*tool, "propose", "--name", p["name"], "--start-url", p["url"], "--steps", p["steps"], "--script-file", f.name, *talk_to], check=True)
        subprocess.run([*tool, "pulse", "--recipe", "zephyr-releases", "--every", "12h", "--when", "new", "--name", p["name"], *talk_to], check=True)
    for row in call("GET", "/v1/portal/pulses")["data"]:
        if row["status"] == "proposed":
            call("POST", f"/v1/portal/pulses/{row['id']}/approve")
            call("POST", f"/v1/portal/pulses/{row['id']}/run")
            time.sleep(40)
    cid = next(c["id"] for c in call("GET", "/v1/portal/chats")["chats"] if c["title"] == chat["title"])
    if not any(m["role"] == "user" for m in call("GET", f"/v1/portal/chats/{cid}")["messages"]):
        talk(cid, chat["turns"][0])


def music() -> None:
    """Three quiet tracks made with ffmpeg: nobody else's rights in the picture."""
    have = {i["title"] for i in call("GET", "/v1/portal/library?limit=200")["items"]}
    for n, (title, chord) in enumerate(desk["tracks"], 1):
        if title in have:
            continue
        out = RUNTIME / "audio" / f"track-{n}.mp3"
        tones = "+".join(f"0.12*sin(2*PI*{f}*t)*(0.6+0.4*sin(2*PI*t/{7 + i * 3}))" for i, f in enumerate(chord))
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{tones}':d={150 + n * 25}",
             "-af", "lowpass=f=900,aecho=0.6:0.5:900:0.3,afade=t=in:d=6", "-metadata", f"title={title}",
             "-metadata", "artist=Potting Shed", "-metadata", "album=Night Watering", "-metadata", f"track={n}", str(out)],
            check=True,
        )
        with out.open("rb") as f:
            r = http.post("/v1/portal/library/upload", files={"file": (out.name, f, "audio/mpeg")}, data={"collection": "Night Watering"})
        r.raise_for_status()


def listen() -> None:
    """Narrate three articles, then queue them with the music."""
    items = {i["title"]: i for i in call("GET", "/v1/portal/library?limit=200")["items"]}
    for title in desk["narrate"]:
        item = next(i for t, i in items.items() if t.lower().startswith(title.lower()))
        if item.get("audio_path"):
            continue
        call("POST", f"/v1/portal/library/{item['id']}/narrate", {})
        while (state := call("GET", f"/v1/portal/library/{item['id']}"))["narration_status"] not in ("done", "failed"):
            time.sleep(3)
        print(f"  {title}: {state['narration_status']}", flush=True)
    items = call("GET", "/v1/portal/library?limit=200")["items"]
    ids = [i["id"] for i in items if i.get("audio_path")]
    if not call("GET", "/v1/portal/library/playlists")["playlists"]:
        call("POST", "/v1/portal/library/playlists", {"name": "Train home", "color": "neon", "item_ids": ids})
    call("POST", "/v1/portal/player/queue", {"op": "replace", "item_ids": ids})


def voice() -> None:
    dev = next(d for d in call("GET", "/v1/devices")["devices"] if d["kind"] == "phone")
    if any((c.get("tags") or [""])[0] == "voice" for c in call("GET", "/v1/portal/chats")["chats"]):
        return
    conv = call("POST", "/v1/pawn/voice/session", {"device_id": dev["device_id"], "lang": "en"})["conversation"]
    for line in desk["voice"]:
        http.post("/v1/pawn/voice", json={"conversation": conv, "message": line, "access": "full", "lang": "en", "device_id": dev["device_id"]}).raise_for_status()


def prep() -> None:
    day = at(0, "09:00").date().isoformat()
    for e in call("GET", f"/v1/planner/day?date={day}")["events"]:
        if e["title"] == desk["prep"]:
            call("POST", f"/v1/planner/events/{e['id']}/prep")


def board() -> None:
    """A question board with everything the meetings said about the topic."""
    b = desk["board"]
    mine = [x["name"] for x in call("GET", "/v1/portal/boards")["boards"] if x["title"] == b["title"]]
    if mine and len(call("GET", f"/v1/portal/boards/{mine[0]}/shifts?limit=20")["shifts"]) > 1:
        return
    items = call("GET", "/v1/items?limit=300")["items"]
    words = [w.lower() for w in b["words"]]
    nodes = [f"item:{i['id']}" for i in items if any(w in (i.get("text") or i.get("summary") or "").lower() for w in words)][:16]
    bid = mine[0] if mine else call("POST", "/v1/portal/boards", {"title": b["title"], "kind": "question", "question": b["question"], "nodes": nodes, "folder_id": folders()["Sprig 2"], "tags": ["launch", "supplier"]})["name"]
    for claim in b["claims"]:
        call("POST", f"/v1/portal/boards/{bid}/claims", {"title": claim})
    call("POST", f"/v1/portal/boards/{bid}/shifts", {})


def annotation() -> None:
    key, quote = "Pawn/Notes/Battery measurements.md", "nothing is published before that"
    if call("GET", f"/v1/portal/annotations?target_ref={key}")["annotations"]:
        return
    call("POST", "/v1/portal/annotations", {
        "target_kind": "file", "target_ref": key, "color": "yellow", "tags": ["launch"],
        "anchor": {"exact": quote, "prefix": "in the middle of January, and ", "suffix": ".", "start": 0, "end": len(quote)},
        "body_md": "Sam knows. “More than a year” is fine for the page.",
    })


def shares() -> None:
    have = {s["kind"] for s in call("GET", "/v1/portal/shares").get("shares", []) if s["state"] == "active"}
    chat = next(c for c in call("GET", "/v1/portal/chats")["chats"] if c["title"].startswith("Kestrel delay"))
    art = next(i for i in call("GET", "/v1/portal/library?limit=200")["items"] if i["title"].startswith("IP code"))
    if "chat" not in have:
        made = call("POST", "/v1/portal/shares", {"kind": "chat", "ref": chat["id"], "ttl": "7d", "password_mode": "custom", "password": "greenhouse-7"})
        (RUNTIME / "state/demo-share.json").write_text(json.dumps(made))
    if "library" not in have:
        call("POST", "/v1/portal/shares", {"kind": "library", "ref": art["id"], "ttl": "30d", "mode": "live"})
    if "session" not in have:
        call("POST", "/v1/portal/shares", {"kind": "session", "ref": "halden-pilot", "ttl": "1d", "anonymize": True, "max_opens": 3})


STEPS: list[Callable[[], Any]] = [
    titles, events, checks, folders, library, reread, web, drops, devices, presence, skills, chats,
    extras, pulse, music, listen, voice, prep, board, annotation, shares,
]


def main() -> int:
    failed = 0
    for step in STEPS:
        if sys.argv[1:] and step.__name__ not in sys.argv[1:]:
            continue
        try:
            step()
            print(f"{step.__name__}: ok", flush=True)
        except Exception as exc:  # noqa: BLE001 - report and go on with the next step
            failed += 1
            print(f"{step.__name__}: FAILED {type(exc).__name__}: {exc}", flush=True)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
