"""Library playback on assistants (docs/LIBRARY.md#voice-playback)."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.tools.cli import media as media_cli
from pawn_agent.utils.config import DevicesConfig
from pawn_agent.utils.db import Device, DeviceCommand, LibraryItem
from pawn_server.core import api_server, device_commands, devices, library, media
from tests.test_library import AUTH, _read
from tests.test_library import env as library_env  # noqa: F401  (fixture)

TRACK = b"ID3" + bytes(range(256)) * 40  # 10 kB of "audio"


def _probe(seconds: float = 200.0, **tags: Any):
    def probe(data: bytes, filename: str) -> dict[str, Any]:
        return {"seconds": seconds, **tags}

    return probe


@pytest.fixture
def env(
    library_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:  # noqa: F811
    engine = sa.create_engine(library_env.cfg.db_dsn)
    from pawn_core.database import Base  # noqa: PLC0415

    Base.metadata.create_all(engine, tables=[Device.__table__, DeviceCommand.__table__])
    engine.dispose()
    library_env.cfg.devices = DevicesConfig(command_timeout_s=5)
    reg = devices.register_device(library_env.cfg.db_dsn, "Laptop", kind="desktop")
    devices.update_device(
        library_env.cfg.db_dsn,
        reg["device_id"],
        capabilities=["speak", "media_play", "media_control"],
    )
    library_env.device_id = reg["device_id"]
    library_env.device_token = reg["device_token"]
    return library_env


def _article(env: SimpleNamespace, url: str, title: str, **fields: Any) -> dict[str, Any]:
    item, _ = library.save(env.cfg, _read(url, title=title))
    if fields:
        with library._get_session(env.cfg.db_dsn) as db:
            row = db.get(LibraryItem, item["id"])
            for key, value in fields.items():
                setattr(row, key, value)
    return library.get_item(env.cfg.db_dsn, item["id"])


def _narrated(env: SimpleNamespace, url: str, title: str, seconds: float = 300.0) -> dict:
    item = _article(env, url, title)
    key = library.audio_key(env.cfg, item["id"])
    env.store.write_bytes(key, TRACK, content_type="audio/mpeg")
    return library.set_narration_status(
        env.cfg, item["id"], "done", audio_path=key, audio_seconds=seconds
    )


def _pending(env: SimpleNamespace) -> list[dict[str, Any]]:
    return device_commands.take_pending(env.cfg.db_dsn, env.device_id)


# ── audio items ──────────────────────────────────────────────────────────────


def test_upload_creates_an_audio_item_once(env: SimpleNamespace) -> None:
    item, created = library.add_audio_item(
        env.cfg,
        TRACK,
        "01_blue_in_green.mp3",
        collection="Jazz",
        probe=_probe(
            337.0, title="Blue in Green", artist="Miles Davis", album="Kind of Blue", track=3
        ),
    )
    assert created and item["kind"] == "audio"
    assert item["title"] == "Blue in Green" and item["artist"] == "Miles Davis"
    assert item["audio_path"].startswith("Pawn/Library/media/") and item["audio_seconds"] == 337.0
    assert item["position"] == 3.0 and item["collection"] == "Jazz"
    assert env.store.read_bytes(item["audio_path"]) == TRACK
    again, created2 = library.add_audio_item(env.cfg, TRACK, "copy.mp3", probe=_probe())
    assert not created2 and again["id"] == item["id"]
    note = env.store.read(item["note_path"])
    assert "kind: audio" in note and "Miles Davis" in note
    assert library.list_items(env.cfg, shelf="music")["total"] == 1
    assert library.list_items(env.cfg, shelf="listen")["total"] == 0
    assert library.list_items(env.cfg, q="kind:audio miles")["total"] == 1
    with pytest.raises(library.LibraryError, match="unsupported"):
        library.add_audio_item(env.cfg, TRACK, "notes.txt", probe=_probe())


def test_rename_audio_item_moves_note_and_file(env: SimpleNamespace) -> None:
    item, _ = library.add_audio_item(env.cfg, TRACK, "track01.mp3", probe=_probe())
    assert item["title"] == "track01"
    old_note, old_media = item["note_path"], item["audio_path"]
    got = library.patch(
        env.cfg, item["id"], {"title": "So What", "artist": "Miles Davis", "album": "Kind of Blue"}
    )
    assert got["title"] == "So What" and got["artist"] == "Miles Davis"
    assert got["album"] == "Kind of Blue" and got["author"] == "Miles Davis"
    assert got["note_path"].endswith(" So What.md") and got["note_path"] != old_note
    assert got["audio_path"] == "Pawn/Library/media/Miles Davis - So What.mp3"
    assert not env.store.exists(old_note) and not env.store.exists(old_media)
    assert env.store.read_bytes(got["audio_path"]) == TRACK
    note = env.store.read(got["note_path"])
    assert "# So What" in note and "- Artist: Miles Davis" in note
    assert "Miles Davis - So What.mp3" in note and "track01" not in note.split("---", 2)[2]
    assert "title: So What" in note
    assert library.list_items(env.cfg, q="kind:audio so what")["total"] == 1
    # explicit file name, extension kept; a clash gets a "(2)"
    other, _ = library.add_audio_item(env.cfg, TRACK + b"x", "b.mp3", probe=_probe())
    clash = library.patch(env.cfg, other["id"], {"filename": "Miles Davis - So What.mp3"})
    assert clash["audio_path"] == "Pawn/Library/media/Miles Davis - So What (2).mp3"
    again = library.patch(env.cfg, item["id"], {"filename": "kob 02"})
    assert again["audio_path"] == "Pawn/Library/media/kob 02.mp3"
    assert again["title"] == "So What"
    # resolver finds the renamed track by its new name
    assert item["id"] in [i["id"] for i in media.find_items(env.cfg, "so what")]
    # opt out leaves the files alone
    kept = library.patch(env.cfg, item["id"], {"title": "Freddie", "rename_files": False})
    assert kept["note_path"] == again["note_path"] and kept["audio_path"] == again["audio_path"]


def test_rename_article_moves_note(env: SimpleNamespace) -> None:
    item = _article(env, "https://blog.example/a", "Old name")
    got = library.patch(env.cfg, item["id"], {"title": "New name"})
    assert got["note_path"].endswith(" New name.md")
    assert not env.store.exists(item["note_path"])
    note = env.store.read(got["note_path"])
    assert "# New name" in note and "# Old name" not in note
    same = library.patch(env.cfg, item["id"], {"title": "New name", "status": "read"})
    assert same["note_path"] == got["note_path"]


def test_enrich_skips_audio_items(env: SimpleNamespace) -> None:
    item, _ = library.add_audio_item(env.cfg, TRACK, "song.mp3", probe=_probe())

    def boom(*_a: Any, **_k: Any) -> str:
        raise AssertionError("no model call for audio")

    assert library.enrich(env.cfg, item["id"], complete=boom)["enrich_status"] == "done"


# ── signed URLs and Range ────────────────────────────────────────────────────


def test_signed_media_url_and_ranges(env: SimpleNamespace) -> None:
    item = _narrated(env, "https://a.example/1", "One")
    path = media.media_path(env.cfg, item["id"])
    assert path.startswith(f"/v1/media/{item['id']}?exp=")
    with TestClient(api_server.create_app(env.cfg)) as client:
        full = client.get(path)
        assert full.status_code == 200 and full.content == TRACK
        assert full.headers["accept-ranges"] == "bytes"
        part = client.get(path, headers={"Range": "bytes=10-19"})
        assert part.status_code == 206 and part.content == TRACK[10:20]
        assert part.headers["content-range"] == f"bytes 10-19/{len(TRACK)}"
        tail = client.get(path, headers={"Range": "bytes=-5"})
        assert tail.content == TRACK[-5:]
        bad = client.get(path, headers={"Range": f"bytes={len(TRACK) + 5}-"})
        assert bad.status_code == 416
        assert client.get(path.replace("sig=", "sig=0")).status_code == 403
        assert client.get(f"/v1/media/{item['id']}").status_code == 401
        assert client.get(f"/v1/media/{item['id']}", headers=AUTH).status_code == 200
    assert not media.signature_ok(
        "tok", item["id"], 10, media.media_signature("tok", item["id"], 10)
    )


# ── resolver ─────────────────────────────────────────────────────────────────


def test_resolve_collection_in_track_order(env: SimpleNamespace) -> None:
    for n, name in ((2, "b.mp3"), (1, "a.mp3")):
        library.add_audio_item(
            env.cfg,
            TRACK + name.encode(),
            name,
            collection="Kind of Blue",
            probe=_probe(120.0, title=name, track=n),
        )
    out = media.resolve(env.cfg, {"collection": "kind of blu"}, lang="en")
    assert [q["title"] for q in out["queue"]] == ["a.mp3", "b.mp3"]
    assert out["say"] == "Playing Kind of Blue: 2 tracks, 4 minutes."
    it = media.resolve(env.cfg, {"collection": "Kind of Blue"}, lang="it")
    assert it["say"].startswith("Riproduco Kind of Blue: 2 brani")
    none = media.resolve(env.cfg, {"collection": "opera"})
    assert none["queue"] == [] and "nothing" in none["say"]


def test_resolve_latest_resume_and_narrate_then_play(env: SimpleNamespace) -> None:
    old = _narrated(env, "https://a.example/old", "Old one", seconds=600.0)
    library.record_play(env.cfg, old["id"], position_s=120.0, state="paused")
    fresh = _article(env, "https://a.example/new", "Fresh one")
    out = media.resolve(env.cfg, {"latest": True}, device_id=env.device_id)
    assert out["queue"] == [] and out["pending"] == [{"item_id": fresh["id"], "title": "Fresh one"}]
    assert "narrating it now" in out["say"]
    view = library.get_item(env.cfg.db_dsn, fresh["id"])
    assert view["narration_status"] == "queued"

    played: list[str] = []

    def fake_narrate(cfg: Any, item_id: str) -> dict:
        key = library.audio_key(cfg, item_id)
        env.store.write_bytes(key, TRACK, content_type="audio/mpeg")
        done = library.set_narration_status(
            cfg, item_id, "done", audio_path=key, audio_seconds=90.0
        )
        media.after_narration(cfg, item_id, done)
        played.append(item_id)
        return done

    assert media.narrate_queued(env.cfg, narrate=fake_narrate) == 1
    assert played == [fresh["id"]]
    cmds = _pending(env)
    assert len(cmds) == 1 and cmds[0]["tool"] == "media_play"
    assert cmds[0]["args"]["mode"] == "append"
    assert cmds[0]["args"]["queue"][0]["item_id"] == fresh["id"]
    assert cmds[0]["args"]["say"] == "Narration ready: Fresh one."
    assert media.narrate_queued(env.cfg, narrate=fake_narrate) == 0  # marker cleared

    # Resume: the old article keeps its position.
    t = media.track(env.cfg, library.get_item(env.cfg.db_dsn, old["id"]))
    assert t["start_s"] == 120.0
    single = media.resolve(env.cfg, {"item_id": old["id"]})
    assert single["say"] == "Resuming Old one, 8 minutes left."


def test_bare_play_resumes_the_device(env: SimpleNamespace) -> None:
    item = _narrated(env, "https://a.example/r", "Resume me", seconds=300.0)
    _narrated(env, "https://a.example/s", "Something else")
    media.record_progress(
        env.cfg, env.device_id, item_id=item["id"], position_s=60.0, state="paused"
    )
    out = media.resolve(env.cfg, {}, device_id=env.device_id)
    assert [q["item_id"] for q in out["queue"]] == [item["id"]]
    assert out["queue"][0]["start_s"] == 60.0
    media.record_progress(
        env.cfg, env.device_id, item_id=item["id"], position_s=300.0, state="finished"
    )
    assert library.get_item(env.cfg.db_dsn, item["id"])["status"] == "read"
    listen = media.resolve(env.cfg, {}, device_id=env.device_id)
    assert len(listen["queue"]) == 2  # finished → the Listen queue


# ── device protocol ──────────────────────────────────────────────────────────


def test_media_command_validation() -> None:
    ok = device_commands.validate_args(
        "media_play",
        {"queue": [{"item_id": "a", "url": "/v1/media/a?exp=1&sig=x", "seconds": "12"}]},
    )
    assert ok == {
        "mode": "replace",
        "queue": [
            {"item_id": "a", "url": "/v1/media/a?exp=1&sig=x", "seconds": 12.0, "title": "a"}
        ],
    }
    for bad in (
        {"queue": []},
        {"queue": [{"item_id": "a", "url": "file:///etc/passwd"}]},
        {"queue": [{"url": "/v1/media/a"}]},
        {"mode": "shuffle", "queue": [{"item_id": "a", "url": "/v1/media/a"}]},
    ):
        with pytest.raises(device_commands.CommandError):
            device_commands.validate_args("media_play", bad)
    assert device_commands.validate_args("media_control", {"op": "seek", "seconds": "-15"}) == {
        "op": "seek",
        "seconds": "-15",
    }
    with pytest.raises(device_commands.CommandError):
        device_commands.validate_args("media_control", {"op": "rewind"})
    with pytest.raises(device_commands.CommandError):
        device_commands.validate_args("media_control", {"op": "seek"})


def test_device_resolve_and_progress_routes(env: SimpleNamespace) -> None:
    item = _narrated(env, "https://a.example/d", "Device item")
    dev = {"Authorization": f"Bearer {env.device_token}"}
    with TestClient(api_server.create_app(env.cfg)) as client:
        got = client.post(
            f"/v1/devices/{env.device_id}/media/resolve",
            json={"target": {"item_id": item["id"]}, "lang": "it"},
            headers=dev,
        )
        assert got.status_code == 200, got.text
        body = got.json()
        assert body["say"].startswith("Riproduco Device item")
        assert client.get(body["queue"][0]["url"]).status_code == 200
        bad = client.post(
            f"/v1/devices/{env.device_id}/media/resolve",
            json={"target": {"shelf": "nope"}},
            headers=dev,
        )
        assert bad.status_code == 422
        prog = client.post(
            f"/v1/devices/{env.device_id}/media/progress",
            json={"item_id": item["id"], "position_s": 42.5, "state": "paused"},
            headers=dev,
        )
        assert prog.status_code == 200 and prog.json()["state"] == "paused"
        nope = client.post(
            f"/v1/devices/{env.device_id}/media/progress",
            json={"item_id": item["id"], "state": "paused"},
            headers={"Authorization": "Bearer wrong"},
        )
        assert nope.status_code == 401
    assert library.get_item(env.cfg.db_dsn, item["id"])["play_position_s"] == 42.5
    assert media.now_playing(env.cfg)["state"]["title"] == "Device item"


# ── browsing ─────────────────────────────────────────────────────────────────


def _album(env: SimpleNamespace) -> None:
    for n, name in ((2, "b.mp3"), (1, "a.mp3")):
        library.add_audio_item(
            env.cfg,
            TRACK + name.encode(),
            name,
            collection="Kind of Blue",
            probe=_probe(120.0, title=name, track=n, artist="Miles Davis"),
        )


def test_library_overview_counts_playable_items(env: SimpleNamespace) -> None:
    _album(env)
    library.upsert_collection(env.cfg, "Reading")  # empty: left out
    narrated = _narrated(env, "https://a.example/n", "Narrated", seconds=300.0)
    _article(env, "https://a.example/u", "Unnarrated", collection="Papers")
    _article(env, "https://a.example/x", "Gone", collection="Papers", status="archived")
    library.record_play(env.cfg, narrated["id"], position_s=60.0, state="paused")

    out = media.library_overview(env.cfg)
    cols = {c["name"]: c for c in out["collections"]}
    assert set(cols) == {"Kind of Blue", "Papers"}
    assert cols["Kind of Blue"] == {
        "name": "Kind of Blue",
        "color": "",
        "count": 2,
        "seconds": 240.0,
    }
    assert cols["Papers"]["count"] == 1  # archived left out, unnarrated counted
    assert out["shelves"] == {
        "listen": {"count": 1, "seconds": 300.0},
        "music": {"count": 2, "seconds": 240.0},
        "podcasts": {"count": 0, "seconds": 0},
    }
    assert [r["item_id"] for r in out["resume"]] == [narrated["id"]]
    assert out["resume"][0]["start_s"] == 60.0 and out["resume"][0]["ready"] is True


def test_library_items_pages_in_track_order(env: SimpleNamespace) -> None:
    _album(env)
    paper = _article(env, "https://a.example/p", "Paper", collection="Kind of Blue", position=99.0)

    page = media.library_items(env.cfg, collection="Kind of Blue", limit=2)
    assert page["total"] == 3
    assert [i["title"] for i in page["items"]] == ["a.mp3", "b.mp3"]
    first = page["items"][0]
    assert first["url"].startswith("/v1/media/") and first["ready"] is True
    assert first["artist"] == "Miles Davis" and first["seconds"] == 120.0
    rest = media.library_items(env.cfg, collection="Kind of Blue", offset=2)["items"]
    assert [i["item_id"] for i in rest] == [paper["id"]]
    assert rest[0]["ready"] is False and "url" not in rest[0]

    assert media.library_items(env.cfg, shelf="music")["total"] == 2
    everything = media.library_items(env.cfg)  # audio only
    assert {i["title"] for i in everything["items"]} == {"a.mp3", "b.mp3"}
    assert media.library_items(env.cfg, q="Paper")["items"][0]["item_id"] == paper["id"]
    with pytest.raises(media.MediaError):
        media.library_items(env.cfg, shelf="intake")


def test_device_library_routes(env: SimpleNamespace) -> None:
    _album(env)
    dev = {"Authorization": f"Bearer {env.device_token}"}
    base = f"/v1/devices/{env.device_id}/media"
    with TestClient(api_server.create_app(env.cfg)) as client:
        root = client.get(f"{base}/library", headers=dev)
        assert root.status_code == 200, root.text
        assert set(root.json()) == {"playlists", "collections", "shelves", "resume"}
        assert client.get(f"{base}/library", headers=AUTH).status_code == 200
        wrong = client.get(f"{base}/library", headers={"Authorization": "Bearer no"})
        assert wrong.status_code == 401
        page = client.get(
            f"{base}/items", params={"collection": "Kind of Blue", "limit": 1}, headers=dev
        )
        assert page.status_code == 200, page.text
        body = page.json()
        assert body["total"] == 2 and len(body["items"]) == 1
        assert client.get(body["items"][0]["url"]).status_code == 200
        bad = client.get(f"{base}/items", params={"shelf": "nope"}, headers=dev)
        assert bad.status_code == 422
        assert client.get(f"{base}/items", params={"limit": 0}, headers=dev).status_code == 422


# ── agent tools ──────────────────────────────────────────────────────────────


def test_cli_play_targets_the_voice_device(env: SimpleNamespace) -> None:
    devices.register_device(env.cfg.db_dsn, "Other", kind="desktop")
    item = _narrated(env, "https://a.example/c", "From chat")
    assert media_cli.device_for("", f"voice:{env.device_id}:20261205") == env.device_id
    assert media_cli.device_for("Phone", "voice:x:1") == "Phone"
    assert media_cli.device_for("", "chat:abc") == "auto"
    args = argparse.Namespace(
        id=item["id"],
        collection="",
        query="",
        latest=False,
        shelf="",
        kind="",
        shuffle=False,
        limit=0,
        lang="en",
        append=False,
        device="",
        conversation=f"voice:{env.device_id}:20261205",
    )
    out = media_cli.play(env.cfg, args)
    assert out.startswith("Say: Playing From chat")
    cmds = _pending(env)
    assert [c["tool"] for c in cmds] == ["media_play"]
    found = media_cli.find(env.cfg, argparse.Namespace(**{**vars(args), "id": "", "query": "chat"}))
    assert item["id"] in found
    assert media.control(env.cfg, "pause", device=env.device_id) == "Laptop"
    assert _pending(env)[0]["args"] == {"op": "pause"}
