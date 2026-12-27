"""Playlists, the shared play queue and cover art (docs/LIBRARY.md#player)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_agent.tools.cli import media as media_cli
from pawn_agent.tools.cli import playlists as playlists_cli
from pawn_server.core import api_server, library, media, player, playlists
from tests.test_library import AUTH
from tests.test_library import env as library_env  # noqa: F401  (fixture)
from tests.test_media import TRACK, _pending, _probe
from tests.test_media import env  # noqa: F401  (fixture)


def _track(env: SimpleNamespace, title: str, **tags: Any) -> dict[str, Any]:
    item, _ = library.add_audio_item(
        env.cfg, TRACK + title.encode(), f"{title}.mp3", probe=_probe(200.0, title=title, **tags)
    )
    return item


def _names(found: dict[str, Any]) -> list[str]:
    return [e["item"]["title"] for e in found["entries"]]


def _queued(state: dict[str, Any]) -> list[str]:
    return [e["title"] for e in state["entries"]]


# ── playlists ────────────────────────────────────────────────────────────────


def test_playlists_order_repeats_and_two_lists(env: SimpleNamespace) -> None:
    a, b, c = (_track(env, n) for n in "abc")
    focus = playlists.create(env.cfg, "Focus", item_ids=[a["id"], b["id"], a["id"]])
    night = playlists.create(env.cfg, "Night drive", item_ids=[b["id"], a["id"]])
    assert _names(focus) == ["a", "b", "a"] and _names(night) == ["b", "a"]
    with pytest.raises(library.LibraryError, match="already"):
        playlists.create(env.cfg, "focus")

    top = playlists.add(env.cfg, focus["id"], [c["id"]], after="")
    assert _names(top) == ["c", "a", "b", "a"]
    last = top["entries"][-1]["entry_id"]
    moved = playlists.move(env.cfg, focus["id"], last, after=top["entries"][0]["entry_id"])
    assert _names(moved) == ["c", "a", "a", "b"]
    less = playlists.remove(env.cfg, focus["id"], [moved["entries"][1]["entry_id"]])
    assert _names(less) == ["c", "a", "b"] and less["seconds"] == 600.0

    assert playlists.match(env.cfg, "night")["id"] == night["id"]
    assert playlists.match(env.cfg, "night", fuzzy=False) is None
    playlists.delete(env.cfg, night["id"])
    assert library.get_item(env.cfg.db_dsn, a["id"])  # items stay
    assert [p["name"] for p in playlists.list_playlists(env.cfg)] == ["Focus"]


def test_merge_and_delete_keep_playlists_clean(env: SimpleNamespace) -> None:
    a, b, c = (_track(env, n) for n in "abc")
    found = playlists.create(env.cfg, "Mix", item_ids=[a["id"], b["id"], c["id"]])
    library.merge(env.cfg, a["id"], [a["id"], b["id"]])
    assert _names(playlists.get(env.cfg, found["id"])) == ["a", "a", "c"]
    library.delete(env.cfg, [c["id"]], confirm=True)
    assert _names(playlists.get(env.cfg, found["id"])) == ["a", "a"]


def test_resolve_finds_playlists_by_every_phrase(env: SimpleNamespace) -> None:
    a, b = _track(env, "a"), _track(env, "b")
    playlists.create(env.cfg, "Relax", item_ids=[b["id"], a["id"]])
    for target in ({"playlist": "relax"}, {"collection": "relax"}, "relax"):
        got = media.resolve(env.cfg, target, narrate=False)
        assert [q["title"] for q in got["queue"]] == ["b", "a"], target
    # a collection with exactly that name still wins over the playlist
    c = _track(env, "c")
    library.patch(env.cfg, c["id"], {"collection": "Relax"})
    got = media.resolve(env.cfg, {"collection": "relax"}, narrate=False)
    assert [q["title"] for q in got["queue"]] == ["c"]
    assert media.library_items(env.cfg, playlist="Relax")["total"] == 2
    assert media.library_overview(env.cfg)["playlists"][0]["count"] == 2


# ── the shared queue ─────────────────────────────────────────────────────────


def test_queue_edits_refuse_a_stale_rev(env: SimpleNamespace) -> None:
    a, b, c = (_track(env, n) for n in "abc")
    first = player.edit(env.cfg, "replace", item_ids=[a["id"], b["id"]], play=True, by="x")
    assert _queued(first) == ["a", "b"] and first["state"] == "playing" and first["index"] == 0
    nxt = player.edit(env.cfg, "next", item_ids=[c["id"]], rev=first["rev"], by="x")
    assert _queued(nxt) == ["a", "c", "b"]
    with pytest.raises(player.PlayerError) as err:
        player.edit(env.cfg, "add", item_ids=[c["id"]], rev=first["rev"], by="y")
    assert err.value.status_code == 409
    moved = player.edit(
        env.cfg, "move", key=nxt["entries"][2]["key"], before=nxt["entries"][0]["key"]
    )
    assert _queued(moved) == ["b", "a", "c"] and moved["index"] == 1
    gone = player.edit(env.cfg, "remove", keys=[moved["current_key"]])
    assert _queued(gone) == ["b", "c"] and gone["entries"][gone["index"]]["title"] == "c"
    library.delete(env.cfg, [c["id"]], confirm=True)
    assert _queued(player.state(env.cfg)) == ["b"]


def test_shuffle_keeps_the_current_track_and_restores(env: SimpleNamespace) -> None:
    ids = [_track(env, n)["id"] for n in "abcdef"]
    player.edit(env.cfg, "replace", item_ids=ids, index=1)
    mixed = player.edit(env.cfg, "shuffle", value="on")
    assert _queued(mixed)[:2] == ["a", "b"] and sorted(_queued(mixed)) == list("abcdef")
    back = player.edit(env.cfg, "shuffle", value="off")
    assert _queued(back) == list("abcdef") and back["index"] == 1


def test_shuffling_a_new_queue_starts_with_the_chosen_track(env: SimpleNamespace) -> None:
    ids = [_track(env, n)["id"] for n in "abcdef"]
    player.edit(env.cfg, "shuffle", value="on")
    st = player.edit(env.cfg, "replace", item_ids=ids, index=3)
    assert _queued(st)[0] == "d" and st["index"] == 0 and sorted(_queued(st)) == list("abcdef")
    back = player.edit(env.cfg, "shuffle", value="off")
    assert _queued(back) == list("abcdef") and back["index"] == 3


def test_takeover_and_reports(env: SimpleNamespace) -> None:
    a, b = _track(env, "a"), _track(env, "b")
    st = player.edit(env.cfg, "replace", item_ids=[a["id"], b["id"]], play=True, by="one")
    key = st["current_key"]
    player.claim(env.cfg, "one", "Laptop")
    assert player.report(env.cfg, "one", key=key, position_s=42.0, playing=True)["accepted"]
    taken = player.claim(env.cfg, "two", "Phone")
    assert taken["holder"] == {"id": "two", "name": "Phone"} and taken["position_s"] == 42.0
    assert taken["rev"] == st["rev"]  # reports and claims are not queue edits
    assert not player.report(env.cfg, "one", key=key, position_s=9.0, playing=True)["accepted"]
    assert player.state(env.cfg)["position_s"] == 42.0


def test_a_device_continues_the_queue_and_reports_move_it(env: SimpleNamespace) -> None:
    a, b, c = (_track(env, n) for n in "abc")
    st = player.edit(env.cfg, "replace", item_ids=[a["id"], b["id"], c["id"]], index=1, by="web")
    player.claim(env.cfg, "web", "Laptop")
    player.report(env.cfg, "web", key=st["current_key"], position_s=61.0, playing=True)

    got = media.resolve(env.cfg, {}, device_id=env.device_id)
    assert [q["title"] for q in got["queue"]] == ["b", "c"]
    assert got["queue"][0]["start_s"] == 61.0 and "start_s" not in got["queue"][1]

    media.record_progress(
        env.cfg, env.device_id, item_id=b["id"], position_s=70.0, state="playing"
    )
    held = player.state(env.cfg)
    assert held["holder"]["id"] == f"device:{env.device_id}" and held["position_s"] == 70.0
    media.record_progress(env.cfg, env.device_id, item_id=c["id"], position_s=3.0, state="playing")
    assert player.state(env.cfg)["index"] == 2

    _pending(env)
    player.control(env.cfg, "pause", by="web")  # a portal drives the assistant
    player.control(env.cfg, "play", by="web")
    player.control(env.cfg, "jump", key=held["entries"][1]["key"], by="web")
    sent = _pending(env)
    assert [(s["tool"], s["args"].get("op", s["args"].get("mode"))) for s in sent] == [
        ("media_control", "pause"),
        ("media_control", "resume"),
        ("media_play", "replace"),
    ]
    assert [q["title"] for q in sent[-1]["args"]["queue"]] == ["b", "c"]

    _pending(env)
    player.edit(env.cfg, "clear", by="web")  # clearing silences it too
    assert [s["args"]["op"] for s in _pending(env)] == ["pause"]
    player.edit(env.cfg, "replace", item_ids=[a["id"], b["id"], c["id"]], by="web")
    media.resolve(env.cfg, {}, device_id=env.device_id)
    media.record_progress(env.cfg, env.device_id, item_id=a["id"], position_s=1.0, state="playing")

    _pending(env)
    player.claim(env.cfg, "web", "Laptop")  # "Play here" stops the assistant
    sent = _pending(env)
    assert [(s["tool"], s["args"]["op"]) for s in sent] == [("media_control", "pause")]


def test_what_a_device_is_asked_to_play_becomes_the_queue(env: SimpleNamespace) -> None:
    a, b = _track(env, "a"), _track(env, "b")
    playlists.create(env.cfg, "Relax", item_ids=[a["id"], b["id"]])
    media.resolve(env.cfg, {"playlist": "relax"}, device_id=env.device_id)
    assert _queued(player.state(env.cfg)) == ["a", "b"]
    media.record_progress(env.cfg, env.device_id, item_id=a["id"], position_s=1.0, state="playing")
    assert player.state(env.cfg)["holder"]["id"] == f"device:{env.device_id}"


# ── API and covers ───────────────────────────────────────────────────────────


@pytest.fixture
def client(env: SimpleNamespace):
    with TestClient(api_server.create_app(env.cfg)) as made:
        yield made


def test_api_playlists_and_player(env: SimpleNamespace, client: TestClient) -> None:
    a, b = _track(env, "a"), _track(env, "b")
    base = "/v1/portal/library/playlists"
    made = client.post(base, json={"name": "Mix", "item_ids": [a["id"]]}, headers=AUTH).json()
    more = client.post(f"{base}/{made['id']}/entries", json={"item_ids": [b["id"]]}, headers=AUTH)
    assert [e["item"]["title"] for e in more.json()["entries"]] == ["a", "b"]
    assert client.get(base, headers=AUTH).json()["playlists"][0]["count"] == 2

    edited = client.post(
        "/v1/portal/player/queue",
        json={"op": "replace", "item_ids": [a["id"], b["id"]], "play": True, "client_id": "w"},
        headers=AUTH,
    ).json()
    assert _queued(edited) == ["a", "b"]
    stale = client.post(
        "/v1/portal/player/queue", json={"op": "clear", "rev": 0}, headers=AUTH
    )
    assert stale.status_code == 409
    stream = client.get(
        "/v1/portal/player/stream?client_id=w&name=Laptop&max_seconds=0.1", headers=AUTH
    )
    assert "event: state" in stream.text
    assert player.active_portal(env.cfg) == {"id": "w", "name": "Laptop"}


def test_cover_art_is_extracted_and_served(env: SimpleNamespace, client: TestClient, tmp_path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "song.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "sine=duration=1", "-f", "lavfi", "-i",
         "color=red:size=800x800:duration=1", "-map", "0:a", "-map", "1:v", "-frames:v", "1",
         "-c:v", "mjpeg", "-disposition:v", "attached_pic", str(path)],
        check=True,
    )  # fmt: skip
    item, _ = library.add_audio_item(env.cfg, path.read_bytes(), "song.mp3", probe=_probe())
    assert item["cover"]
    url = media.cover_path(env.cfg, item["id"])
    got = client.get(url)
    assert got.status_code == 200 and got.content[:2] == b"\xff\xd8"
    assert client.get(url.replace("sig=", "sig=0")).status_code == 403
    library.delete(env.cfg, [item["id"]], confirm=True)
    assert not env.store.exists(library.cover_key(env.cfg, item["id"]))


# ── the agent ────────────────────────────────────────────────────────────────


def test_agent_tools_reach_playlists_and_the_portal(env: SimpleNamespace) -> None:
    a, b = _track(env, "a"), _track(env, "b")
    ns = argparse.Namespace
    made = playlists_cli.run(env.cfg, ns(cmd="create", name="Focus", items=a["id"], playlist=""))
    assert "Focus" in made
    playlists_cli.run(env.cfg, ns(cmd="add", playlist="focus", items=b["id"], name=""))
    assert "2 tracks" in playlists_cli.run(env.cfg, ns(cmd="list"))

    def play(**over: Any) -> str:
        args: dict[str, Any] = dict(
            id="", playlist="", collection="", query="", latest=False, shelf="", kind="",
            shuffle=False, limit=0, lang="en", append=False, device="", conversation="chat:1",
        )  # fmt: skip
        return media_cli.play(env.cfg, ns(**{**args, **over}))

    # no portal open: the assistant gets it
    assert "on Laptop" in play(playlist="focus")
    _pending(env)
    player.touch(env.cfg, "tab1", "Firefox")
    assert "in the portal (Firefox)" in play(playlist="focus", device="portal")
    st = player.state(env.cfg)
    assert st["holder"]["id"] == "tab1" and st["state"] == "playing" and st["changed_by"] == "agent"
    ctl = ns(op="pause", seconds="", device="", conversation="chat:1")
    assert "portal" in media_cli.control(env.cfg, ctl)
    assert player.state(env.cfg)["state"] == "paused"
    seen = media_cli.now(env.cfg, ns(device="", conversation="chat:1"))
    assert "Firefox: paused" in seen and "Next: b" in seen
    # a voice chat still means the assistant it is in
    assert "on Laptop" in play(playlist="focus", conversation=f"voice:{env.device_id}:x")
