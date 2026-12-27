"""A device that follows the shared queue (docs/LIBRARY.md#devices-that-follow-the-queue)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils.db import LibraryItem
from pawn_server.core import api_server, library, media, player, playlists
from tests.test_library import env as library_env  # noqa: F401  (fixture)
from tests.test_media import _narrated, _pending
from tests.test_media import env  # noqa: F401  (fixture)
from tests.test_playlists import _queued, _track


@pytest.fixture
def phone(env: SimpleNamespace):  # noqa: F811
    """Calls ``/v1/devices/{id}/…`` with the device's own token."""
    with TestClient(api_server.create_app(env.cfg)) as client:
        auth = {"Authorization": f"Bearer {env.device_token}"}

        def call(method: str, path: str, **kwargs: Any) -> Any:
            return client.request(
                method, f"/v1/devices/{env.device_id}{path}", headers=auth, **kwargs
            )

        call.client = client  # type: ignore[attr-defined]
        yield call


def _follow(env: SimpleNamespace) -> str:  # noqa: F811
    me = f"device:{env.device_id}"
    player.touch(env.cfg, me, "Phone")
    return me


def test_a_following_device_gets_no_commands(env: SimpleNamespace) -> None:  # noqa: F811
    a, b = _track(env, "a"), _track(env, "b")
    st = player.edit(env.cfg, "replace", item_ids=[a["id"]], play=True, by="web")
    me = _follow(env)
    player.claim(env.cfg, me, "Phone")
    player.control(env.cfg, "pause", by="web")
    player.control(env.cfg, "play", by="web")
    player.control(env.cfg, "jump", key=st["current_key"], by="web")
    player.edit(env.cfg, "add", item_ids=[b["id"]], by="web")
    player.claim(env.cfg, "web", "Laptop")
    assert _pending(env) == []

    player.leave(env.cfg, me)  # the stream closed: commands again
    player.claim(env.cfg, me, "Phone")
    player.control(env.cfg, "pause", by="web")
    assert [s["args"]["op"] for s in _pending(env)] == ["pause"]


def test_a_following_device_is_not_a_portal(env: SimpleNamespace) -> None:  # noqa: F811
    _follow(env)
    assert player.active_portal(env.cfg) is None
    player.touch(env.cfg, "web", "Laptop")
    assert player.active_portal(env.cfg) == {"id": "web", "name": "Laptop"}


def test_queue_routes_with_the_device_token(env: SimpleNamespace, phone: Any) -> None:  # noqa: F811
    a, b, c = (_track(env, n) for n in "abc")
    player.edit(env.cfg, "replace", item_ids=[c["id"]], play=True, by="web")
    player.claim(env.cfg, "web", "Laptop")
    got = phone(
        "POST",
        "/player/queue",
        json={
            "op": "replace", "item_ids": [a["id"], b["id"]], "index": 1, "play": True,
            "position_s": 33.5, "claim": True,
        },
    ).json()  # fmt: skip
    assert got["holder"] == {"id": f"device:{env.device_id}", "name": "Laptop"}
    assert (got["index"], got["position_s"], got["state"]) == (1, 33.5, "playing")

    stale = phone("POST", "/player/queue", json={"op": "clear", "rev": 0})
    assert stale.status_code == 409
    key = got["entries"][1]["key"]
    assert phone(
        "POST", "/player/report", json={"key": key, "position_s": 40, "playing": True}
    ).json() == {"accepted": True}
    assert phone("GET", "/player").json()["position_s"] == 40.0
    state = media.device_media_state(env.cfg, env.device_id)
    assert state and (state["title"], state["state"]) == ("b", "playing")

    player.claim(env.cfg, "web", "Browser")
    late = phone("POST", "/player/report", json={"key": key, "position_s": 1, "playing": True})
    assert late.json() == {"accepted": False}
    assert phone("POST", "/player/control", json={"op": "pause"}).json()["state"] == "paused"
    assert phone("POST", "/player/claim", json={}).json()["state"] == "playing"
    stream = phone("GET", "/player/stream?max_seconds=0.1")
    assert "event: state" in stream.text

    other = phone.client.get(
        f"/v1/devices/{env.device_id}/player", headers={"Authorization": "Bearer nope"}
    )
    assert other.status_code == 401


def test_resolve_can_leave_the_shared_queue_alone(env: SimpleNamespace, phone: Any) -> None:  # noqa: F811
    a, b = _track(env, "a"), _track(env, "b")
    player.edit(env.cfg, "replace", item_ids=[a["id"]], by="web")
    got = phone("POST", "/media/resolve", json={"target": {"item_id": b["id"]}, "share": False})
    assert [q["title"] for q in got.json()["queue"]] == ["b"]
    signed = phone("POST", "/media/sign", json={"item_ids": [b["id"], "gone"]}).json()["tracks"]
    assert [t["title"] for t in signed] == ["b"] and signed[0]["url"].startswith("/v1/media/")
    assert _queued(player.state(env.cfg)) == ["a"]


def _episode(env: SimpleNamespace, title: str, show: str) -> dict[str, Any]:  # noqa: F811
    item = _track(env, title)
    with library._get_session(env.cfg.db_dsn) as db:
        row = db.get(LibraryItem, item["id"])
        row.site = show
        row.media_meta = {
            **(row.media_meta or {}),
            "podcast": {"guid": title, "chapters": [{"start_s": 0.0, "title": "Intro"}]},
        }
    return library.get_item(env.cfg.db_dsn, item["id"])


def test_groups_and_the_podcasts_shelf(env: SimpleNamespace, phone: Any) -> None:  # noqa: F811
    _track(env, "Two", artist="Miles", album="Blue", track=2)
    _track(env, "One", artist="Miles", album="Blue", track=1)
    _track(env, "Other", artist="Nina", album="Blue", track=1)
    _track(env, "Loose")
    _episode(env, "Episode 1", "The Show")
    _narrated(env, "https://x.example/a", "An article")

    albums = phone("GET", "/media/groups?by=album").json()["groups"]
    assert [(g["name"], g["sub"], g["count"]) for g in albums] == [
        ("Blue", "Miles", 2),
        ("Blue", "Nina", 1),
    ]
    tracks = phone("GET", "/media/items", params={"by": "album", "group": albums[0]["id"]}).json()
    assert [i["title"] for i in tracks["items"]] == ["One", "Two"]
    assert tracks["items"][0]["album"] == "Blue"
    artists = phone("GET", "/media/groups?by=artist").json()["groups"]
    assert [g["name"] for g in artists] == ["Miles", "Nina"]
    shows = phone("GET", "/media/groups?by=show").json()["groups"]
    assert [(g["id"], g["count"]) for g in shows] == [("the show", 1)]
    episode = phone("GET", "/media/items?shelf=podcasts").json()["items"][0]
    assert episode["podcast"] == "The Show" and episode["chapters"][0]["title"] == "Intro"
    by_title = phone("GET", "/media/items?shelf=music&sort=title").json()["items"]
    assert [i["title"] for i in by_title] == ["Loose", "One", "Other", "Two"]
    assert phone("GET", "/media/library").json()["shelves"]["podcasts"]["count"] == 1
    assert phone("GET", "/media/groups?by=mood").status_code == 422
    assert phone("GET", "/media/items?sort=mood").status_code == 422


def test_playlists_and_likes_from_a_device(env: SimpleNamespace, phone: Any) -> None:  # noqa: F811
    a, b = _track(env, "a"), _track(env, "b")
    made = phone("POST", "/media/playlists", json={"name": "Mix", "item_ids": [a["id"]]}).json()
    path = f"/media/playlists/{made['id']}"
    more = phone("POST", f"{path}/entries", json={"item_ids": [b["id"]]}).json()
    assert [(e["title"], e["ready"]) for e in more["entries"]] == [("a", True), ("b", True)]
    first, last = (e["entry_id"] for e in more["entries"])
    moved = phone("PATCH", f"{path}/entries/{last}", json={"after": ""}).json()
    assert [e["title"] for e in moved["entries"]] == ["b", "a"]
    less = phone("POST", f"{path}/entries/remove", json={"entry_ids": [first]}).json()
    assert [e["title"] for e in less["entries"]] == ["b"]
    assert phone("PATCH", path, json={"name": "Mixed"}).json()["name"] == "Mixed"
    assert phone("POST", "/media/playlists", json={"name": "mixed"}).status_code == 409

    assert phone("GET", "/media/liked").json() == {"playlist_id": "", "item_ids": []}
    phone("POST", "/media/liked", json={"item_id": a["id"]})
    phone("POST", "/media/liked", json={"item_id": a["id"]})  # once is enough
    liked = phone("POST", "/media/liked", json={"item_id": b["id"]}).json()
    assert liked["item_ids"] == [b["id"], a["id"]]
    assert playlists.match(env.cfg, "liked", fuzzy=False)["id"] == liked["playlist_id"]
    off = phone("POST", "/media/liked", json={"item_id": a["id"], "liked": False}).json()
    assert off["item_ids"] == [b["id"]]
    listed = phone("GET", "/media/playlists").json()["playlists"]
    assert [(p["name"], p["liked"]) for p in listed] == [("Mixed", False), ("Liked", True)]
    assert phone("DELETE", path).status_code == 200
