"""Pawn Reader (docs/READER.md): pairing, token scope, sync, offline edits, ink."""

from __future__ import annotations

import io
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from PIL import Image

from pawn_agent.utils.db import Device, DeviceCommand, LibraryItem, PhoneEvent
from pawn_core.database import Base, _get_session
from pawn_server.core import api_server, device_commands, library, reader_sync
from pawn_server.core.portal_models import AnnotationInk, PortalAnnotation
from tests.test_library import AUTH, _read
from tests.test_library import env as library_env  # noqa: F401 — fixture

INK = {"w": 200, "h": 80, "strokes": [[5, 5, 0.4, 60, 30, 0.6, 90, 10, 0.5], [100, 40, 0.5]]}
QUOTE = "post-quantum key exchange"


@pytest.fixture
def env(library_env: SimpleNamespace) -> SimpleNamespace:  # noqa: F811
    engine = sa.create_engine(library_env.cfg.db_dsn)
    with engine.begin() as conn:
        conn.execute(
            sa.text("CREATE TABLE knowledge_chunks (id TEXT PRIMARY KEY, source_ref TEXT)")
        )
    Base.metadata.create_all(
        engine, tables=[Device.__table__, PhoneEvent.__table__, DeviceCommand.__table__]
    )
    engine.dispose()
    reader_sync.pairing.__init__()  # codes live in the process
    item, _ = library.save(library_env.cfg, _read())
    return SimpleNamespace(cfg=library_env.cfg, dsn=library_env.cfg.db_dsn, item=item)


@pytest.fixture
def client(env: SimpleNamespace) -> Any:
    with TestClient(api_server.create_app(env.cfg)) as c:
        yield c


def _pair(client: TestClient) -> tuple[str, dict[str, str]]:
    code = client.post("/v1/portal/reader/pair-code", headers=AUTH).json()["code"]
    # Typed by hand: lower case, with a dash.
    res = client.post("/v1/devices/pair", json={"code": f"{code[:4]}-{code[4:]}".lower()})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["kind"] == "reader"
    return (
        f"/v1/devices/{body['device_id']}/reader",
        {"Authorization": f"Bearer {body['device_token']}"},
    )


def _put(env: SimpleNamespace, **over: Any) -> dict[str, Any]:
    return {
        "op": "annotation.put",
        "id": str(uuid.uuid4()),
        "item_id": env.item["id"],
        "anchor": {"exact": QUOTE, "prefix": "move to ", "suffix": ".", "start": 32, "end": 57},
        "body_md": "",
        "base_body": "",
        **over,
    }


def _send(client: TestClient, base: str, auth: dict, *ops: dict) -> list[dict[str, Any]]:
    res = client.post(f"{base}/changes", json={"changes": list(ops)}, headers=auth)
    assert res.status_code == 200, res.text
    return res.json()["results"]


def test_pairing_code_works_once(client: TestClient) -> None:
    assert client.post("/v1/portal/reader/pair-code").status_code == 401
    code = client.post("/v1/portal/reader/pair-code", headers=AUTH).json()["code"]
    assert client.post("/v1/devices/pair", json={"code": "WRONG234"}).status_code == 401
    assert client.post("/v1/devices/pair", json={"code": code}).status_code == 200
    assert client.post("/v1/devices/pair", json={"code": code}).status_code == 401


def test_too_many_misses_void_open_codes() -> None:
    codes = reader_sync.PairingCodes()
    code = codes.issue()
    for _ in range(10):
        assert not codes.redeem("nope")
    assert not codes.redeem(code)


def test_reader_token_opens_reader_routes_only(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    device = base.split("/")[3]
    assert client.get(f"{base}/manifest", headers=auth).status_code == 200
    refused = {
        ("get", f"/v1/devices/{device}"),
        ("delete", f"/v1/devices/{device}"),
        ("post", f"/v1/devices/{device}/events"),
        ("get", f"/v1/devices/{device}/commands/pending"),
        ("get", f"/v1/devices/{device}/media/library"),
        ("get", "/v1/portal/library"),
        ("get", "/v1/portal/chats"),
        ("get", "/v1/devices"),
        ("post", "/v1/portal/reader/pair-code"),
    }
    for method, path in refused:
        assert client.request(method, path, headers=auth).status_code == 401, path
    drop = client.post(
        "/v1/assistants/drops", json={"text": "x", "device_id": device}, headers=auth
    )
    assert drop.status_code == 401
    # ... and an assistant's token does not open them.
    phone = client.post("/v1/devices/register", json={"name": "P"}, headers=AUTH).json()
    res = client.get(
        f"/v1/devices/{phone['device_id']}/reader/manifest",
        headers={"Authorization": f"Bearer {phone['device_token']}"},
    )
    assert res.status_code == 401


def test_a_reader_is_not_an_assistant(client: TestClient, env: SimpleNamespace) -> None:
    _pair(client)
    with pytest.raises(device_commands.CommandError):
        device_commands.resolve_device(env.dsn)
    phone = client.post("/v1/devices/register", json={"name": "P"}, headers=AUTH).json()
    assert device_commands.resolve_device(env.dsn).id == phone["device_id"]


def test_revoked_reader_is_out(client: TestClient) -> None:
    base, auth = _pair(client)
    device = base.split("/")[3]
    assert client.delete(f"/v1/devices/{device}", headers=AUTH).status_code == 200
    assert client.get(f"{base}/manifest", headers=auth).status_code == 401


def test_manifest_items_and_article(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    man = client.get(f"{base}/manifest", headers=auth).json()
    assert list(man["items"]) == [env.item["id"]]
    [item] = client.post(f"{base}/items", json={"ids": list(man["items"])}, headers=auth).json()[
        "items"
    ]
    assert item["rev"] == man["items"][item["id"]] and item["title"] == "PQC now"
    assert "note_path" not in item and "origin" not in item
    art = client.get(f"{base}/items/{item['id']}", headers=auth).json()
    assert art["markdown"].startswith("The agency urges")
    # A change on the server shows as a new rev.
    library.patch(env.cfg, item["id"], {"status": "read"})
    again = client.get(f"{base}/manifest", headers=auth).json()
    assert again["items"][item["id"]] != man["items"][item["id"]]


def test_missing_things_are_gone_not_404(client: TestClient) -> None:
    # The IP guard would ban the reader after repeated 404s.
    base, auth = _pair(client)
    assert client.get(f"{base}/items/nope", headers=auth).status_code == 410
    assert client.get(f"{base}/items/nope/audio", headers=auth).status_code == 410
    assert client.post(f"{base}/items/nope/narrate", headers=auth).status_code == 410


def test_put_is_repeatable_and_shows_in_the_portal(
    client: TestClient, env: SimpleNamespace
) -> None:
    base, auth = _pair(client)
    op = _put(env, body_md="worth a #talk", color="yellow")
    [first] = _send(client, base, auth, op)
    [again] = _send(client, base, auth, op)
    assert first["ok"] and again["annotation"]["body_md"] == "worth a #talk"
    shown = client.get(
        "/v1/portal/annotations",
        params={"target_kind": "web", "target_ref": env.item["url"]},
        headers=AUTH,
    ).json()["annotations"]
    assert [a["id"] for a in shown] == [op["id"]]
    assert shown[0]["anchor"]["exact"] == QUOTE and shown[0]["tags"] == ["talk"]
    man = client.get(f"{base}/manifest", headers=auth).json()
    assert man["annotations"] == {op["id"]: again["annotation"]["rev"]}


def test_text_changed_on_both_sides_is_kept(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    op = _put(env, body_md="first")
    _send(client, base, auth, op)
    client.patch(f"/v1/portal/annotations/{op['id']}", json={"body_md": "portal"}, headers=AUTH)
    edit = {**op, "body_md": "reader", "base_body": "first"}
    [res] = _send(client, base, auth, edit)
    assert res["annotation"]["body_md"] == "portal\n\n---\n\nreader"
    [res] = _send(client, base, auth, edit)  # the answer was lost: sent again
    assert res["annotation"]["body_md"] == "portal\n\n---\n\nreader"


def test_merge_body() -> None:
    assert reader_sync.merge_body("a", "a", "b") == "b"
    assert reader_sync.merge_body("p", "a", "a") == "p"
    assert reader_sync.merge_body("a", "a", "") == ""
    assert reader_sync.merge_body("", "", "x") == "x"


def test_delete_keeps_a_note_edited_elsewhere(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    op = _put(env, body_md="mine", strokes=INK)
    _send(client, base, auth, op)
    client.patch(f"/v1/portal/annotations/{op['id']}", json={"body_md": "longer"}, headers=AUTH)
    drop = {"op": "annotation.delete", "id": op["id"], "base_body": "mine"}
    assert _send(client, base, auth, drop)[0]["deleted"] is False
    assert _send(client, base, auth, {**drop, "base_body": "longer"})[0]["deleted"] is True
    assert _send(client, base, auth, drop)[0]["deleted"] is True  # repeat
    with _get_session(env.dsn) as db:
        assert db.query(AnnotationInk).count() == 0


def test_portal_delete_forgets_the_ink(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    op = _put(env, strokes=INK)
    _send(client, base, auth, op)
    png = client.get(f"/v1/portal/annotations/{op['id']}/ink", headers=AUTH)
    assert png.status_code == 200 and png.content.startswith(b"\x89PNG")
    client.delete(f"/v1/portal/annotations/{op['id']}", headers=AUTH)
    with _get_session(env.dsn) as db:
        assert db.query(AnnotationInk).count() == 0


def test_a_bad_change_fails_alone(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    results = _send(
        client,
        base,
        auth,
        _put(env, id="nope"),
        _put(env, item_id="gone"),
        _put(env, strokes={"w": 10, "h": 10, "strokes": [[1, 2]]}),
        _put(env, strokes={"w": 10, "h": 10, "strokes": [[1, "x", 2]]}),
        {"op": "item.status", "item_id": "gone", "status": "read"},
        {"op": "bogus"},
        {"op": "item.status", "item_id": env.item["id"], "status": "read"},
    )
    assert [r["ok"] for r in results] == [False] * 6 + [True]
    assert [r.get("code") for r in results[:6]] == [422, 410, 422, 422, 410, 422]
    assert library.get_item(env.dsn, env.item["id"])["status"] == "read"


def test_only_web_annotations_can_be_touched(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    other = client.post(
        "/v1/portal/annotations",
        json={"target_kind": "file", "target_ref": "Goals.md", "body_md": "private"},
        headers=AUTH,
    ).json()["id"]
    got = client.post(f"{base}/annotations", json={"ids": [other]}, headers=auth).json()
    assert got["annotations"] == []
    results = _send(
        client, base, auth, _put(env, id=other), {"op": "annotation.delete", "id": other}
    )
    assert [r["code"] for r in results] == [409, 409]
    with _get_session(env.dsn) as db:
        assert db.get(PortalAnnotation, other).body_md == "private"


def test_reading_position_newest_wins(client: TestClient, env: SimpleNamespace) -> None:
    base, auth = _pair(client)
    pos = {"op": "item.read_pos", "item_id": env.item["id"], "total": 100}
    _send(
        client,
        base,
        auth,
        {**pos, "offset": 50, "at": "2026-12-30T10:00:00Z"},
        {**pos, "offset": 10, "at": "2026-12-29T10:00:00Z"},
    )
    with _get_session(env.dsn) as db:
        assert db.get(LibraryItem, env.item["id"]).origin["read_pos"]["offset"] == 50


def test_image_must_be_in_the_article(
    client: TestClient, env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_server.core.sources import fetch

    src = "https://cdn.example/a.png"
    item, _ = library.save(
        env.cfg, _read("https://blog.example/pic", markdown=f"Text ![a pic]({src}) more")
    )
    buf = io.BytesIO()
    Image.new("RGBA", (3000, 1000), (255, 0, 0, 0)).save(buf, "PNG")
    asked: list[str] = []

    def get(url: str, cfg: Any, **kw: Any) -> Any:
        asked.append(url)
        return fetch.Response(url=url, status=200, headers={}, body=buf.getvalue())

    monkeypatch.setattr(fetch, "get", get)
    base, auth = _pair(client)
    path = f"{base}/items/{item['id']}/image"
    res = client.get(path, params={"src": "http://192.168.1.1/admin"}, headers=auth)
    assert res.status_code == 422 and asked == []
    res = client.get(path, params={"src": src, "width": 1000}, headers=auth)
    assert res.status_code == 200
    with Image.open(io.BytesIO(res.content)) as img:
        assert (img.format, img.mode, img.width) == ("JPEG", "L", 1000)
        assert img.getpixel((5, 5)) > 250  # transparent is paper, not black
