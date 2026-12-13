"""Browser companion notes: /v1/web/* (portal annotations with target web)."""

from __future__ import annotations

import base64
from types import SimpleNamespace

from fastapi.testclient import TestClient

from pawn_server.core import api_server, web_notes
from tests.test_portal_api import AUTH, env  # noqa: F401 — shared fixture

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()


def _note(client: TestClient, **body) -> dict:
    resp = client.post("/v1/web/notes", headers=AUTH, json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_tags_in_body() -> None:
    assert web_notes.tags_in("see #Pricing and #work/acme, not a#b or url#frag") == [
        "pricing",
        "work/acme",
    ]


def test_note_round_trip_on_canonical_url(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert client.get("/v1/web/notes").status_code == 401
        note = _note(
            client,
            url="https://Example.com/post/?utm_source=x#section",
            title="A post",
            anchor={
                "exact": "the quote",
                "prefix": "before ",
                "suffix": " after",
                "start": 7,
                "end": 16,
            },
            body_md="worth a look #research",
            color="green",
        )
        assert note["url"] == "https://example.com/post"
        assert note["quote"] == "the quote"
        assert note["page_title"] == "A post"
        assert note["tags"] == ["research"]
        assert note["color"] == "green"

        page = client.get(
            "/v1/web/page", headers=AUTH, params={"url": "https://example.com/post?utm_medium=y"}
        ).json()
        assert [n["id"] for n in page["notes"]] == [note["id"]]
        assert page["library"] is None

        # The portal sees the same row as an annotation on target web.
        anns = client.get(
            "/v1/portal/annotations", headers=AUTH, params={"target_kind": "web"}
        ).json()["annotations"]
        assert [a["id"] for a in anns] == [note["id"]]

        patched = client.patch(
            f"/v1/web/notes/{note['id']}", headers=AUTH, json={"body_md": "changed #later"}
        ).json()
        assert patched["body_md"] == "changed #later"
        assert patched["tags"] == ["research", "later"]

        recent = client.get("/v1/web/notes", headers=AUTH, params={"q": "changed"}).json()
        assert [n["id"] for n in recent["notes"]] == [note["id"]]
        assert client.get("/v1/web/notes", headers=AUTH, params={"q": "nope"}).json()["notes"] == []

        assert client.delete(f"/v1/web/notes/{note['id']}", headers=AUTH).status_code == 204
        assert client.delete(f"/v1/web/notes/{note['id']}", headers=AUTH).status_code == 404


def test_note_needs_content_and_http_url(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.post("/v1/web/notes", headers=AUTH, json={"url": "https://e.com/"})
        assert resp.status_code == 422
        resp = client.post(
            "/v1/web/notes", headers=AUTH, json={"url": "chrome://settings", "body_md": "x"}
        )
        assert resp.status_code == 422


def test_image_clip_is_stored_and_embedded(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        note = _note(
            client,
            url="https://e.com/chart",
            image={"data_base64": f"data:image/png;base64,{PNG}", "media_type": "image/png"},
            body_md="the chart",
        )
    first = note["body_md"].splitlines()[0]
    assert first.startswith("![[Pawn/Captures/assets/web-") and first.endswith(".png]]")
    key = first[3:-2]
    assert env.store.read_bytes(key).startswith(b"\x89PNG")
    assert note["anchor"] is None
