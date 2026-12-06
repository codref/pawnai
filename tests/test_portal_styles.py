"""Portal appearance (/v1/portal/styles): entry icons/headers and tag colours."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_core.database import Base, _get_session
from pawn_server.core import api_server, boards, portal_styles
from pawn_server.core.portal_models import PORTAL_TABLES
from tests.test_portal_api import AUTH, _chat, env  # noqa: F401  (fixture)


def _styles(client: TestClient) -> dict:
    resp = client.get("/v1/portal/styles", headers=AUTH)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_entry_and_tag_round_trip(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        empty = _styles(client)
        assert empty["entries"] == {} and empty["tags"] == {}
        assert "synthwave" in empty["palette"]["gradients"]

        body = {
            "kind": "chat",
            "ref": "c1",
            "icon": "rocket_launch",
            "icon_tint": "hot",
            "header": {"type": "gradient", "gradient": "synthwave"},
        }
        resp = client.put("/v1/portal/styles/entry", headers=AUTH, json=body)
        assert resp.status_code == 200, resp.text
        resp = client.put(
            "/v1/portal/styles/tag", headers=AUTH, json={"tag": "#work/", "color": "neon"}
        )
        assert resp.json() == {"tag": "work", "color": "neon"}

        got = _styles(client)
        assert got["entries"]["chat:c1"] == {
            "icon": "rocket_launch",
            "icon_tint": "hot",
            "header": {"type": "gradient", "gradient": "synthwave"},
        }
        assert got["tags"] == {"work": "neon"}

        # Clearing every field removes the row; null colour removes the tag.
        client.put(
            "/v1/portal/styles/entry",
            headers=AUTH,
            json={"kind": "chat", "ref": "c1", "header": {"type": "none"}},
        )
        client.put("/v1/portal/styles/tag", headers=AUTH, json={"tag": "work", "color": None})
        got = _styles(client)
        assert got["entries"] == {} and got["tags"] == {}


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "chat", "ref": "c", "icon_tint": "#ff0000"},
        {"kind": "chat", "ref": "c", "icon": "<svg>"},
        {"kind": "chat", "ref": "c", "header": {"type": "solid", "swatch": "pink"}},
        {"kind": "chat", "ref": "c", "header": {"type": "gradient", "gradient": "rainbow"}},
        {"kind": "nope", "ref": "c", "icon": "star"},
    ],
)
def test_rejects_values_outside_palette(env: SimpleNamespace, body: dict) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.put("/v1/portal/styles/entry", headers=AUTH, json=body)
        assert resp.status_code == 422
        bad_tag = client.put(
            "/v1/portal/styles/tag", headers=AUTH, json={"tag": "x", "color": "magenta"}
        )
        assert bad_tag.status_code == 422


def test_tag_rename_moves_colours(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        _chat(client, title="a", tags=["work/acme"])
        for tag, color in (("work", "neon"), ("work/acme", "hot"), ("job", "volt")):
            client.put("/v1/portal/styles/tag", headers=AUTH, json={"tag": tag, "color": color})
        # "job" already has a colour: it wins over the moved "work" one.
        resp = client.post(
            "/v1/portal/tags/rename", headers=AUTH, json={"from": "work", "to": "job"}
        )
        assert resp.status_code == 200, resp.text
        assert _styles(client)["tags"] == {"job": "volt", "job/acme": "hot"}


def test_deletes_and_moves_carry_styles(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        chat = _chat(client, title="styled")
        folder = client.post("/v1/portal/folders", headers=AUTH, json={"name": "F"}).json()
        star = {"icon": "star"}
        for kind, ref in (
            ("chat", chat["id"]),
            ("folder", folder["id"]),
            ("file", "Pawn/Analyses/s1.md"),
        ):
            client.put(
                "/v1/portal/styles/entry", headers=AUTH, json={"kind": kind, "ref": ref, **star}
            )

        client.post(
            "/v1/portal/files/move",
            headers=AUTH,
            json={"src": "Pawn/Analyses/s1.md", "dst": "Pawn/Analyses/s2.md"},
        )
        entries = _styles(client)["entries"]
        assert "file:Pawn/Analyses/s1.md" not in entries
        assert entries["file:Pawn/Analyses/s2.md"] == {**star, "icon_tint": None, "header": None}

        client.delete(f"/v1/portal/chats/{chat['id']}", headers=AUTH)
        client.delete(f"/v1/portal/folders/{folder['id']}", headers=AUTH)
        client.delete("/v1/portal/files?key=Pawn/Analyses/s2.md", headers=AUTH)
        assert _styles(client)["entries"] == {}


def test_board_delete_drops_style(tmp_path: Path) -> None:
    dsn = f"sqlite:///{tmp_path / 'b.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=PORTAL_TABLES)
    cfg = SimpleNamespace(db_dsn=dsn, emergence=SimpleNamespace(enabled=False))
    b = boards.create_board(cfg, title="Acme", kind="manual")
    with _get_session(dsn) as db:
        portal_styles.set_entry_style(
            db, "board", b["name"], icon="hub", icon_tint=None, header=None
        )
    boards.delete_board(dsn, b["name"])
    with _get_session(dsn) as db:
        assert portal_styles.all_styles(db)["entries"] == {}
