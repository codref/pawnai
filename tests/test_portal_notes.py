"""Portal notes: metadata stamp, latest edits, faster saves, encrypted notes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_core.vault import VaultStore, VaultWriteDenied, parse_frontmatter
from pawn_server.core import api_server, file_index, note_meta, share_docs
from pawn_server.core.portal_models import PortalAnnotation, PortalFileIndex
from tests.test_portal_api import AUTH, env  # noqa: F401
from tests.test_vault_store import FakeS3Client

NOW = datetime(2026, 12, 24, 15, 30)
OLD = datetime(2026, 1, 2, 3, 4, 5)
ENVELOPE = json.dumps(
    {"enc": "pawn-note", "v": 1, "kdf": "PBKDF2-SHA256", "iter": 600000}
    | {"salt": "c2FsdA==", "iv": "aXY=", "ct": "Y3Q="}
)


class CountingClient(FakeS3Client):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def get_object(self, **kw):  # noqa: ANN003, ANN201
        self.calls.append("get")
        return super().get_object(**kw)

    def head_object(self, **kw):  # noqa: ANN003, ANN201
        self.calls.append("head")
        return super().head_object(**kw)

    def put_object(self, **kw):  # noqa: ANN003, ANN201
        self.calls.append("put")
        return super().put_object(**kw)


# ── stamp ────────────────────────────────────────────────────────────────────


def test_stamp_new_note_keeps_body_exactly() -> None:
    body = '# Hello: "world"\n\n  text \n\n\n'
    out = note_meta.stamp("Pawn/Scratch/a.md", body, now=NOW)
    assert out.content == out.front + body and out.head == ""
    meta, _ = parse_frontmatter(out.content)
    assert meta["title"] == 'Hello: "world"' and meta["source"] == "portal" and meta["id"]
    assert note_meta.split_head(out.content) == (out.front, body)


def test_stamp_preserves_user_fields_and_identity() -> None:
    text = "---\n# mine\ntags:\n  - a\n  - b\nid: keep\ncreated: 2020-01-01\n---\nBody\n"
    out = note_meta.stamp("Pawn/x.md", text, now=NOW, created=OLD)
    assert "# mine\ntags:\n  - a\n  - b\nid: keep\ncreated: 2020-01-01\n" in out.front
    meta, _ = parse_frontmatter(out.content)
    assert meta["title"] == "x" and meta["tags"] == ["a", "b"]
    again = note_meta.stamp("Pawn/x.md", out.content, now=NOW, created=OLD)
    assert again.content == out.content


def test_stamp_created_from_file_date() -> None:
    out = note_meta.stamp("Pawn/x.md", "hi", now=NOW, created=OLD)
    assert "created: 2026-01-02T03:04:05Z" in out.front
    assert "updated: 2026-12-24T15:30:00Z" in out.front


def test_title_follows_heading_until_user_sets_it() -> None:
    first = note_meta.stamp("Pawn/x.md", "# One\n", now=NOW)
    body = "# Two\n"
    follow = note_meta.stamp("Pawn/x.md", first.front + body, now=NOW, last_auto_title="One")
    assert follow.title == "Two"
    mine = first.front.replace('"One"', "My title")
    kept = note_meta.stamp("Pawn/x.md", mine + body, now=NOW, last_auto_title="One")
    assert kept.title == "My title" and "title: My title\n" in kept.front


@pytest.mark.parametrize(
    "text",
    ["---\npawn: transcript\n---\nx", "---\na: [1\n---\nx", "---\n{a: 1}\n---\nx"],
)
def test_stamp_leaves_managed_or_odd_frontmatter_alone(text: str) -> None:
    assert note_meta.stamp("Pawn/x.md", text, now=NOW).content == text


def test_stamp_skips_listed_keys() -> None:
    assert note_meta.stamp("Goals.md", "x", now=NOW, skip=("Goals.md",)).content == "x"


# ── vault store ──────────────────────────────────────────────────────────────


def test_repeat_save_is_one_put() -> None:
    client = CountingClient()
    store = VaultStore(bucket="b", agent_root="Pawn", client=client)
    store.write("Pawn/Scratch/a.md", "1")
    client.calls.clear()
    store.write("Pawn/Scratch/a.md", "2")
    assert client.calls == ["put"]


def test_encrypted_key_only_takes_envelopes() -> None:
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    key = "Pawn/Scratch/a.md.enc"
    store.write(key, ENVELOPE)
    for bad in ("plain", "{}", ENVELOPE[:-1] + ', "text": "leak"}'):
        with pytest.raises(VaultWriteDenied):
            store.write(key, bad)
    with pytest.raises(VaultWriteDenied):
        store.append(key, "more")
    with pytest.raises(VaultWriteDenied):
        store.write_bytes(key, b"plain")
    with pytest.raises(VaultWriteDenied):
        store.move(key, "Pawn/Scratch/a.md")
    assert store.read(key) == ENVELOPE
    assert key not in store.list("Pawn")
    store.move(key, "Pawn/Scratch/b.md.enc")
    assert store.read("Pawn/Scratch/b.md.enc") == ENVELOPE


# ── routes ───────────────────────────────────────────────────────────────────


def _put(client: TestClient, key: str, content: str, etag: str = ""):  # noqa: ANN202
    return client.put(
        "/v1/portal/files/content",
        headers=AUTH,
        json={"key": key, "content": content, "etag": etag},
    )


def test_save_returns_front_and_records_edit(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        first = _put(client, "Pawn/Scratch/a.md", "# One\n").json()
        assert first["head"] == "" and 'title: "One"' in first["front"]
        second = _put(client, "Pawn/Scratch/a.md", first["front"] + "# Two\n", first["etag"])
        assert second.status_code == 200 and second.json()["head"] == first["front"]
        assert env.store.read("Pawn/Scratch/a.md") == second.json()["front"] + "# Two\n"
        _put(client, "Pawn/Scratch/b.md", "b")

        url = "/v1/portal/files/recent-edits"
        rows = client.get(url, headers=AUTH).json()["files"]
        assert [(r["key"], r["title"]) for r in rows] == [
            ("Pawn/Scratch/b.md", "b"),
            ("Pawn/Scratch/a.md", "Two"),
        ]
        client.post(
            "/v1/portal/files/move",
            headers=AUTH,
            json={"src": "Pawn/Scratch/b.md", "dst": "Pawn/Scratch/c.md"},
        )
        client.delete("/v1/portal/files?key=Pawn/Scratch/a.md", headers=AUTH)
        rows = client.get(url, headers=AUTH).json()["files"]
        assert [(r["key"], r["title"]) for r in rows] == [("Pawn/Scratch/c.md", "c")]


def test_concurrent_saves_let_one_win(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        etag = _put(client, "Pawn/Scratch/a.md", "v0").json()["etag"]
        with ThreadPoolExecutor(4) as pool:
            codes = list(
                pool.map(
                    lambda i: _put(client, "Pawn/Scratch/a.md", f"v{i}", etag).status_code,
                    range(1, 5),
                )
            )
        # The fake S3 reuses etags by object count, so only "no 5xx" and "at
        # least one winner" are certain here.
        assert 200 in codes and set(codes) <= {200, 409}


def test_encrypted_note_routes(env: SimpleNamespace) -> None:  # noqa: F811
    key = "Pawn/Scratch/Locked.md.enc"
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert _put(client, key, "plain text").status_code == 403
        assert _put(client, key, ENVELOPE).status_code == 200
        doc = client.get(f"/v1/portal/files/content?key={key}", headers=AUTH).json()
        assert doc["encrypted"] is True and doc["content"] == ENVELOPE and doc["writable"]
        tags = client.put("/v1/portal/files/tags", headers=AUTH, json={"key": key, "tags": ["x"]})
        assert tags.status_code == 422
        ann = client.post(
            "/v1/portal/annotations",
            headers=AUTH,
            json={"target_kind": "file", "target_ref": key, "body_md": "x"},
        )
        assert ann.status_code == 422
        rows = client.get("/v1/portal/files/recent-edits", headers=AUTH).json()["files"]
        assert rows[0]["encrypted"] and rows[0]["title"] == "Locked"
    with pytest.raises(share_docs.NotShareable):
        share_docs.build_file(env.cfg, key, {})


def test_encrypted_notes_are_never_indexed(env: SimpleNamespace) -> None:  # noqa: F811
    key = "Pawn/Scratch/Locked.md.enc"
    env.store.write(key, ENVELOPE)
    file_index.reconcile(env.cfg, env.store)
    file_index.index_keys(env.cfg, [key], env.store)
    engine = sa.create_engine(env.cfg.db_dsn)
    with sa.orm.Session(engine) as db:
        assert db.get(PortalFileIndex, key) is None
    engine.dispose()


def test_purge_forgets_annotations(  # noqa: F811
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    dropped: list[str] = []
    monkeypatch.setattr(
        "pawn_core.knowledge_index.delete_source", lambda dsn, ref: dropped.append(ref)
    )
    key = "Pawn/Scratch/a.md"
    with TestClient(api_server.create_app(env.cfg)) as client:
        _put(client, key, "secret")
        client.post(
            "/v1/portal/annotations",
            headers=AUTH,
            json={"target_kind": "file", "target_ref": key, "anchor": {"exact": "secret"}},
        )
        gone = client.delete(f"/v1/portal/files?key={key}&purge=true", headers=AUTH)
        assert gone.status_code == 200 and dropped == [key]
    engine = sa.create_engine(env.cfg.db_dsn)
    with sa.orm.Session(engine) as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(PortalAnnotation)) == 0
        assert db.get(PortalFileIndex, key) is None
    engine.dispose()


def test_crypto_parameters_are_set_once(env: SimpleNamespace) -> None:  # noqa: F811
    body = {"kdf": "PBKDF2-SHA256", "iter": 600000, "salt": "a" * 24, "check": ENVELOPE}
    url = "/v1/portal/files/crypto"
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert client.get(url, headers=AUTH).json() == {"configured": False}
        weak = client.put(url, headers=AUTH, json={**body, "iter": 10})
        assert weak.status_code == 422
        assert client.put(url, headers=AUTH, json=body).status_code == 201
        assert client.put(url, headers=AUTH, json=body).status_code == 409
        got = client.get(url, headers=AUTH).json()
        assert got == {"configured": True, **body}
