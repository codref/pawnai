"""Folders, user write scope, uploads and document reading across the vault."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from pawn_agent.tools import notes_impl
from pawn_core.database import _get_session
from pawn_core.doc_text import NoText, document_text
from pawn_core.vault import (
    VaultConflict,
    VaultError,
    VaultStore,
    VaultWriteDenied,
    user_writes,
)
from pawn_server.core import api_server, file_index
from pawn_server.core.chat_context import NoteRef, resolve_notes
from pawn_server.core.portal_models import PortalAnnotation, PortalFileIndex, PortalFileTags
from tests.test_portal_api import AUTH, env  # noqa: F401
from tests.test_vault_store import FakeS3Client


def _pdf(*pages: str) -> bytes:
    """A minimal PDF with one line of text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    for text in pages:
        n = len(objs) + 1
        kids.append(f"{n} 0 R")
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n + 1} 0 R /Resources"
            " << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs[1] = f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(kids)}] >>"
    out = io.BytesIO(b"%PDF-1.4\n")
    out.seek(0, 2)
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{body}\nendobj\n".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    out.write("".join(f"{o:010d} 00000 n \n" for o in offsets).encode())
    out.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    )
    return out.getvalue()


@pytest.fixture(params=["", "vaults/main"])
def store(request: pytest.FixtureRequest) -> VaultStore:
    return VaultStore(bucket="b", prefix=request.param, agent_root="Pawn", client=FakeS3Client())


def test_user_scope_opens_the_vault_but_not_the_closed_parts(store: VaultStore) -> None:
    with pytest.raises(VaultWriteDenied):
        store.write_bytes("Research/a.pdf", b"x")
    with user_writes():
        store.write_bytes("Research/a.pdf", b"x")
        store.write("Research/n.md", "mine")
        store.move("Research/a.pdf", "Library/a.pdf")
        for closed in (".obsidian/app.json", "Pawn/Self.md", "Pawn/Self/x.md"):
            with pytest.raises(VaultWriteDenied):
                store.write_bytes(closed, b"x")
            with pytest.raises(VaultWriteDenied):
                store.delete(closed)
    for denied in (
        lambda: store.write("Research/n.md", "agent"),
        lambda: store.delete("Research/n.md"),
        lambda: store.move("Research/n.md", "Pawn/n.md"),
        lambda: store.make_folder("Research/new"),
        lambda: store.move_folder("Research", "Pawn/Research"),
        lambda: store.delete_folder("Research", recursive=True),
    ):
        with pytest.raises(VaultWriteDenied):
            denied()
    assert store.read("Research/n.md") == "mine"


def test_folder_lifecycle(store: VaultStore) -> None:
    with user_writes():
        assert store.make_folder("/Research/Papers/") == "Research/Papers"
        with pytest.raises(VaultConflict):
            store.make_folder("Research/Papers")
        assert store.list_tree()[1] == ["Research", "Research/Papers"]
        store.write_bytes("Research/Papers/a.pdf", b"A")
        store.write("ResearchOther/keep.md", "k")

        moved = store.move_folder("Research", "Work/Research")
        assert [m[:2] for m in moved] == [("Research/Papers/a.pdf", "Work/Research/Papers/a.pdf")]
        assert store.read_bytes("Work/Research/Papers/a.pdf") == b"A"
        assert store.exists("ResearchOther/keep.md")
        with pytest.raises(VaultWriteDenied):
            store.move_folder("Work", "Work/Research/x")
        with pytest.raises(VaultConflict):
            store.move_folder("Work", "ResearchOther")

        with pytest.raises(VaultConflict, match="1 file"):
            store.delete_folder("Work")
        assert store.delete_folder("Work", recursive=True) == ["Work/Research/Papers/a.pdf"]
        assert store.list_tree() == (store.list_meta("ResearchOther"), ["ResearchOther"])
        # A marker deleted with its folder is written again.
        store.make_folder("Work")
        assert "Work" in store.list_tree()[1]
        for bad in ("", "Pawn", "pawn", ".obsidian", "a/../b", "Pawn/Self"):
            with pytest.raises(VaultWriteDenied):
                store.delete_folder(bad, recursive=True)


def test_failed_folder_move_changes_nothing(
    store: VaultStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    with user_writes():
        for name in ("a", "b", "c"):
            store.write_bytes(f"Src/{name}.bin", b"x")
        before = set(store._client.objects)
        real = store._client.copy_object

        def flaky(**kw: object) -> dict:
            if str(kw["Key"]).endswith("b.bin"):
                raise ClientError({"Error": {"Code": "SlowDown", "Message": "no"}}, "CopyObject")
            return real(**kw)

        monkeypatch.setattr(store._client, "copy_object", flaky)
        with pytest.raises(VaultError, match="nothing was changed"):
            store.move_folder("Src", "Dst")
        assert set(store._client.objects) == before


def test_folder_routes_carry_what_pawn_knows(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:

        def call(method: str, route: str, **kw: object) -> object:
            return client.request(method, f"/v1/portal/files{route}", headers=AUTH, **kw)

        # Chat folders use the same word: both APIs must keep working.
        chat_folder = client.post("/v1/portal/folders", headers=AUTH, json={"name": "Work"})
        assert chat_folder.status_code in (200, 201), chat_folder.text

        assert call("POST", "/folders", json={"path": "Research/Empty"}).status_code == 201
        assert call("POST", "/folders", json={"path": "Research/Empty"}).status_code == 409
        assert call("POST", "/folders", json={"path": ".hidden"}).status_code == 422
        listing = call("GET", "?prefix=Research").json()
        assert [(f["name"], f["count"]) for f in listing["folders"]] == [("Empty", 0)]

        def upload(path: str, data: bytes, **form: str) -> object:
            return call(
                "POST",
                "/upload",
                files={"file": ("x", data, "application/octet-stream")},
                data={"folder": "Research", "path": path, **form},
            )

        assert upload("Set/My Paper.pdf", b"%PDF").json()["key"] == "Research/Set/My Paper.pdf"
        assert upload("Set/My Paper.pdf", b"new", overwrite="false").status_code == 409
        assert upload("../out.pdf", b"x").status_code == 422
        root = call(
            "POST", "/upload", files={"file": ("top.txt", b"x", "text/plain")}, data={"folder": "/"}
        )
        assert root.json()["key"] == "top.txt"

        key, new = "Research/Set/My Paper.pdf", "Papers/2026/Set/My Paper.pdf"
        call("PUT", "/tags", json={"key": key, "tags": ["ml"]})
        ann = client.post(
            "/v1/portal/annotations",
            headers=AUTH,
            json={"target_kind": "file", "target_ref": key, "body_md": "read this"},
        ).json()
        with _get_session(env.cfg.db_dsn) as db:
            db.merge(PortalFileIndex(key=key, content="costly caption", etag="e"))
        moved = call("POST", "/folders/move", json={"src": "Research", "dst": "Papers/2026"}).json()
        assert [f["key"] for f in moved["files"]] == [new]
        with _get_session(env.cfg.db_dsn) as db:
            assert db.get(PortalFileTags, new).tags == ["ml"]
            assert db.get(PortalFileTags, key) is None
            assert db.get(PortalAnnotation, ann["id"]).target_ref == new
        folders = call("GET", "/folders").json()["folders"]
        assert "Papers/2026/Empty" in folders and "Research" not in folders
        assert not any(f.startswith(".") for f in folders)

        assert call("DELETE", "/folders?path=Papers").status_code == 409
        gone = call("DELETE", "/folders?path=Papers&recursive=true").json()
        assert gone["files"] == [new]
        assert call("DELETE", "/folders?path=Pawn&recursive=true").status_code == 403
        assert env.store.exists("Pawn/Analyses/s1.md")


def test_document_text_and_pages() -> None:
    data = _pdf("alpha one", "beta two", "gamma three")
    assert "--- page 2 of 3 ---\nbeta two" in document_text("a.pdf", data)
    part = document_text("a.pdf", data, first=2, last=2)
    assert "beta" in part and "alpha" not in part and "gamma" not in part
    assert "continue with --pages 2-" in document_text("a.pdf", data, max_chars=3)
    for key, blob in (("a.zip", b"x"), ("scan.pdf", _pdf(""))):
        with pytest.raises(NoText):
            document_text(key, blob)


def test_agent_reads_and_finds_documents_anywhere(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(notes_impl, "vault_store_from_config", lambda _c: env.store)
    with user_writes():
        env.store.write_bytes("Research/q.pdf", _pdf("quokka habitat", "second page"))
        env.store.write_bytes("Research/pic.png", b"x")
    read = notes_impl.note_read_impl
    assert "quokka habitat" in read(env.cfg, "Research/q.pdf")
    assert "quokka" not in read(env.cfg, "Research/q.pdf", pages="2-")
    assert read(env.cfg, "Research/q.pdf", pages="x").startswith("Error")
    assert read(env.cfg, "Research/none.pdf").startswith("Error: file not found")

    search = notes_impl.note_search_impl
    assert search(env.cfg, folder="Research") == "- Research/q.pdf\n"
    assert "People/Ada.md" in search(env.cfg, folder="/")
    assert ".obsidian" not in search(env.cfg, folder="/")
    file_index.reconcile(env.cfg, env.store)
    assert "Research/q.pdf" in search(env.cfg, query="quokka")
    assert search(env.cfg, query="quokka", folder="People").startswith("(no files")

    async def context() -> list[NoteRef]:
        return await resolve_notes(env.store, [NoteRef("Research/q.pdf"), NoteRef("People/Ada")])

    pdf, note = asyncio.run(context())
    assert "quokka habitat" in pdf.content and note.content == "Ada bio"
