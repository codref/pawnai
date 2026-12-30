"""Zip extraction into the vault (docs/PORTAL.md#zip-archives)."""

from __future__ import annotations

import io
import stat
import zipfile
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from pawn_core.vault import VaultStore, VaultWriteDenied
from pawn_server.core import api_server
from pawn_server.core.vault_unzip import UnzipError, extract
from tests.test_portal_api import AUTH, env  # noqa: F401
from tests.test_vault_store import FakeS3Client


def _zip(files: dict[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    buf.seek(0)
    return buf


@pytest.fixture
def store() -> VaultStore:
    return VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())


def test_extracts_and_strips_matching_top_folder(store: VaultStore) -> None:
    out = extract(store, _zip({"trip/a.md": b"# A", "trip/img/b.png": b"\x89PNG"}), "Pawn/trip")
    assert out["files"] == ["Pawn/trip/a.md", "Pawn/trip/img/b.png"] and not out["skipped"]
    assert store.read_bytes("Pawn/trip/img/b.png") == b"\x89PNG"


def test_unsafe_hidden_and_junk_entries(store: VaultStore) -> None:
    buf = _zip(
        {
            "ok.txt": b"x",
            "../../Pawn/evil.md": b"x",
            "/abs.md": b"x",
            "..\\win.md": b"x",
            "C:/drive.md": b"x",
            ".obsidian/app.json": b"x",
            "__MACOSX/ok.txt": b"x",
        }
    )
    link = zipfile.ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr(link, "/etc/passwd")
    buf.seek(0)
    out = extract(store, buf, "Pawn/x")
    assert out["files"] == ["Pawn/x/ok.txt"]
    assert sorted(s["reason"] for s in out["skipped"]) == [
        "hidden file",
        "symbolic link",
        "unsafe path",
        "unsafe path",
        "unsafe path",
        "unsafe path",
    ]
    assert store.list("", suffix="") == ["Pawn/x/ok.txt"]


def test_limits_and_bad_input(store: VaultStore) -> None:
    with pytest.raises(UnzipError, match="files") as many:
        extract(store, _zip({"a": b"1", "b": b"2"}), "Pawn/x", max_files=1)
    assert many.value.status_code == 413
    with pytest.raises(UnzipError, match="unpacks") as big:
        extract(store, _zip({"a": b"0" * 5000}), "Pawn/x", max_bytes=1000)
    assert big.value.status_code == 413
    with pytest.raises(UnzipError, match="not a valid zip"):
        extract(store, io.BytesIO(b"nope"), "Pawn/x")
    with pytest.raises(UnzipError, match="no files"):
        extract(store, _zip({}), "Pawn/x")
    for folder in ("", "Pawn/../People"):
        with pytest.raises(UnzipError):
            extract(store, _zip({"a": b"1"}), folder)
    with pytest.raises(VaultWriteDenied):
        extract(store, _zip({"a": b"1"}), "People")
    assert store.list("", suffix="") == []


def test_password_protected(store: VaultStore) -> None:
    raw = bytearray(_zip({"a": b"1"}).getvalue())
    raw[raw.index(b"PK\x01\x02") + 8] |= 1  # the "encrypted" flag in the directory
    with pytest.raises(UnzipError, match="password"):
        extract(store, io.BytesIO(bytes(raw)), "Pawn/x")


def test_damaged_and_guarded_entries_are_reported(store: VaultStore) -> None:
    out = extract(store, _zip({"Self.md": b"mine", "ok.md": b"x"}), "Pawn")
    assert out["files"] == ["Pawn/ok.md"] and out["skipped"][0]["name"] == "Pawn/Self.md"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("bad.txt", b"PAYLOAD")
        z.writestr("good.txt", b"fine")
    raw = buf.getvalue().replace(b"PAYLOAD", b"pAYLOAD")
    out = extract(store, io.BytesIO(raw), "Pawn/d")
    assert out["files"] == ["Pawn/d/good.txt"]
    assert out["skipped"] == [{"name": "Pawn/d/bad.txt", "reason": "damaged"}]


def test_routes(env: SimpleNamespace) -> None:  # noqa: F811
    data = _zip({"n.md": b"# N", "sub/p.bin": b"\x00"}).getvalue()
    with TestClient(api_server.create_app(env.cfg)) as client:

        def upload(route: str) -> dict:
            resp = client.post(
                f"/v1/portal/files/{route}",
                headers=AUTH,
                files={"file": ("my notes.zip", data, "application/zip")},
            )
            assert resp.status_code == 201, resp.text
            return resp.json()

        assert upload("upload-unzip")["folder"] == "Pawn/Scratch/my_notes"
        assert upload("upload-unzip")["folder"] == "Pawn/Scratch/my_notes-2"
        assert not env.store.exists("Pawn/Scratch/my_notes.zip")

        key = upload("upload")["key"]

        def unzip(**body: object) -> object:
            return client.post("/v1/portal/files/unzip", headers=AUTH, json={"key": key, **body})

        assert unzip().status_code == 409
        assert unzip(overwrite=True).status_code == 201
        done = unzip(folder="Pawn/Other")
        assert done.json()["files"] == ["Pawn/Other/n.md", "Pawn/Other/sub/p.bin"]
        assert unzip(folder="Research/kit").status_code == 201
        assert env.store.exists("Research/kit/sub/p.bin")
        assert unzip(folder=".obsidian/x").status_code == 403
        assert env.store.exists(key)
