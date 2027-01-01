"""Downloads and private sessions of the portal's Browser tab (docs/BROWSE.md#downloads)."""

from __future__ import annotations

import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils.config import BrowseConfig, BrowseServerConfig, BrowseTorConfig
from pawn_agent.utils.db import LibraryItem, _get_session
from pawn_server.core import books, file_index, library
from pawn_server.core import link_preview as lp
from pawn_server.core.browser import downloads, live
from pawn_server.core.browser.downloads import DownloadError, Holding, clean_name, sniff
from pawn_server.core.browser.paths import TOR, BrowserPaths
from tests.test_browser_live import TOKEN, FakeCdp, _app, _until, _wait
from tests.test_browser_live import cdp as cdp  # noqa: F401 — fixture
from tests.test_library import env as env  # noqa: F401 — fixture

AUTH = {"Authorization": f"Bearer {TOKEN}"}
ONION = "http://2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion/"


def _epub(title: str = "The Tide Tables", container: str = "") -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr(
            "META-INF/container.xml",
            container
            or '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OPS/book.opf"/></rootfiles></container>',
        )
        z.writestr(
            "OPS/book.opf",
            '<package xmlns="http://www.idpf.org/2007/opf"><metadata '
            'xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f"<dc:title>{title}</dc:title><dc:creator>Mara Quill</dc:creator>"
            "<dc:language>en</dc:language></metadata></package>",
        )
    return out.getvalue()


@pytest.fixture
def cfg(env: SimpleNamespace, tmp_path: Path) -> Any:  # noqa: F811
    env.cfg.browse = BrowseConfig(
        server=BrowseServerConfig(enabled=True, dir=str(tmp_path / "browser")),
        tor=BrowseTorConfig(
            enabled=True, dir=str(tmp_path / "browser-tor"), sites={"library": ONION}
        ),
    )
    env.cfg.store = env.store
    return env.cfg


def _hold(cfg: Any, name: str, data: bytes, profile: str = "server", url: str = "") -> str:
    """A finished download."""
    holding = Holding(cfg, BrowserPaths.from_cfg(cfg, profile))
    guid = str(uuid.uuid4())
    holding.start(guid, url or "https://files.example/x", name)
    holding.file(guid).write_bytes(data)
    holding.finish(guid)
    return guid


# ── names and types ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, name",
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\x\\run.exe", "run.exe"),
        (".bashrc", "bashrc"),
        ("a\x00b\nc.PDF", "abc.pdf"),
        ("invoice\u202efdp.exe", "invoicefdp.exe"),
        ("[[Pawn/Self]].md", "Self.md"),
        ("", "download"),
        ("....", "download"),
        ("x" * 400 + ".epub", "x" * 120 + ".epub"),
    ],
)
def test_names_are_rebuilt(raw: str, name: str) -> None:
    assert clean_name(raw) == name


def test_the_content_decides_the_type(tmp_path: Path) -> None:
    def kind(data: bytes, name: str) -> tuple[str, str, bool]:
        path = tmp_path / "f"
        path.write_bytes(data)
        got = sniff(path, name)
        return got["kind"], got["ext"], bool(got["warning"])

    assert kind(b"%PDF-1.7 x", "paper.bin") == ("book", "pdf", False)
    assert kind(_epub(), "book.zip") == ("book", "epub", False)
    assert kind(b"ID3\x04rest", "song") == ("audio", "mp3", False)
    # Disguised: a program and a web page that call themselves books.
    assert kind(b"MZ\x90\x00", "book.pdf") == ("file", "pdf", True)
    assert kind(b"<html>", "book.epub") == ("file", "epub", True)
    plain = io.BytesIO()
    with zipfile.ZipFile(plain, "w") as z:
        z.writestr("a.txt", "x")
    assert kind(plain.getvalue(), "a.zip") == ("file", "zip", False)


# ── holding folder ────────────────────────────────────────────────────────


def test_unclaimed_files_expire_and_ids_are_checked(cfg: Any) -> None:
    guid = _hold(cfg, "a.pdf", b"%PDF-1.4")
    holding, record = downloads.find(cfg, guid)
    assert record["state"] == "ready" and record["site"] == "files.example"
    assert "/x" not in json.dumps(record)  # the page address is not kept
    assert holding.file(guid).stat().st_mode & 0o111 == 0
    for bad in ("../../x", "a/b", "", "want.json"):
        with pytest.raises(DownloadError):
            holding.file(bad)
    record["created"] = time.time() - 25 * 3600
    holding._write(record)
    assert downloads.list_all(cfg) == []
    assert not holding.file(guid).exists()


def test_a_download_whose_browser_died_is_reported(cfg: Any) -> None:
    holding = Holding(cfg, BrowserPaths.from_cfg(cfg))
    guid = str(uuid.uuid4())
    record = holding.start(guid, "https://x.example/a", "a.pdf")
    meta = json.loads(holding._meta(guid).read_text())
    meta["updated"] = record["updated"] - 600
    holding._meta(guid).write_text(json.dumps(meta))
    [got] = holding.list()
    assert got["state"] == "failed" and "interrupted" in got["error"]


# ── saving ────────────────────────────────────────────────────────────────


def test_book_goes_to_the_library_once(cfg: Any, env: SimpleNamespace) -> None:  # noqa: F811
    data = _epub()
    item, created = downloads.save_to_library(cfg, _hold(cfg, "tide.epub", data, TOR, ONION + "b"))
    assert created and item["kind"] == "book"
    assert (item["title"], item["author"]) == ("The Tide Tables", "Mara Quill")
    assert item["origin"]["via"] == "tor" and ONION + "b" not in json.dumps(item)
    key = item["book"]["file"]
    assert key.startswith("Pawn/Library/books/") and env.store.read_bytes(key) == data
    # Its text stays out of the vault's search index.
    assert file_index.index_keys(cfg, [key], env.store) == 0
    # Same bytes again: the same book, and the held copy is gone.
    again, created = downloads.save_to_library(cfg, _hold(cfg, "copy.epub", data))
    assert not created and again["id"] == item["id"]
    assert downloads.list_all(cfg) == []
    # Deleting the entry deletes the file.
    library.delete(cfg, [item["id"]], confirm=True)
    assert not env.store.exists(key)


def test_a_book_from_the_reader_gets_its_file(cfg: Any) -> None:
    import hashlib

    data = _epub()
    ref = f"book:{hashlib.sha256(data).hexdigest()[:32]}"
    card = {"title": "From the reader", "format": "epub", "parts": [{"title": "One"}]}
    first = books.put_card(cfg, ref, card)
    item, created = downloads.save_to_library(cfg, _hold(cfg, "tide.epub", data))
    assert not created and item["id"] == first["id"] and item["title"] == "From the reader"
    assert item["book"]["file"] and item["book"]["parts"] == 1
    # And the other way round: the reader's card keeps the file.
    assert books.put_card(cfg, ref, card)["book"]["file"] == item["book"]["file"]
    with _get_session(cfg.db_dsn) as db:
        assert db.query(LibraryItem).count() == 1


def test_hostile_book_metadata_costs_nothing(cfg: Any, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    evil = f'<!DOCTYPE c [<!ENTITY x SYSTEM "file://{secret}">]><container>&x;</container>'
    item, _ = downloads.save_to_library(cfg, _hold(cfg, "bad.epub", _epub(container=evil)))
    assert item["title"] == "bad" and "TOPSECRET" not in json.dumps(item)
    item, _ = downloads.save_to_library(cfg, _hold(cfg, "broken.pdf", b"%PDF-1.4 nothing"))
    assert item["title"] == "broken"


def test_vault_folder_never_overwrites(cfg: Any, env: SimpleNamespace) -> None:  # noqa: F811
    one = downloads.save_to_vault(cfg, _hold(cfg, "a.zip", b"one"), folder="Work/In")
    two = downloads.save_to_vault(cfg, _hold(cfg, "a.zip", b"two"), folder="Work/In")
    assert (one["key"], two["key"]) == ("Work/In/a.zip", "Work/In/a-2.zip")
    assert env.store.read_bytes("Work/In/a.zip") == b"one"
    guid = _hold(cfg, "a.zip", b"x")
    for folder in ("../up", ".obsidian/plugins"):
        with pytest.raises(Exception):
            downloads.save_to_vault(cfg, guid, folder=folder)
    with pytest.raises(DownloadError, match="books"):
        downloads.save_to_library(cfg, guid)
    assert downloads.find(cfg, guid)[1]["state"] == "ready"  # still there


def test_chromium_refuses_downloads_by_default(tmp_path: Path) -> None:
    paths = BrowserPaths(tmp_path)
    prefs = paths.profile / "Default" / "Preferences"
    downloads.refuse_by_default(paths)
    assert json.loads(prefs.read_text())["download_restrictions"] == 3
    prefs.write_text(json.dumps({"other": {"a": 1}}))
    downloads.refuse_by_default(paths)
    assert json.loads(prefs.read_text()) == {"other": {"a": 1}, "download_restrictions": 3}
    prefs.write_text("not json")
    downloads.refuse_by_default(paths)  # a damaged file is Chromium's to repair
    assert prefs.read_text() == "not json"

    # Behind Tor WebRTC must not go around the proxy either.
    prefs.write_text(json.dumps({"webrtc": {"udp_port_range": "1-2"}}))
    downloads.refuse_by_default(BrowserPaths(tmp_path, TOR))
    policy = {"udp_port_range": "1-2", "ip_handling_policy": "disable_non_proxied_udp"}
    assert json.loads(prefs.read_text()) == {"webrtc": policy, "download_restrictions": 3}


# ── API ───────────────────────────────────────────────────────────────────


def _ready(cfg: Any, profile: str = TOR) -> BrowserPaths:
    paths = BrowserPaths.from_cfg(cfg, profile)
    for f in (paths.browse_bin, paths.chrome_bin, paths.extension / "manifest.json", paths.tor_bin):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    paths.write_state(paired=True)
    return paths


def test_status_of_the_tor_browser(cfg: Any) -> None:
    client = TestClient(_app(cfg))
    body = client.get("/v1/portal/browser/status?profile=tor", headers=AUTH).json()
    assert body["available"] is False and "--tor" in body["reason"]
    assert body["profiles"] == ["server", "tor"]
    assert body["sites"] == [{"name": "library", "url": ONION}]
    _ready(cfg)
    body = client.get("/v1/portal/browser/status?profile=tor", headers=AUTH).json()
    assert body["available"] and body["tor"]["ready"] is False
    assert client.get("/v1/portal/browser/status?profile=x", headers=AUTH).status_code == 422


def test_download_routes(cfg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_index, "schedule_index", lambda *a, **k: None)
    client = TestClient(_app(cfg))
    base = "/v1/portal/browser/downloads"
    guid = _hold(cfg, "a.epub", _epub())
    assert client.get(base).status_code == 401
    assert client.post(f"{base}/{guid}/library", json={}).status_code == 401
    assert [i["id"] for i in client.get(base, headers=AUTH).json()["items"]] == [guid]
    got = client.post(f"{base}/{guid}/library", json={"title": "Mine"}, headers=AUTH)
    assert got.status_code == 200 and got.json()["item"]["title"] == "Mine"
    assert client.post(f"{base}/{guid}/library", json={}, headers=AUTH).status_code == 404
    guid = _hold(cfg, "a.bin", b"x")
    assert client.post(f"{base}/{guid}/library", json={}, headers=AUTH).status_code == 422
    out = client.post(f"{base}/{guid}/vault", json={"folder": "In"}, headers=AUTH)
    assert out.json()["key"] == "In/a.bin"
    guid = _hold(cfg, "b.bin", b"x")
    assert client.delete(f"{base}/{guid}", headers=AUTH).status_code == 200
    assert client.get(base, headers=AUTH).json()["items"] == []


# ── private viewer ────────────────────────────────────────────────────────


def _connect(cfg: Any, cdp: FakeCdp, query: str = "profile=tor&private=1") -> Any:  # noqa: F811
    paths = _ready(cfg, TOR if "tor" in query else "server")
    live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
    return TestClient(_app(cfg)).websocket_connect(f"/v1/portal/browser/live?{query}")


def test_private_viewer_has_its_own_context(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    with _connect(cfg, cdp) as ws:
        ws.send_json({"type": "auth", "token": TOKEN, "url": ONION})
        state = _until(ws, "status")
        while state["state"] != "live":
            state = _until(ws, "status")
        assert state["private"] and state["scripts"]
        created = cdp.methods("Target.createBrowserContext")
        assert created[0]["params"] == {"disposeOnDetach": True}
        [tab] = cdp.methods("Target.createTarget")
        assert tab["params"] == {"url": ONION, "browserContextId": "C1"}
        # Pawn's own tab (T1, the shared context) is never shown.
        cdp.push("Target.targetInfoChanged", {"targetInfo": cdp.targets["T1"]})
        behaviour = cdp.methods("Browser.setDownloadBehavior")[0]["params"]
        assert behaviour["browserContextId"] == "C1" and behaviour["eventsEnabled"]

        ws.send_json({"type": "new_identity"})
        assert _until(ws, "identity")["circuits"] is False  # no Tor in this test
        gone = cdp.methods("Target.disposeBrowserContext")
        assert gone[0]["params"] == {"browserContextId": "C1"}
        assert cdp.methods("Target.createTarget")[-1]["params"]["browserContextId"] == "C2"
        ws.send_json({"type": "bye"})
        seen = []
        while not seen or seen[-1]["type"] != "ended":
            seen.append(ws.receive_json())
        shown = [t["id"] for m in seen if m["type"] == "tabs" for t in m["tabs"]]
        assert "T1" not in shown
    assert cdp.methods("Target.disposeBrowserContext")[-1]["params"]["browserContextId"] == "C2"


def test_scripts_off_never_lets_a_popup_go(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    with _connect(cfg, cdp) as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        ws.send_json({"type": "scripts", "on": False})
        while _until(ws, "status")["scripts"]:
            pass
        front = cdp.methods("Target.createTarget")[0]
        assert front["params"]["url"] == "about:blank"
        session = cdp.methods("Page.startScreencast")[-1]["sessionId"]

        def held(target: str, context: str, **more: Any) -> None:
            info = {"targetId": target, "type": "page", "browserContextId": context, **more}
            cdp.push(
                "Target.attachedToTarget",
                {"sessionId": f"H-{target}", "targetInfo": info, "waitingForDebugger": True},
            )

        def resumed(target: str) -> bool:
            calls = cdp.methods("Runtime.runIfWaitingForDebugger")
            return any(c.get("sessionId") == f"H-{target}" for c in calls)

        held("PAWN", "default")  # Pawn's own tab: let go, scripts and all
        held("POP", "C1", openerId="T3")
        _wait(
            lambda: any(c["params"]["targetId"] == "POP" for c in cdp.methods("Target.closeTarget"))
        )
        assert resumed("PAWN") and not resumed("POP")
        muted = cdp.methods("Emulation.setScriptExecutionDisabled")
        assert not any(c.get("sessionId") == "H-PAWN" for c in muted)

        # Its address opens in a tab made here: blank first, scripts off, then the page.
        cdp.push("Page.windowOpen", {"url": "https://pop.example/"}, session)
        _wait(lambda: cdp.methods("Page.navigate"))
        nav = cdp.methods("Page.navigate")[-1]
        assert nav["params"]["url"] == "https://pop.example/"
        assert cdp.methods("Target.createTarget")[-1]["params"]["url"] == "about:blank"
        order = [c["method"] for c in cdp.calls if c.get("sessionId") == nav["sessionId"]]
        assert order.index("Emulation.setScriptExecutionDisabled") < order.index("Page.navigate")
        ws.send_json({"type": "mouse", "event": "down", "button": "middle", "modifiers": 2})
        _wait(lambda: cdp.methods("Input.dispatchMouseEvent"))
        sent = cdp.methods("Input.dispatchMouseEvent")[-1]["params"]
        assert (sent["type"], sent["button"], sent["modifiers"]) == ("mouseMoved", "none", 0)
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_shared_viewer_cannot_use_private_tools(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    with _connect(cfg, cdp, "profile=tor") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        ws.send_json({"type": "scripts", "on": False})
        assert "private" in _until(ws, "error")["message"]
        ws.send_json({"type": "new_identity"})
        assert "private" in _until(ws, "error")["message"]
        assert not cdp.methods("Target.setAutoAttach")
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_onion_addresses_only_in_the_tor_browser(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    with _connect(cfg, cdp, "profile=server") as ws:
        ws.send_json({"type": "auth", "token": TOKEN, "url": ONION})
        assert "Tor browser" in _until(ws, "error")["message"]
        _until(ws, "frame")
        ws.send_json({"type": "navigate", "url": ONION})
        assert "Tor browser" in _until(ws, "error")["message"]
        ws.send_json({"type": "bye"})
        _until(ws, "ended")
    assert ONION not in json.dumps(cdp.calls)
    assert "typo" in live.refused("http://" + "a" * 56 + ".onion/", TOR)


def _ends(ws: Any) -> dict[str, Any]:
    """The first downloads message where nothing is running any more."""
    while True:
        items = _until(ws, "downloads", 200)["items"]
        if items and all(i["state"] != "running" for i in items):
            return items[0]


def test_download_is_held_limited_and_only_the_users(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    cfg.browse.downloads.max_mb = 1
    with _connect(cfg, cdp, "profile=server") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        folder = Path(cdp.methods("Browser.setDownloadBehavior")[0]["params"]["downloadPath"])

        def begin(frame: str) -> str:
            guid = str(uuid.uuid4())
            cdp.push(
                "Browser.downloadWillBegin",
                {
                    "guid": guid,
                    "frameId": frame,
                    "url": "https://a.example/f",
                    "suggestedFilename": "f.epub",
                },
            )
            return guid

        def move(guid: str, state: str, received: int) -> None:
            cdp.push(
                "Browser.downloadProgress",
                {"guid": guid, "state": state, "receivedBytes": received, "totalBytes": 0},
            )

        guid = begin("T1")
        assert _until(ws, "downloads")["items"][0]["state"] == "running"
        (folder / guid).write_bytes(_epub())
        move(guid, "completed", 10)
        done = _ends(ws)
        assert (done["state"], done["kind"], done["name"]) == ("ready", "book", "f.epub")
        # Nothing reached the Library without a click.
        assert library.counts(cfg)["shelves"].get("all", 0) == 0
        Holding(cfg, BrowserPaths.from_cfg(cfg)).discard(guid)

        big = begin("T1")
        move(big, "inProgress", 2 * 1024 * 1024)
        assert "limit of 1 MB" in _ends(ws)["error"]
        assert cdp.methods("Browser.cancelDownload")[-1]["params"]["guid"] == big

        # A tab of Pawn's in the background: refused, and nothing is recorded.
        pawns = begin("SOME-OTHER-TAB")
        _wait(lambda: cdp.methods("Browser.cancelDownload")[-1]["params"]["guid"] == pawns)
        assert not (folder / f"{pawns}.json").exists()

        # Leaving in the middle ends it.
        half = begin("T1")
        _wait(lambda: (folder / f"{half}.json").exists())
        ws.send_json({"type": "bye"})
        _until(ws, "ended", 200)
    assert "closed" in Holding(cfg, BrowserPaths.from_cfg(cfg)).get(half)["error"]


def test_a_file_shown_in_the_tab_is_downloaded(cfg: Any, cdp: FakeCdp) -> None:  # noqa: F811
    cdp.mime = "application/pdf"
    cdp.file_headers = [
        {"name": "Content-Type", "value": "application/pdf"},
        {"name": "content-disposition", "value": 'inline; filename="a b.pdf"'},
    ]
    cdp.answers = [
        {"requestId": "frame", "responseStatusCode": 200, "frameId": "an-iframe"},
        {"requestId": "moved", "responseStatusCode": 302},
        {"requestId": "file", "responseStatusCode": 200},
    ]
    with _connect(cfg, cdp, "profile=server") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        ws.send_json({"type": "save_page"})
        _wait(lambda: cdp.methods("Fetch.disable"))
        passed = [c["params"]["requestId"] for c in cdp.methods("Fetch.continueRequest")]
        assert passed == ["frame", "moved"]
        (sent,) = cdp.methods("Fetch.continueResponse")
        assert sent["params"]["requestId"] == "file"
        assert sent["params"]["responseHeaders"] == [
            cdp.file_headers[0],
            {"name": "Content-Disposition", "value": 'attachment; filename="a b.pdf"'},
        ]
        assert not cdp.methods("DOM.getOuterHTML")  # not kept as an article

        # Gone from the site: nothing is stored, and you are told.
        cdp.answers = [{"requestId": "gone", "responseStatusCode": 404}]
        ws.send_json({"type": "save_page"})
        assert "404" in _until(ws, "error")["message"]
        assert len(cdp.methods("Fetch.continueResponse")) == 1

        # Chromium's own error page is not an article.
        cdp.mime, cdp.frame = "text/html", {"unreachableUrl": "https://a.example/"}
        ws.send_json({"type": "save_page"})
        assert "did not open" in _until(ws, "error")["message"]
        assert not cdp.methods("DOM.getOuterHTML")
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_saving_the_page_over_tor_keeps_no_remote_pictures(cfg: Any) -> None:
    html = (
        "<html><head><title>Notes</title>"
        '<link rel="canonical" href="https://victim.example/article">'
        '<meta property="og:image" content="http://t.example/cover.png"></head><body><article>'
        + "<p>"
        + "A long enough paragraph about lighthouses and tides. " * 20
        + '</p><img src="http://t.example/pixel.png" alt="A map [old]"></article></body></html>'
    )
    item, created = live.save_page_html(cfg, ONION + "notes", html, "Notes", TOR)
    assert created and item["origin"] == {"kind": "browser", "via": "tor"}
    assert item["url"].startswith(ONION.rstrip("/")) and item["image"] == ""
    note = cfg.store.read(item["note_path"])
    assert "lighthouses" in note and "t.example" not in note and "victim.example" not in note
    # Link checks run from the server's own address: these are left alone.
    calls: list[str] = []
    library.check_links(cfg, fetch=lambda url, **k: calls.append(url) or {"status": 200})
    assert calls == []


@pytest.mark.parametrize(
    "markdown",
    [
        "![a](http://t.example/p.png)",
        "![a [b]](http://t.example/p.png)",
        "![a](<http://t.example/p (1).png>)",
        "![a][ref]\n\n[ref]: http://t.example/p.png",
        '<img src="http://t.example/p.png">',
        "<IMG\nsrc=http://t.example/p.png>",
    ],
)
def test_no_picture_survives(markdown: str) -> None:
    out = lp.without_remote({"url": "https://x.example/", "markdown": markdown})["markdown"]
    assert "![" not in out and "<" not in out
