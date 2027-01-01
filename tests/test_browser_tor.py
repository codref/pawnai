"""Tor browser (docs/BROWSE.md#tor): addresses, routing, flags, install, no leaks."""

from __future__ import annotations

import io
import json
import socket
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.utils.config import BrowseConfig, DevicesConfig
from pawn_agent.utils.db import Device, DeviceCommand, PhoneEvent
from pawn_core import onion
from pawn_core.database import Base
from pawn_server.core import device_commands, devices
from pawn_server.core import link_preview as lp
from pawn_server.core.browser import commands, live, routing, tor, worker
from pawn_server.core.browser.paths import TOR, BrowserPaths
from pawn_server.core.browser.runtime import BrowserRuntime
from pawn_server.core.device_commands import CommandError, validate_args

GOOD = "2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion"
TYPO = "3" + GOOD[1:]


@pytest.fixture()
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'tor.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(
        engine, tables=[Device.__table__, DeviceCommand.__table__, PhoneEvent.__table__]
    )
    engine.dispose()
    browse = BrowseConfig()
    browse.server.enabled = True
    browse.server.dir = str(tmp_path / "web")
    browse.tor.enabled = True
    browse.tor.dir = str(tmp_path / "tor")
    browse.tor.sites = {"tor project": f"http://{GOOD}/"}
    preview = SimpleNamespace(allow_private=False, timeout_s=5)
    return SimpleNamespace(
        db_dsn=dsn,
        browse=browse,
        devices=DevicesConfig(),
        portal=SimpleNamespace(link_preview=preview),
    )


@pytest.fixture()
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*a: Any, **k: Any) -> Any:
        raise AssertionError(f"touched the network: {a}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(lp, "fetch_preview", refuse)
    monkeypatch.setattr(lp.requests.Session, "request", refuse)


# ── addresses ─────────────────────────────────────────────────────────────


def test_onion_addresses() -> None:
    assert onion.valid_onion(GOOD) and onion.valid_onion("www." + GOOD.upper())
    assert not onion.valid_onion(TYPO)
    assert not onion.valid_onion("expyuzz4wqqyqhjn.onion")  # v2, gone
    assert not onion.valid_onion("example.com")
    assert onion.is_onion_url(f"{GOOD}/a") and not onion.is_onion_url("https://onion.com/x.onion")
    assert onion.with_scheme(f"{GOOD}/a") == f"http://{GOOD}/a"
    assert onion.with_scheme("example.com") == "https://example.com"
    assert live.safe_url(GOOD) == f"http://{GOOD}"


def test_browse_args_check_the_address() -> None:
    assert validate_args("browse_read", {"op": "open", "url": GOOD})["url"] == f"http://{GOOD}"
    with pytest.raises(CommandError, match="checksum"):
        validate_args("browse_read", {"op": "open", "url": TYPO})


# ── routing ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("wanted", ["", "server", "any", "auto", "tor"])
def test_onion_pages_go_to_tor(cfg: SimpleNamespace, wanted: str) -> None:
    assert routing.resolve_browser(cfg, wanted, "browse_read", f"http://{GOOD}/") == "tor"


@pytest.mark.parametrize("wanted", ["my-browser", "ada"])
def test_named_browser_is_never_switched(cfg: SimpleNamespace, wanted: str) -> None:
    with pytest.raises(CommandError, match="cannot open .onion"):
        routing.resolve_browser(cfg, wanted, "browse_read", f"http://{GOOD}/")


def test_clear_web_uses_tor_only_when_asked(cfg: SimpleNamespace) -> None:
    assert routing.resolve_browser(cfg, "", "browse_read", "https://example.com") == "server"
    assert routing.resolve_browser(cfg, "tor", "browse_read", "https://example.com") == "tor"


def test_tor_off_is_an_error(cfg: SimpleNamespace) -> None:
    cfg.browse.tor.enabled = False
    for wanted, url in (("", f"http://{GOOD}/"), ("tor", "https://example.com")):
        with pytest.raises(CommandError, match="Tor browsing is off"):
            routing.resolve_browser(cfg, wanted, "browse_read", url)


def test_any_auto_and_my_browser_never_pick_tor(cfg: SimpleNamespace) -> None:
    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg, TOR))
    devices.update_presence(cfg.db_dsn, device_id, {"state": "active"})
    for wanted in ("any", "my-browser"):
        with pytest.raises(CommandError):
            routing.resolve_browser(cfg, wanted, "browse_read", "https://example.com")
    with pytest.raises(CommandError):
        device_commands.resolve_device(cfg.db_dsn, "auto", tool="browse_read")
    assert device_commands.resolve_device(cfg.db_dsn, "tor").id == device_id
    # A tab knows its browser by id: the slow budget follows it.
    assert routing.command_timeout_s(cfg, device_id) == 120
    assert routing.command_timeout_s(cfg, "server") == 40


def test_named_sites(cfg: SimpleNamespace) -> None:
    assert routing.site_url(cfg, "Tor-Project") == f"http://{GOOD}/"
    with pytest.raises(CommandError, match="Known sites: tor project"):
        routing.site_url(cfg, "library")


# ── worker ────────────────────────────────────────────────────────────────


def _run(cfg: SimpleNamespace, browser: Any, profile: str, args: dict[str, Any]) -> dict[str, Any]:
    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg, profile))
    device = device_commands.resolve_device(cfg.db_dsn, device_id)
    cid = device_commands.create_command(cfg.db_dsn, device, "browse_read", args, ttl_s=60)
    cid = cid if isinstance(cid, str) else cid.id
    for cmd in device_commands.take_pending(cfg.db_dsn, device_id):
        worker.handle_command(cfg, browser, device_id, cmd, profile)
    view = device_commands.get_command(cfg.db_dsn, cid)
    assert view is not None
    return view


class Browser:
    retry_open = True

    def __init__(self, fail: int = 0) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        self.calls.append((tool, args))
        if tool == "navigate":
            if self.fail:
                self.fail -= 1
                raise RuntimeError("Opened tab 7, but loading failed: ERR_SOCKS_CONNECTION_FAILED")
            return {"tab": 9, "url": args["url"], "title": "T", "status": 200}
        return {"title": "T", "url": "u", "text": "hello", "links": []}


def test_tor_worker_opens_onion_and_retries_once(cfg: SimpleNamespace) -> None:
    browser = Browser(fail=1)
    view = _run(cfg, browser, TOR, {"op": "open", "url": GOOD})
    assert view["status"] == "ok" and view["result"]["text"] == "hello"
    navs = [a for t, a in browser.calls if t == "navigate"]
    assert len(navs) == 2 and navs[0]["timeout"] > 50_000
    assert ("tabs", {"action": "close", "tab": 7}) in browser.calls
    assert _run(cfg, Browser(fail=2), TOR, {"op": "open", "url": GOOD})["status"] == "error"


def test_tor_waits_for_pages_that_draw_themselves(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Slow(Browser):
        blank = 2

        def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
            result = super().call(tool, args, timeout=timeout)
            if tool != "navigate" and self.blank:
                self.blank -= 1
                return {**result, "text": ""}
            return result

    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)
    view = _run(cfg, Slow(), TOR, {"op": "open", "url": GOOD})
    assert view["result"]["text"] == "hello"

    # The clear-web browser reads once, and a page that stays blank ends the wait.
    plain = Slow()
    plain.retry_open = False
    assert (
        _run(cfg, plain, "server", {"op": "open", "url": "https://a.example/"})["result"]["text"]
        == ""
    )
    monkeypatch.setattr(commands, "SETTLE_S", 0)
    assert _run(cfg, Slow(), TOR, {"op": "open", "url": GOOD})["result"]["text"] == ""


def test_plain_browser_refuses_onion(cfg: SimpleNamespace) -> None:
    browser = Browser()
    view = _run(cfg, browser, "server", {"op": "open", "url": GOOD})
    assert view["status"] == "error" and view["result"]["code"] == "unsupported"
    assert browser.calls == []


# ── Chromium and Tor configuration ────────────────────────────────────────


def test_chromium_has_no_way_out_but_tor(cfg: SimpleNamespace) -> None:
    rt = tor.TorRuntime(BrowserPaths.from_cfg(cfg, TOR), cfg.browse.tor)
    rt.user_agent = lambda: "UA"  # type: ignore[method-assign]
    argv = rt.chrome_argv()
    assert "--proxy-server=socks5://127.0.0.1:19250" in argv
    assert "--proxy-bypass-list=<-loopback>;127.0.0.1:19998" in argv
    assert "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1" in argv
    assert "--webrtc-ip-handling-policy=disable_non_proxied_udp" in argv
    assert "--disable-quic" in argv
    assert "--password-store=basic" in argv  # never waits for a desktop unlock
    assert f"--user-data-dir={cfg.browse.tor.dir}/profile" in argv
    assert argv[0].startswith(cfg.browse.server.dir)  # one Chromium, two profiles


def test_clear_web_browser_never_looks_onion_names_up(cfg: SimpleNamespace) -> None:
    rt = BrowserRuntime(BrowserPaths.from_cfg(cfg), cfg.browse.server)
    rt.user_agent = lambda: "UA"  # type: ignore[method-assign]
    assert "--host-resolver-rules=MAP *.onion ~NOTFOUND" in rt.chrome_argv()


def test_torrc(cfg: SimpleNamespace) -> None:
    paths = BrowserPaths.from_cfg(cfg, TOR)
    cfg.browse.tor.bridges = ["Bridge obfs4 1.2.3.4:5 AB\ncert=x\nSocksPort 0.0.0.0:9050"]
    text = tor.render_torrc(paths, cfg.browse.tor, owner_pid=42)
    assert "SocksPort 127.0.0.1:19250 IsolateDestAddr\n" in text
    assert "__OwningControllerProcess 42\n" in text
    # A bridge entry cannot smuggle in another option.
    assert "Bridge obfs4 1.2.3.4:5 AB cert=x SocksPort 0.0.0.0:9050\n" in text
    assert not any(ln.startswith("SocksPort 0") for ln in text.splitlines())


def test_external_tor(cfg: SimpleNamespace) -> None:
    cfg.browse.tor.external_socks = "socks5://127.0.0.1:9050"
    assert tor.socks_address(cfg.browse.tor) == ("127.0.0.1", 9050)
    assert tor.new_circuits(cfg) is False
    cfg.browse.tor.external_socks = "nonsense"
    assert tor.tor_status(cfg)["ready"] is False


# ── install ───────────────────────────────────────────────────────────────


def _bundle() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        info = tarfile.TarInfo("tor/tor")
        info.size, info.mode = 3, 0o755
        archive.addfile(info, io.BytesIO(b"tor"))
    return buf.getvalue()


def _download(url: str, **_: Any) -> bytes:
    if url == tor.RELEASE_URL:
        return json.dumps({"version": "16.0.4"}).encode()
    return _bundle() if url.endswith(".tar.gz") else b"x"


def _gpgv(monkeypatch: pytest.MonkeyPatch, status: str, code: int = 0) -> None:
    monkeypatch.setattr(tor.shutil, "which", lambda _n: "/usr/bin/gpgv")
    monkeypatch.setattr(
        tor.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, code, stdout=status, stderr="gpgv: bad"),
    )


def _status(primary: str) -> str:
    return f"[GNUPG:] GOODSIG 1 Tor\n[GNUPG:] VALIDSIG 022D 2026 1 0 4 0 1 10 00 {primary}\n"


def test_install_checks_the_signature(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = BrowserPaths.from_cfg(cfg, TOR)
    good = _status(tor.KEY_FINGERPRINT)
    for status, code in (("", 1), (_status("A" * 40), 0), (good, 2)):
        _gpgv(monkeypatch, status, code)
        with pytest.raises(tor.TorError, match="nothing was installed"):
            tor.install_tor(paths, log=lambda _l: None, download=_download)
        assert not paths.tor_dir.exists()
    _gpgv(monkeypatch, good)
    assert tor.install_tor(paths, log=lambda _l: None, download=_download) == "16.0.4"
    assert paths.tor_bin.read_bytes() == b"tor"
    assert [p.name for p in paths.root.iterdir()] == ["tor"]  # no leftovers


# ── reader and link preview ───────────────────────────────────────────────


def test_preview_of_an_onion_link_fetches_nothing(cfg: SimpleNamespace, no_network: None) -> None:
    out = lp.preview(f"http://{GOOD}/x", portal_origin="https://p", cfg=cfg)
    assert out["onion"] and not out["framable"] and "error" not in out
    assert "typo" in lp.preview(f"http://{TYPO}/", portal_origin="https://p", cfg=cfg)["error"]
    for private in (False, True):
        with pytest.raises(lp.PreviewError, match="onion"):
            lp.check_url(f"http://{GOOD}/", allow_private=private)


def test_reader_uses_tor_and_never_falls_back(cfg: SimpleNamespace, no_network: None) -> None:
    seen: list[tuple[str, float]] = []

    def run(_dsn: str, _tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        seen.append((kw["device"], kw["timeout_s"]))
        if args["op"] == "close":
            return {"status": "ok", "result": {}}
        html = "<html><body><article><h1>Hi</h1>" + "<p>Some words here.</p>" * 40
        return {"status": "ok", "result": {"tab": "1", "url": args["url"], "html": html}}

    url = f"http://{GOOD}/read-{datetime.now().timestamp()}"
    assert "Some words" in lp.read_page(url, cfg=cfg, run=run)["markdown"]
    assert seen[0] == ("tor", 120)

    def down(*a: Any, **k: Any) -> Any:
        raise CommandError("no answer")

    with pytest.raises(lp.PreviewError, match="no answer"):
        lp.read_page(url + "b", cfg=cfg, run=down)


def test_open_without_retry_flag_fails_at_once() -> None:
    browser = Browser(fail=1)
    browser.retry_open = False
    with pytest.raises(RuntimeError):
        commands._open_tab(browser, {"url": "https://x.io"}, read_only=True, timeout=10)
    assert len([1 for t, _ in browser.calls if t == "navigate"]) == 1


def test_the_user_hears_that_a_page_opens_over_tor() -> None:
    from pawn_agent.core.sallm_session import SallmChatSession
    from pawn_agent.core.sallm_tools import start_note
    from pawn_server.core.progress import describe_progress

    slow = [["--url", GOOD], [f"--url={GOOD}"], ["--site", "books"], ["--device", "tor"]]
    assert all("Tor" in start_note("browser_open", args) for args in slow)
    for name, args in (
        ("browser_open", ["--url", "https://a.example/?u=b.onion"]),
        ("browser_open", ["--device", "server"]),
        ("note_write", ["--content", GOOD]),
    ):
        assert start_note(name, args) == ""

    class Agent:
        before_tool = None
        trace = None

        def ask(self, text: str, **_: Any) -> list[Any]:
            calls = [("browser_open", ["--url", GOOD]), ("note_read", [])]
            return [self.before_tool(SimpleNamespace(name=n, args=a)) for n, a in calls]

    session = SallmChatSession.__new__(SallmChatSession)
    session._agent, session.conversation_id = Agent(), "c"
    seen: list[Any] = []
    # Every call still runs, even when telling the user fails.
    assert session._ask_sync("hi", lambda k, a: seen.append(describe_progress(k, a))) == [
        True,
        True,
    ]
    assert seen == ["Opening over Tor. This can take a minute…"]
    assert session._ask_sync("hi", lambda k, a: 1 / 0) == [True, True]
    assert session._agent.before_tool is None
