"""Portal Browser tab: live view of the server browser (docs/BROWSE.md "Logging in").

A fake DevTools endpoint (a websockets server in a thread) stands in for
Chromium: it answers the Target/Page/Input calls and pushes screencast frames.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from pawn_agent.utils.config import BrowseConfig, BrowseServerConfig
from pawn_server.core import browser_api, pulses
from pawn_server.core.browser import commands as browse_commands
from pawn_server.core.browser import live
from pawn_server.core.browser.paths import BrowserPaths
from pawn_server.core.browser.runtime import BrowseError
from tests.test_pulses import FakeBrowse, Runner, _fire, _items, _pulse, _recipe, _run_args
from tests.test_pulses import env as env  # noqa: F401 — fixture

TOKEN = "tok"


# ── Fake DevTools endpoint ────────────────────────────────────────────────


class FakeCdp:
    """Browser-level DevTools WebSocket: records calls, sends frames on startScreencast."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.contexts = 0
        self.html = "<html><body><p>hello</p></body></html>"
        self.mime = "text/html"
        self.frame: dict[str, str] = {}
        #: What the site answers when a file shown in the tab is fetched again.
        self.answers: list[dict[str, Any]] = []
        self.file_headers: list[dict[str, str]] = []
        self.targets: dict[str, dict[str, Any]] = {
            "T1": {"targetId": "T1", "type": "page", "url": "https://a.example/", "title": "A"},
            "X": {
                "targetId": "X",
                "type": "page",
                "url": "chrome-extension://abc/onboarding.html",
                "title": "ext",
            },
        }
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.port = 0
        self.server: Any = None
        self.conns: set[Any] = set()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        assert self.ready.wait(5)

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/devtools/browser/fake"

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)

        async def main() -> None:
            from websockets.asyncio.server import serve

            self.server = await serve(self._handler, "127.0.0.1", 0)
            self.port = self.server.sockets[0].getsockname()[1]
            self.ready.set()
            await self.server.serve_forever()

        try:
            self.loop.run_until_complete(main())
        except BaseException:  # noqa: BLE001 — stopped
            pass

    async def _handler(self, ws: Any) -> None:
        self.conns.add(ws)
        try:
            async for raw in ws:
                msg = json.loads(raw)
                self.calls.append(msg)
                result, events = self._answer(msg)
                await ws.send(json.dumps({"id": msg["id"], "result": result}))
                for ev in events:
                    await ws.send(json.dumps(ev))
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.conns.discard(ws)

    def _answer(self, msg: dict[str, Any]) -> tuple[dict, list[dict]]:
        method, params = msg["method"], msg.get("params") or {}
        session = msg.get("sessionId")
        if method == "Target.getTargets":
            return {"targetInfos": list(self.targets.values())}, []
        if method == "Target.attachToTarget":
            return {"sessionId": f"S-{params['targetId']}"}, []
        if method == "Page.startScreencast":
            frame = {
                "method": "Page.screencastFrame",
                "sessionId": session,
                "params": {
                    "data": base64.b64encode(f"jpeg:{session}".encode()).decode(),
                    "metadata": {"deviceWidth": 1366, "deviceHeight": 900, "offsetTop": 0},
                    "sessionId": 1,
                },
            }
            return {}, [frame]
        if method == "Target.getTargetInfo":
            return {"targetInfo": self.targets.get(params["targetId"], {})}, []
        if method == "Page.getResourceTree":
            return {"frameTree": {"frame": {"mimeType": self.mime, **self.frame}}}, []
        if method == "Page.navigate" and self.mime != "text/html":
            tid = str(session)[2:]
            answer = {"frameId": tid, "responseHeaders": self.file_headers}
            return {}, [
                {
                    "method": "Fetch.requestPaused",
                    "sessionId": session,
                    "params": {**answer, **step},
                }
                for step in self.answers
            ]
        if method == "Target.createBrowserContext":
            self.contexts += 1
            return {"browserContextId": f"C{self.contexts}"}, []
        if method == "DOM.getDocument":
            return {"root": {"nodeId": 1}}, []
        if method == "DOM.getOuterHTML":
            return {"outerHTML": self.html}, []
        if method == "Target.createTarget":
            tid = f"T{len(self.targets) + 1}"
            info = {
                "targetId": tid,
                "type": "page",
                "url": params["url"],
                "title": "",
                "browserContextId": params.get("browserContextId") or "default",
            }
            self.targets[tid] = info
            return {"targetId": tid}, [
                {"method": "Target.targetCreated", "params": {"targetInfo": info}}
            ]
        if method == "Target.closeTarget":
            self.targets.pop(params["targetId"], None)
            return {"success": True}, [
                {"method": "Target.targetDestroyed", "params": {"targetId": params["targetId"]}}
            ]
        return {}, []

    def methods(self, name: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["method"] == name]

    def push(self, method: str, params: dict[str, Any], session: str = "") -> None:
        """Send an event to the viewer, as Chromium would."""
        msg = {"method": method, "params": params, **({"sessionId": session} if session else {})}

        async def out() -> None:
            for ws in list(self.conns):
                await ws.send(json.dumps(msg))

        asyncio.run_coroutine_threadsafe(out(), self.loop).result(5)

    def drop_connections(self) -> None:
        async def close_all() -> None:
            for ws in list(self.conns):
                await ws.close()

        asyncio.run_coroutine_threadsafe(close_all(), self.loop).result(5)

    def stop(self) -> None:
        async def shut() -> None:
            self.server.close()

        asyncio.run_coroutine_threadsafe(shut(), self.loop).result(5)
        self.thread.join(5)


@pytest.fixture
def cdp() -> Any:
    fake = FakeCdp()
    yield fake
    fake.stop()


# ── App ───────────────────────────────────────────────────────────────────


def _cfg(tmp_path: Path, **server: Any) -> SimpleNamespace:
    srv = BrowseServerConfig(enabled=True, dir=str(tmp_path / "browser"), **server)
    return SimpleNamespace(api_token=TOKEN, browse=BrowseConfig(server=srv))


def _ready(cfg: Any) -> BrowserPaths:
    """Make BrowserPaths.missing() pass: fake install + paired state."""
    paths = BrowserPaths.from_cfg(cfg)
    for f in (paths.browse_bin, paths.chrome_bin, paths.extension / "manifest.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    paths.write_state(paired=True)
    return paths


def _app(cfg: Any) -> FastAPI:
    security = HTTPBearer(auto_error=False)

    def require_token(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    ) -> None:
        if credentials is None or credentials.credentials != TOKEN:
            raise HTTPException(status_code=401)

    app = FastAPI()
    app.include_router(browser_api.build_router(lambda: cfg, require_token))
    return app


def _until(ws: Any, kind: str, limit: int = 50) -> dict[str, Any]:
    for _ in range(limit):
        msg = ws.receive_json()
        if msg.get("type") == kind:
            return msg
    raise AssertionError(f"no {kind} message")


def _wait(pred: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met")


# ── Auth and status ───────────────────────────────────────────────────────


def test_status_needs_the_token_and_reports_setup(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    client = TestClient(_app(cfg))
    assert client.get("/v1/portal/browser/status").status_code == 401
    got = client.get("/v1/portal/browser/status", headers={"Authorization": f"Bearer {TOKEN}"})
    assert got.status_code == 200
    body = got.json()
    assert body["available"] is False and "setup" in body["reason"].lower()
    _ready(cfg)
    body = client.get(
        "/v1/portal/browser/status", headers={"Authorization": f"Bearer {TOKEN}"}
    ).json()
    assert body["available"] is True and body["live_view"] == "on_demand"
    cfg.browse.server.live_view = "off"
    body = client.get(
        "/v1/portal/browser/status", headers={"Authorization": f"Bearer {TOKEN}"}
    ).json()
    assert body["available"] is False and "live_view" in body["reason"]


@pytest.mark.parametrize(
    "first", [{"type": "auth", "token": "wrong"}, {"type": "mouse"}, "not json"]
)
def test_live_socket_refuses_without_the_token(tmp_path: Path, first: Any) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    client = TestClient(_app(cfg))
    with client.websocket_connect("/v1/portal/browser/live") as ws:
        ws.send_text(first if isinstance(first, str) else json.dumps(first))
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401
    # Refused before asking the worker for the port.
    assert live.read_want(paths) == {}


# ── Live session ──────────────────────────────────────────────────────────


def test_frames_relay_and_input_forwarding(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
    client = TestClient(_app(cfg))
    with client.websocket_connect("/v1/portal/browser/live") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        tabs = _until(ws, "tabs")
        assert [t["id"] for t in tabs["tabs"]] == ["T1"]  # extension pages hidden
        assert _until(ws, "status")["state"] == "live"
        # The viewer asked for the port: a fresh want.json for the worker.
        assert live.wanted(cfg, paths)
        frame = _until(ws, "frame")
        assert base64.b64decode(frame["data"]) == b"jpeg:S-T1"
        assert frame["meta"]["deviceWidth"] == 1366
        _wait(lambda: cdp.methods("Page.screencastFrameAck"))

        ws.send_json({"type": "mouse", "event": "down", "x": 10, "y": 20, "button": "left"})
        ws.send_json({"type": "mouse", "event": "up", "x": 10, "y": 20, "button": "left"})
        ws.send_json({"type": "wheel", "x": 5, "y": 5, "dx": 0, "dy": 120})
        ws.send_json({"type": "key", "event": "down", "key": "a", "code": "KeyA", "keyCode": 65})
        ws.send_json({"type": "key", "event": "down", "key": "Enter", "keyCode": 13})
        ws.send_json({"type": "key", "event": "down", "key": "a", "modifiers": 2})
        ws.send_json({"type": "key", "event": "up", "key": "a", "code": "KeyA"})
        ws.send_json({"type": "text", "text": "pasted"})
        ws.send_json({"type": "navigate", "url": "login.example/x"})
        ws.send_json({"type": "navigate", "url": "file:///etc/passwd"})
        assert "http" in _until(ws, "error")["message"]
        _wait(lambda: cdp.methods("Page.navigate"))

        mouse = cdp.methods("Input.dispatchMouseEvent")
        assert [m["params"]["type"] for m in mouse] == [
            "mousePressed",
            "mouseReleased",
            "mouseWheel",
        ]
        assert mouse[0]["params"]["x"] == 10 and mouse[0]["params"]["clickCount"] == 1
        assert mouse[0]["sessionId"] == "S-T1" and mouse[2]["params"]["deltaY"] == 120
        keys = [m["params"] for m in cdp.methods("Input.dispatchKeyEvent")]
        assert keys[0]["type"] == "keyDown" and keys[0]["text"] == "a"
        assert keys[0]["windowsVirtualKeyCode"] == 65
        assert keys[1]["text"] == "\r"
        assert keys[2]["type"] == "rawKeyDown" and "text" not in keys[2]  # Ctrl+A
        assert keys[3]["type"] == "keyUp"
        assert cdp.methods("Input.insertText")[0]["params"]["text"] == "pasted"
        navs = cdp.methods("Page.navigate")
        assert [n["params"]["url"] for n in navs] == ["https://login.example/x"]

        # Tabs: open, switch, close.
        ws.send_json({"type": "new_tab", "url": "https://b.example/"})
        _wait(lambda: cdp.methods("Target.createTarget"))
        assert base64.b64decode(_until(ws, "frame")["data"]) == b"jpeg:S-T3"
        ws.send_json({"type": "select", "tab": "T1"})
        assert base64.b64decode(_until(ws, "frame")["data"]) == b"jpeg:S-T1"
        ws.send_json({"type": "close_tab", "tab": "T3"})
        _wait(lambda: cdp.methods("Target.closeTarget"))
        tabs = _until(ws, "tabs")
        assert [t["id"] for t in tabs["tabs"]] == ["T1"]

        ws.send_json({"type": "bye"})
        assert _until(ws, "ended")["reason"] == "closed"
    # The viewer is gone: the worker may close the port.
    assert not live.wanted(cfg, paths)


def test_start_url_opens_a_tab_there(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
    client = TestClient(_app(cfg))
    with client.websocket_connect(
        "/v1/portal/browser/live?url=https%3A%2F%2Fteams.example%2F"
    ) as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        created = cdp.methods("Target.createTarget")
        assert created[0]["params"]["url"] == "https://teams.example/"
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_title_that_comes_late_reaches_the_tab(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path)
    live.write_port(_ready(cfg), port=cdp.port, ws_url=cdp.url, pid=1)
    with TestClient(_app(cfg)).websocket_connect("/v1/portal/browser/live") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "frame")
        tid = next(iter(cdp.targets))
        cdp.targets[tid] = {**cdp.targets[tid], "title": "Drawn by a script"}
        cdp.push("Page.frameStoppedLoading", {"frameId": tid}, session=f"S-{tid}")
        assert _until(ws, "loading")["on"] is False
        assert "Drawn by a script" in [t["title"] for t in _until(ws, "tabs")["tabs"]]
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_idle_viewer_is_ended(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path, live_idle_s=0.4)
    paths = _ready(cfg)
    live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
    client = TestClient(_app(cfg))
    with client.websocket_connect("/v1/portal/browser/live") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        _until(ws, "status")
        started = time.monotonic()
        assert _until(ws, "ended", limit=200)["reason"] == "idle"
        assert time.monotonic() - started < 5
    assert live.read_want(paths) == {}
    assert cdp.methods("Page.stopScreencast")


def test_viewer_waits_for_the_port_and_reconnects(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    client = TestClient(_app(cfg))
    with client.websocket_connect("/v1/portal/browser/live") as ws:
        ws.send_json({"type": "auth", "token": TOKEN})
        assert _until(ws, "status")["state"] == "starting"
        # What the worker does once it sees want.json.
        _wait(lambda: live.read_want(paths).get("heartbeat"))
        live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
        assert _until(ws, "status")["state"] == "live"
        _until(ws, "frame")
        # Chromium restarts: the session reattaches to the new port file.
        cdp.drop_connections()
        assert _until(ws, "status")["state"] == "reconnecting"
        live.write_port(paths, port=cdp.port, ws_url=cdp.url + "2", pid=2)
        assert _until(ws, "status")["state"] == "live"
        ws.send_json({"type": "bye"})
        _until(ws, "ended")


def test_second_viewer_replaces_the_first(tmp_path: Path, cdp: FakeCdp) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    live.write_port(paths, port=cdp.port, ws_url=cdp.url, pid=1)
    client = TestClient(_app(cfg))
    with client.websocket_connect("/v1/portal/browser/live") as one:
        one.send_json({"type": "auth", "token": TOKEN})
        _until(one, "frame")
        with client.websocket_connect("/v1/portal/browser/live") as two:
            two.send_json({"type": "auth", "token": TOKEN})
            _until(two, "frame")
            assert _until(one, "ended")["reason"] == "replaced"
            two.send_json({"type": "bye"})
            _until(two, "ended")


def test_port_file_must_be_localhost(tmp_path: Path) -> None:
    assert live.is_local_ws("ws://127.0.0.1:9/devtools/browser/x")
    assert not live.is_local_ws("ws://10.0.0.5:9/devtools/browser/x")
    assert not live.is_local_ws("wss://127.0.0.1:9/x")
    assert live.safe_url("example.com") == "https://example.com"
    for bad in ("file:///etc/passwd", "chrome://settings", "javascript:alert(1)", ""):
        assert live.safe_url(bad) is None


# ── Worker side ───────────────────────────────────────────────────────────


class FakeRuntime:
    def __init__(self, paths: BrowserPaths) -> None:
        self.paths = paths
        self.debug_port: Optional[int] = None
        self.chrome: Any = None
        self.starts: list[Optional[int]] = []
        self._pid = 100

    def stop_chrome(self) -> None:
        self.chrome = None

    def start_chrome(self) -> None:
        self._pid += 1
        self.chrome = SimpleNamespace(pid=self._pid)
        self.starts.append(self.debug_port)

    def wait_connected(self, timeout: float = 30.0) -> bool:
        return True


def test_worker_opens_the_port_only_while_a_viewer_wants_it(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    paths = _ready(cfg)
    rt = FakeRuntime(paths)
    rt.start_chrome()
    fetch = lambda port: f"ws://127.0.0.1:{port}/devtools/browser/b"  # noqa: E731
    kw = dict(fetch_ws_url=fetch, port_picker=lambda: 9333)
    assert live.reconcile(cfg, rt, **kw) == ""
    assert rt.starts == [None]

    live.write_want(paths, "v1", time.time())
    assert live.reconcile(cfg, rt, **kw) == "opened"
    assert rt.starts[-1] == 9333
    port = live.read_port(paths)
    assert port["ws_url"].startswith("ws://127.0.0.1:9333/") and port["pid"] == rt.chrome.pid
    assert live.reconcile(cfg, rt, **kw) == ""

    # The supervisor restarted Chromium on the same port: new browser URL.
    rt.stop_chrome()
    rt.start_chrome()
    assert live.reconcile(cfg, rt, **kw) == "refreshed"

    # Heartbeat goes stale (viewer gone): restart without the port.
    live.write_want(paths, "v1", time.time())
    want = live.read_want(paths)
    live._write(live.live_dir(paths) / "want.json", {**want, "heartbeat": time.time() - 60})
    assert live.reconcile(cfg, rt, **kw) == "closed"
    assert rt.starts[-1] is None and rt.debug_port is None
    assert live.read_port(paths) == {}

    # A viewer that beats but never types is ended by the idle backstop.
    cfg.browse.server.live_idle_s = 1
    live.write_want(paths, "v2", time.time() - 120)
    assert not live.wanted(cfg, paths)
    cfg.browse.server.live_view = "off"
    live.write_want(paths, "v2", time.time())
    assert live.reconcile(cfg, rt, **kw) == ""


def test_always_mode_keeps_the_port(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, live_view="always")
    paths = _ready(cfg)
    assert live.wanted(cfg, paths)
    rt = FakeRuntime(paths)
    rt.debug_port = 9444
    rt.start_chrome()
    fetch = lambda port: f"ws://127.0.0.1:{port}/devtools/browser/b"  # noqa: E731
    assert live.reconcile(cfg, rt, fetch_ws_url=fetch) == "refreshed"
    assert rt.starts == [9444]  # no restart, just the port file


# ── needs_human ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "start, final, wall",
    [
        (
            "https://teams.microsoft.com/v2/",
            "https://login.microsoftonline.com/common/oauth2",
            True,
        ),
        ("https://shop.example/s?q=tv", "https://shop.example/login?next=/s", True),
        ("https://github.com/me/repo/issues", "https://github.com/login?return_to=x", True),
        ("https://acme.okta.com/home", "https://acme.okta.com/app", True),
        ("https://shop.example/s?q=tv", "https://shop.example/s?q=tv", False),
        ("https://shop.example/login-help", "https://shop.example/login-help", False),
    ],
)
def test_login_wall(start: str, final: str, wall: bool) -> None:
    assert bool(browse_commands.login_wall(start, {"url": final})) is wall
    assert browse_commands.login_wall(start, {"url": start, "challenge": True})


def test_browse_run_stops_at_a_login_page() -> None:
    recipe = _recipe()

    class LoginPage(FakeBrowse):
        def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
            if tool == "navigate":
                self.calls.append((tool, args))
                return {"tab": 7, "url": "https://shop.example/signin?next=%2Fs"}
            return super().call(tool, args, timeout=timeout)

    browse = LoginPage()
    with pytest.raises(BrowseError) as err:
        browse_commands.run_browse_run(
            browse, _run_args(recipe), load_recipe=lambda _: recipe, is_approved=lambda *_: True
        )
    assert err.value.code == "needs_human" and "shop.example/signin" in str(err.value)
    assert [c[0] for c in browse.calls] == ["navigate", "tabs"]  # script never ran


def test_pulse_needs_human_item_carries_the_url(env: SimpleNamespace) -> None:  # noqa: F811
    pulse = _pulse(env)
    runner = Runner()
    runner.outputs = [
        {
            "status": "error",
            "result": {
                "code": "needs_human",
                "message": "the site asked to sign in at https://shop.example/login",
            },
        }
    ]
    out = _fire(env, pulse["id"], runner)
    assert out["outcome"] == "needs_human"
    item = next(i for i in _items(env) if i["payload"].get("needs_human"))
    assert item["payload"]["url"] == env.recipe.start_url
    assert item["payload"]["login_url"] == "https://shop.example/login"
    assert "log in" in item["text"]
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["status"] == "active" and view["failures"] == 0  # no repair, no pause
