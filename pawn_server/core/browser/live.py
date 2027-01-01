"""Live view of the server browser for the portal Browser tab (BROWSE.md phase 6).

The server Chromium is headless, so there is no screen to share. While a portal
viewer is connected, Chromium runs with a DevTools port bound to 127.0.0.1;
the API process attaches to it, streams ``Page.startScreencast`` frames to the
viewer over a WebSocket and forwards the viewer's mouse, wheel and keys with
``Input.dispatch*``. That is enough to log the server profile into a site
(the cookies stay in the profile) and to clear ``needs_human`` Items.

The API process and the ``browser`` worker may be different processes
(``--browser-only``), so they talk through two small files in
``{browser dir}/live/``:

- ``want.json``: written by the viewer side every few seconds
  (``heartbeat``, last input ``activity``). A fresh heartbeat asks the
  worker for the port.
- ``port.json``: written by the worker once Chromium answers on the port
  (``port``, ``ws_url``, ``pid``). Removed when the port closes.

With ``browse.server.live_view: on_demand`` (default) the worker restarts
Chromium with the port when a viewer asks and restarts it without the port
once the heartbeat stops (viewer gone, or idle for ``live_idle_s``). With
``always`` the port stays open for the worker's lifetime. The port is never
bound beyond localhost and is never sent to the viewer.

The Tor browser (docs/BROWSE.md#tor) is a second browser with its own viewer.
A viewer there is *private* by default: its tabs live in a DevTools browser
context of their own, which Chromium erases when the viewer leaves and which
neither Pawn's tabs nor the Browse extension can see. A private viewer can
also ask for a new identity and turn scripts off.

Files the user downloads go to a holding folder (:mod:`.downloads`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from pawn_core.onion import is_onion_url, valid_onion, with_scheme
from pawn_server.core.browser.downloads import DownloadError, Holding
from pawn_server.core.browser.paths import SERVER, TOR, BrowserPaths, profile_settings

logger = logging.getLogger(__name__)

MODES = ("on_demand", "always", "off")
#: A viewer heartbeat older than this no longer holds the port open.
WANT_STALE_S = 20.0
#: How often the viewer side refreshes ``want.json``.
HEARTBEAT_S = 5.0


def live_mode(cfg: Any, profile: str = SERVER) -> str:
    settings = profile_settings(cfg, profile)
    mode = str(getattr(settings, "live_view", "on_demand") or "off").strip().lower()
    return mode if mode in MODES else "off"


# ── Handshake files ─────────────────────────────────────────────────────────


def live_dir(paths: BrowserPaths) -> Path:
    return paths.root / "live"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def _remove(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def read_want(paths: BrowserPaths) -> dict[str, Any]:
    return _read(live_dir(paths) / "want.json")


def write_want(paths: BrowserPaths, viewer: str, activity: float) -> None:
    _write(
        live_dir(paths) / "want.json",
        {"viewer": viewer, "heartbeat": time.time(), "activity": activity},
    )


def clear_want(paths: BrowserPaths, viewer: Optional[str] = None) -> None:
    """Drop the request (only *viewer*'s own, when given)."""
    if viewer is not None and read_want(paths).get("viewer") not in (None, viewer):
        return
    _remove(live_dir(paths) / "want.json")


def read_port(paths: BrowserPaths) -> dict[str, Any]:
    return _read(live_dir(paths) / "port.json")


def write_port(paths: BrowserPaths, **data: Any) -> None:
    _write(live_dir(paths) / "port.json", {**data, "since": time.time()})


def clear_port(paths: BrowserPaths) -> None:
    _remove(live_dir(paths) / "port.json")


def is_local_ws(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "ws" and parsed.hostname in ("127.0.0.1", "localhost", "::1")


# ── Worker side ─────────────────────────────────────────────────────────────


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def browser_ws_url(port: int, timeout: float = 20.0) -> str:
    """The browser-level DevTools WebSocket URL once Chromium answers on *port*."""
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(  # noqa: S310 — fixed localhost URL
                f"http://127.0.0.1:{port}/json/version", timeout=3
            ) as resp:
                url = str(json.loads(resp.read()).get("webSocketDebuggerUrl") or "")
            if url:
                return url
        except (OSError, ValueError) as exc:
            last = exc
        time.sleep(0.3)
    raise RuntimeError(f"Chromium did not open its DevTools port {port}: {last}")


def wanted(cfg: Any, paths: BrowserPaths, now: Optional[float] = None) -> bool:
    mode = live_mode(cfg, paths.profile_name)
    if mode == "always":
        return True
    if mode != "on_demand":
        return False
    now = time.time() if now is None else now
    want = read_want(paths)
    heartbeat = float(want.get("heartbeat") or 0)
    activity = float(want.get("activity") or heartbeat)
    idle = float(profile_settings(cfg, paths.profile_name).live_idle_s)
    # The viewer ends itself when idle; the second test is a backstop for a
    # viewer process that keeps beating without input.
    return now - heartbeat < WANT_STALE_S and now - activity < idle + WANT_STALE_S


def _chrome_pid(runtime: Any) -> Optional[int]:
    proc = getattr(runtime, "chrome", None)
    return getattr(proc, "pid", None) if proc is not None else None


def reconcile(
    cfg: Any,
    runtime: Any,
    *,
    fetch_ws_url: Callable[[int], str] = browser_ws_url,
    port_picker: Callable[[], int] = free_port,
) -> str:
    """Open or close Chromium's DevTools port to match the viewers.

    Called by the worker loop between device commands (so a restart never cuts
    a running command). Returns what it did: ``opened``, ``closed``,
    ``refreshed`` (Chromium restarted with the port; new URL) or ``""``.
    """
    paths = runtime.paths
    want = wanted(cfg, paths)
    if want and runtime.debug_port is None:
        runtime.debug_port = port_picker()
        logger.info("browser: live view asked; restarting Chromium with a local DevTools port")
        runtime.stop_chrome()
        runtime.start_chrome()
        try:
            url = fetch_ws_url(runtime.debug_port)
        except Exception as exc:  # noqa: BLE001 — retried on the next tick
            logger.warning("browser: live view unavailable: %s", exc)
            return ""
        write_port(paths, port=runtime.debug_port, ws_url=url, pid=_chrome_pid(runtime))
        runtime.wait_connected(45.0)
        return "opened"
    if not want and runtime.debug_port is not None:
        runtime.debug_port = None
        clear_port(paths)
        logger.info("browser: live view ended; restarting Chromium without the DevTools port")
        runtime.stop_chrome()
        runtime.start_chrome()
        runtime.wait_connected(45.0)
        return "closed"
    if want and runtime.debug_port is not None:
        info = read_port(paths)
        pid = _chrome_pid(runtime)
        if not info or info.get("pid") != pid:
            # The supervisor restarted Chromium (same port, new browser id).
            try:
                url = fetch_ws_url(runtime.debug_port)
            except Exception as exc:  # noqa: BLE001
                logger.warning("browser: live view unavailable: %s", exc)
                clear_port(paths)
                return ""
            write_port(paths, port=runtime.debug_port, ws_url=url, pid=pid)
            return "refreshed"
    return ""


# ── Viewer side ─────────────────────────────────────────────────────────────


class CdpError(RuntimeError):
    pass


class Cdp:
    """A minimal async DevTools client over one browser-level WebSocket."""

    def __init__(self, ws: Any, on_event: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self.ws = ws
        self.on_event = on_event
        self._next = 0
        self._waiting: dict[int, asyncio.Future] = {}
        self._sessions: dict[int, str] = {}  # call → the tab session it went to
        self._reader: Optional[asyncio.Task] = None
        self._dispatcher: Optional[asyncio.Task] = None
        # Events run on their own task: a handler may itself call send(),
        # whose reply only the reader can deliver.
        self._events: asyncio.Queue = asyncio.Queue()
        self.closed = asyncio.Event()

    @classmethod
    async def connect(
        cls, url: str, on_event: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> "Cdp":
        from websockets.asyncio.client import connect  # noqa: PLC0415

        if not is_local_ws(url):
            raise CdpError("the DevTools endpoint must be on localhost")
        ws = await connect(url, max_size=None, open_timeout=10, ping_interval=None)
        cdp = cls(ws, on_event)
        cdp._reader = asyncio.create_task(cdp._read())
        cdp._dispatcher = asyncio.create_task(cdp._dispatch())
        return cdp

    async def _dispatch(self) -> None:
        while True:
            msg = await self._events.get()
            try:
                await self.on_event(msg)
            except Exception:  # noqa: BLE001 — one bad event never ends the stream
                logger.debug("live view: event handler failed", exc_info=True)

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if "id" in msg:
                    fut = self._waiting.pop(int(msg["id"]), None)
                    self._sessions.pop(int(msg["id"]), None)
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(CdpError(str(msg["error"].get("message") or msg)))
                        else:
                            fut.set_result(msg.get("result") or {})
                elif "method" in msg:
                    if msg["method"] == "Target.detachedFromTarget":
                        self._session_gone(str(msg["params"].get("sessionId") or ""))
                    self._events.put_nowait(msg)
        except Exception as exc:  # noqa: BLE001 — connection closed
            logger.debug("live view: DevTools connection closed: %s", exc)
        finally:
            self.closed.set()
            for fut in self._waiting.values():
                if not fut.done():
                    fut.set_exception(CdpError("the browser connection closed"))
            self._waiting.clear()

    def _session_gone(self, session: str) -> None:
        """A closed tab never answers: fail its calls now, not at their timeout."""
        for call in [c for c, s in self._sessions.items() if s == session]:
            del self._sessions[call]
            fut = self._waiting.pop(call, None)
            if fut is not None and not fut.done():
                fut.set_exception(CdpError("the tab closed"))

    async def send(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        session: Optional[str] = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        if self.closed.is_set():
            raise CdpError("the browser connection closed")
        self._next += 1
        msg: dict[str, Any] = {"id": self._next, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
            self._sessions[self._next] = session
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiting[self._next] = fut
        await self.ws.send(json.dumps(msg))
        return await asyncio.wait_for(fut, timeout)

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self.ws.close()
        for task in (self._reader, self._dispatcher):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task


def safe_url(raw: str) -> Optional[str]:
    """A URL the viewer may open: http(s) or about:blank. Never file:, chrome: …"""
    url = (raw or "").strip()
    if not url:
        return None
    if url == "about:blank":
        return url
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(//|[^0-9])", url):
        url = with_scheme(url)  # a bare host (or host:port)
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    return url


def refused(url: str, profile: str) -> str:
    """Why *url* does not open in this browser, or ""."""
    if not is_onion_url(url):
        return ""
    if profile != TOR:
        return "Onion sites open in the Tor browser."
    if not valid_onion(urlparse(url).hostname or ""):
        return "That is not a valid onion address. Check it for a typo."
    return ""


def _is_user_page(info: dict[str, Any]) -> bool:
    return info.get("type") == "page" and not str(info.get("url") or "").startswith(
        ("chrome-extension://", "devtools://")
    )


#: Keys whose keyDown carries text (the rest are rawKeyDown).
_TEXT_KEYS = {"Enter": "\r"}
_MOUSE_EVENTS = {"down": "mousePressed", "up": "mouseReleased", "move": "mouseMoved"}
_BUTTONS = ("none", "left", "middle", "right", "back", "forward")
#: Viewer message types that count as activity (reset the idle timer).
INPUT_TYPES = {
    "mouse",
    "wheel",
    "key",
    "text",
    "navigate",
    "back",
    "forward",
    "reload",
    "select",
    "new_tab",
    "close_tab",
    "new_identity",
    "scripts",
    "save_page",
}
#: A page over Tor may take this long to answer.
NAVIGATE_S = 120.0
_AUTO_ATTACH = {"autoAttach": True, "waitForDebuggerOnStart": True, "flatten": True}


def key_event(msg: dict[str, Any]) -> dict[str, Any]:
    """``Input.dispatchKeyEvent`` params for a viewer key message."""
    key = str(msg.get("key") or "")
    modifiers = int(msg.get("modifiers") or 0)
    params: dict[str, Any] = {
        "key": key,
        "code": str(msg.get("code") or ""),
        "modifiers": modifiers,
    }
    vk = int(msg.get("keyCode") or 0)
    if vk:
        params["windowsVirtualKeyCode"] = vk
        params["nativeVirtualKeyCode"] = vk
    if msg.get("event") == "up":
        params["type"] = "keyUp"
        return params
    # Ctrl/Alt/Meta (2|1|4) chords are shortcuts, not text.
    text = _TEXT_KEYS.get(key) or (key if len(key) == 1 and not modifiers & 7 else "")
    if text:
        params.update(type="keyDown", text=text, unmodifiedText=text)
    else:
        params["type"] = "rawKeyDown"
    return params


def mouse_event(msg: dict[str, Any]) -> dict[str, Any]:
    button = str(msg.get("button") or "none")
    params: dict[str, Any] = {
        "type": _MOUSE_EVENTS.get(str(msg.get("event")), "mouseMoved"),
        "x": float(msg.get("x") or 0),
        "y": float(msg.get("y") or 0),
        "button": button if button in _BUTTONS else "none",
        "modifiers": int(msg.get("modifiers") or 0),
        "buttons": int(msg.get("buttons") or 0),
    }
    if params["type"] != "mouseMoved":
        params["clickCount"] = max(1, int(msg.get("clickCount") or 1))
    return params


def plain_click(msg: dict[str, Any]) -> dict[str, Any]:
    """Scripts off: no middle click, Ctrl, Shift or Meta. Those open a tab
    that Chromium does not hold, so its scripts would run."""
    kind = msg.get("type")
    if kind == "mouse":
        if msg.get("button") not in (None, "none", "left"):
            msg = {**msg, "event": "move", "button": "none"}
        return {**msg, "modifiers": 0, "buttons": int(msg.get("buttons") or 0) & 1}
    if kind == "key" and msg.get("key") in ("Enter", " "):
        return {**msg, "modifiers": 0}
    return msg


Sender = Callable[[dict[str, Any]], Awaitable[None]]
Receiver = Callable[[], Awaitable[dict[str, Any]]]


class LiveSession:
    """One viewer: frames out, input in, until it leaves or goes idle."""

    def __init__(
        self,
        cfg: Any,
        paths: BrowserPaths,
        send: Sender,
        receive: Receiver,
        *,
        start_url: str = "",
        start_timeout: float = 90.0,
        private: bool = False,
    ) -> None:
        self.cfg = cfg
        self.profile = paths.profile_name
        settings = profile_settings(cfg, self.profile)
        # Private: tabs in a browser context of their own (see the module text).
        self.private = private
        self.context: Optional[str] = None
        self.scripts_off = False
        self.viewport: Optional[dict[str, Any]] = None
        self.openers: dict[str, str] = {}
        self.holding = Holding(cfg, paths)
        # Running download → when its progress was last written.
        self.running: dict[str, float] = {}
        #: Answers held while a file shown in the tab is fetched again.
        self.fetching: Optional[asyncio.Queue[dict[str, Any]]] = None
        self._tasks: set[asyncio.Task] = set()
        self.paths = paths
        self._send = send
        self._receive = receive
        self.start_url = safe_url(start_url) or ""
        self.start_timeout = start_timeout
        self.viewer = uuid.uuid4().hex[:12]
        self.idle_s = float(settings.live_idle_s)
        self.quality = max(1, min(100, int(settings.live_quality)))
        self.activity = time.time()
        self.cdp: Optional[Cdp] = None
        self.target: Optional[str] = None
        self.session: Optional[str] = None
        self.tabs: dict[str, dict[str, Any]] = {}
        self.ended = asyncio.Event()
        self.end_reason = ""
        self._send_lock = asyncio.Lock()
        self._attach_lock = asyncio.Lock()

    # ── Plumbing ─────────────────────────────────────────────────────────
    async def send(self, msg: dict[str, Any]) -> None:
        if self.ended.is_set() and msg.get("type") != "ended":
            return
        async with self._send_lock:
            try:
                await self._send(msg)
            except Exception:  # noqa: BLE001 — the viewer left
                self.end("gone")

    async def _error(self, message: str) -> None:
        await self.send({"type": "error", "message": message})

    def _spawn(self, work: Awaitable[Any]) -> None:
        """Run something slow beside the input, so clicks keep flowing."""

        async def guarded() -> None:
            try:
                await work
            except (CdpError, asyncio.TimeoutError) as exc:
                logger.debug("live view: %s", exc)
            except Exception:  # noqa: BLE001 — never ends the session
                logger.warning("live view: background step failed", exc_info=True)

        task = asyncio.create_task(guarded())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def end(self, reason: str) -> None:
        if not self.ended.is_set():
            self.end_reason = reason
            self.ended.set()

    async def _heartbeat(self) -> None:
        while not self.ended.is_set():
            await asyncio.to_thread(write_want, self.paths, self.viewer, self.activity)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.ended.wait(), HEARTBEAT_S)

    async def _idle_watch(self) -> None:
        tick = max(0.05, min(1.0, self.idle_s / 4))
        while not self.ended.is_set():
            if time.time() - self.activity > self.idle_s:
                self.end("idle")
                return
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.ended.wait(), tick)

    async def _wait_port(self, announce: bool = True) -> dict[str, Any]:
        deadline = time.monotonic() + self.start_timeout
        told = not announce
        while time.monotonic() < deadline and not self.ended.is_set():
            info = await asyncio.to_thread(read_port, self.paths)
            if info.get("ws_url") and is_local_ws(str(info["ws_url"])):
                return info
            if not told:
                await self.send({"type": "status", "state": "starting"})
                told = True
            await asyncio.sleep(0.25)
        return {}

    # ── DevTools events ──────────────────────────────────────────────────
    async def _on_event(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "Page.screencastFrame":
            if msg.get("sessionId") != self.session or not self.cdp:
                return
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self.cdp.send(
                    "Page.screencastFrameAck",
                    {"sessionId": params.get("sessionId")},
                    session=self.session,
                    timeout=5,
                )
            await self.send(
                {"type": "frame", "data": params.get("data") or "", "meta": params.get("metadata")}
            )
        elif method in ("Target.targetCreated", "Target.targetInfoChanged"):
            info = params.get("targetInfo") or {}
            if self._mine(info):
                tid = info["targetId"]
                if self.scripts_off and info.get("openerId") and tid not in self.tabs:
                    return  # a held popup, about to be closed (see _guard)
                fresh = tid not in self.tabs
                self.tabs[tid] = info
                await self._send_tabs()
                opener = str(info.get("openerId") or "")
                if fresh and opener and opener == self.target:
                    # A link that opens a new tab: go there, as a browser does.
                    self.openers[tid] = opener
                    self._spawn(self._follow(tid, opener))
            elif info.get("targetId") in self.tabs:
                self.tabs.pop(info["targetId"], None)
                await self._send_tabs()
        elif method == "Target.targetDestroyed":
            tid = str(params.get("targetId") or "")
            if self.tabs.pop(tid, None) is not None:
                await self._send_tabs()
                back = self.openers.pop(tid, "")
                if tid == self.target:
                    if back in self.tabs:
                        await self._attach(back)
                    else:
                        await self._attach_any()
        elif method == "Target.detachedFromTarget":
            if params.get("sessionId") == self.session:
                self.session = None
        elif method == "Target.attachedToTarget":
            await self._guard(params)
        elif method == "Page.windowOpen":
            if self.scripts_off and msg.get("sessionId") == self.session:
                url = safe_url(str(params.get("url") or ""))
                if url and not refused(url, self.profile):
                    self._spawn(self._new_tab(url, opener=self.target or ""))
        elif method in ("Page.frameStartedLoading", "Page.frameStoppedLoading"):
            # The main frame has the id of its tab.
            if msg.get("sessionId") == self.session and params.get("frameId") == self.target:
                await self.send({"type": "loading", "on": method.endswith("StartedLoading")})
                if method.endswith("StoppedLoading") and self.target:
                    self._spawn(self._refresh_tab(self.target))
        elif method == "Fetch.requestPaused":
            if self.fetching is not None:
                self.fetching.put_nowait(params)
        elif method == "Browser.downloadWillBegin":
            await self._download_begins(params)
        elif method == "Browser.downloadProgress":
            await self._download_moves(params)

    async def _refresh_tab(self, tid: str) -> None:
        """A title that arrives after the page started is not always announced."""
        if self.cdp is None:
            return
        with contextlib.suppress(CdpError, asyncio.TimeoutError):
            got = await self.cdp.send("Target.getTargetInfo", {"targetId": tid}, timeout=5)
            info = got.get("targetInfo") or {}
            if tid in self.tabs and info and info != self.tabs[tid]:
                self.tabs[tid] = info
                await self._send_tabs()

    def _mine(self, info: dict[str, Any]) -> bool:
        """A tab this viewer may see."""
        return _is_user_page(info) and (
            not self.private or info.get("browserContextId") == self.context
        )

    # ── Scripts off (private viewers) ────────────────────────────────────
    async def _guard(self, params: dict[str, Any]) -> None:
        """Scripts off: Chromium holds every new page and frame for us.

        - Pawn's own tabs are let go untouched.
        - A tab opened by a page is closed while it is still held. Letting it
          go would race: it may load before "scripts off" reaches it. Its
          address opens in a tab made here instead (``Page.windowOpen``).
        - A frame is let go with its scripts off. One that cannot be, stays held.
        """
        if not self.scripts_off or self.cdp is None:
            return
        session = str(params.get("sessionId") or "")
        info = params.get("targetInfo") or {}
        if info.get("browserContextId") != self.context:
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self.cdp.send("Runtime.runIfWaitingForDebugger", session=session, timeout=5)
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self.cdp.send("Target.detachFromTarget", {"sessionId": session}, timeout=5)
            return
        if info.get("type") == "page" and info.get("openerId"):
            if info.get("targetId") not in self.tabs:
                with contextlib.suppress(CdpError, asyncio.TimeoutError):
                    await self.cdp.send(
                        "Target.closeTarget", {"targetId": info["targetId"]}, timeout=5
                    )
            return
        if info.get("type") in ("page", "iframe"):  # anything else needs scripts
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self._mute(session)

    async def _mute(self, session: str) -> None:
        """Scripts off, then go. A held page answers only once it is let go, and
        Chromium runs a session's commands in order: send them all, then wait."""
        assert self.cdp is not None
        sends = [
            self.cdp.send(method, params, session=session, timeout=5)
            for method, params in (
                ("Emulation.setScriptExecutionDisabled", {"value": True}),
                ("Target.setAutoAttach", _AUTO_ATTACH),
                ("Runtime.runIfWaitingForDebugger", {}),
            )
        ]
        for result in await asyncio.gather(*sends, return_exceptions=True):
            if isinstance(result, BaseException):
                raise result

    async def _watch_new_pages(self, on: bool) -> None:
        assert self.cdp is not None
        await self.cdp.send(
            "Target.setAutoAttach",
            (
                {**_AUTO_ATTACH, "filter": [{"type": "page"}]}
                if on
                else {"autoAttach": False, "waitForDebuggerOnStart": False, "flatten": True}
            ),
        )

    async def _set_scripts(self, on: bool) -> None:
        if not self.private or self.cdp is None:
            await self._error("Scripts can only be blocked in a private session.")
            return
        off = not on
        if off != self.scripts_off:
            self.scripts_off = off
            await self._watch_new_pages(off)
            if self.session and off:
                await self._mute(self.session)
            elif self.session:
                await self.cdp.send(
                    "Emulation.setScriptExecutionDisabled", {"value": False}, session=self.session
                )
                await self.cdp.send(
                    "Target.setAutoAttach",
                    {"autoAttach": False, "waitForDebuggerOnStart": False, "flatten": True},
                    session=self.session,
                )
            if self.session:
                await self.cdp.send("Page.reload", session=self.session)
        await self._send_live()

    # ── Private context ──────────────────────────────────────────────────
    async def _open_context(self) -> None:
        """The viewer's own cookies and storage; gone when it disconnects."""
        assert self.cdp is not None
        if self.private:
            res = await self.cdp.send("Target.createBrowserContext", {"disposeOnDetach": True})
            self.context = str(res.get("browserContextId") or "")
            if not self.context:
                raise CdpError("no private session")
        folder = await asyncio.to_thread(self.holding.ready_dir)
        await self.cdp.send(
            "Browser.setDownloadBehavior",
            {
                "behavior": "allowAndName",
                "downloadPath": str(folder),
                "eventsEnabled": True,
                **({"browserContextId": self.context} if self.context else {}),
            },
        )

    async def _new_identity(self) -> None:
        from pawn_server.core.browser.tor import TorError, new_circuits  # noqa: PLC0415

        if not self.private or self.cdp is None:
            await self._error("New identity works in a private session.")
            return
        old, self.context = self.context, None
        self.tabs, self.openers, self.target, self.session = {}, {}, None, None
        await self._send_tabs()
        if old:
            await self.cdp.send("Target.disposeBrowserContext", {"browserContextId": old})
        circuits = False
        if self.profile == TOR:
            try:
                circuits = await asyncio.to_thread(new_circuits, self.cfg)
            except (TorError, OSError) as exc:
                logger.warning("live view: no new Tor circuits: %s", exc)
        await self._open_context()
        await self._new_tab("about:blank")
        await self.send({"type": "identity", "circuits": circuits})

    # ── Downloads ────────────────────────────────────────────────────────
    async def _send_downloads(self) -> None:
        items = await asyncio.to_thread(self.holding.list)
        await self.send({"type": "downloads", "items": items})

    async def _cancel_download(self, guid: str) -> None:
        assert self.cdp is not None
        with contextlib.suppress(CdpError, asyncio.TimeoutError):
            await self.cdp.send(
                "Browser.cancelDownload",
                {"guid": guid, **({"browserContextId": self.context} if self.context else {})},
                timeout=5,
            )

    async def _from_this_viewer(self, frame: str) -> bool:
        """In the shared profile Pawn has tabs too, and Pawn does not download:
        only the tab the user has in front, or one it opened, may."""
        if self.private or frame == self.target or self.openers.get(frame):
            return True
        if not self.session or self.cdp is None:
            return False
        try:
            tree = await self.cdp.send("Page.getFrameTree", session=self.session, timeout=5)
        except (CdpError, asyncio.TimeoutError):
            return False
        todo = [tree.get("frameTree") or {}]
        while todo:
            node = todo.pop()
            if (node.get("frame") or {}).get("id") == frame:
                return True
            todo += node.get("childFrames") or []
        return False

    async def _download_begins(self, params: dict[str, Any]) -> None:
        guid = str(params.get("guid") or "")
        if not await self._from_this_viewer(str(params.get("frameId") or "")):
            await self._cancel_download(guid)
            return
        why = await asyncio.to_thread(self.holding.refusal)
        if why:
            await self._cancel_download(guid)
            await self._error(why)
            return
        await asyncio.to_thread(
            self.holding.start,
            guid,
            str(params.get("url") or ""),
            str(params.get("suggestedFilename") or ""),
        )
        self.running[guid] = 0.0
        await self._send_downloads()

    async def _download_moves(self, params: dict[str, Any]) -> None:
        guid = str(params.get("guid") or "")
        if guid not in self.running:
            return
        self.activity = time.time()  # a long download keeps the session open
        received, total = params.get("receivedBytes") or 0, params.get("totalBytes") or 0
        state = params.get("state")
        if state == "completed":
            self.running.pop(guid)
            await asyncio.to_thread(self.holding.finish, guid)
        elif state == "canceled":
            self.running.pop(guid)
            await asyncio.to_thread(self.holding.fail, guid, "Cancelled.")
        elif self.holding.too_big(received, total):
            self.running.pop(guid)
            await self._cancel_download(guid)
            await asyncio.to_thread(self.holding.fail, guid, self.holding.limit_text())
        elif time.time() - self.running[guid] >= 1.0:
            self.running[guid] = time.time()
            await asyncio.to_thread(self.holding.progress, guid, received, total)
        else:
            return
        await self._send_downloads()

    async def _drop_running(self) -> None:
        for guid in list(self.running):
            self.running.pop(guid)
            if self.cdp is not None and not self.cdp.closed.is_set():
                await self._cancel_download(guid)
            with contextlib.suppress(DownloadError, OSError):
                await asyncio.to_thread(
                    self.holding.fail, guid, "Interrupted: the browser tab was closed."
                )

    async def _save_page(self) -> None:
        """The page in front, as it stands, into the Library."""
        assert self.cdp is not None
        info = self.tabs.get(self.target or "") or {}
        url = str(info.get("url") or "")
        if not self.session or not url.startswith(("http://", "https://")):
            await self._error("Open a page first.")
            return
        tree = await self.cdp.send("Page.getResourceTree", session=self.session)
        frame = (tree.get("frameTree") or {}).get("frame") or {}
        if frame.get("unreachableUrl"):  # Chromium's own error page
            await self._error("Not saved: this page did not open.")
            return
        if not _is_text(str(frame.get("mimeType") or "")):
            await self._fetch_file(url)
            return
        # Not with a script: they may be off.
        doc = await self.cdp.send("DOM.getDocument", {"depth": 0}, session=self.session)
        got = await self.cdp.send(
            "DOM.getOuterHTML",
            {"nodeId": (doc.get("root") or {}).get("nodeId")},
            session=self.session,
            timeout=30,
        )
        try:
            item, created = await asyncio.to_thread(
                save_page_html,
                self.cfg,
                url,
                str(got.get("outerHTML") or ""),
                str(info.get("title") or ""),
                self.profile,
            )
        except Exception as exc:  # noqa: BLE001 — told to the user
            logger.info("live view: page not saved: %s", exc)
            await self._error(f"Not saved: {exc}")
            return
        await self.send(
            {
                "type": "saved",
                "item": {"id": item["id"], "title": item["title"]},
                "created": created,
            }
        )

    async def _fetch_file(self, url: str) -> None:
        """A PDF, a song or a picture shown in the tab: load it again, this time
        as a download. The page stays where it is."""
        assert self.cdp is not None and self.session
        session = self.session
        answers = self.fetching = asyncio.Queue()
        pattern = {"urlPattern": "*", "resourceType": "Document", "requestStage": "Response"}
        await self.cdp.send("Fetch.enable", {"patterns": [pattern]}, session=session)
        try:
            # Always a GET: a reload could send a form a second time.
            self._spawn(
                self.cdp.send(
                    "Page.navigate", {"url": url.split("#")[0]}, session=session, timeout=NAVIGATE_S
                )
            )
            async with asyncio.timeout(NAVIGATE_S):
                while True:
                    paused = await answers.get()
                    code = int(paused.get("responseStatusCode") or 0)
                    request = {"requestId": paused["requestId"]}
                    if paused.get("frameId") == self.target and not 300 <= code < 400:
                        break
                    # A frame inside the page, or a redirect: not the file yet.
                    await self.cdp.send("Fetch.continueRequest", request, session=session)
            if code != 200:
                await self.cdp.send(
                    "Fetch.failRequest", {**request, "errorReason": "Aborted"}, session=session
                )
                await self._error(f"Not saved: the site answered {code or 'with an error'}.")
                return
            headers = as_attachment(paused.get("responseHeaders") or [])
            await self.cdp.send(
                "Fetch.continueResponse",
                {**request, "responseCode": code, "responseHeaders": headers},
                session=session,
            )
        except asyncio.TimeoutError:
            await self._error("Not saved: the site did not answer.")
        finally:
            self.fetching = None
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self.cdp.send("Fetch.disable", session=session, timeout=5)

    # ── View ─────────────────────────────────────────────────────────────
    async def _send_live(self) -> None:
        await self.send(
            {
                "type": "status",
                "state": "live",
                "idle_s": self.idle_s,
                "private": self.private,
                "scripts": not self.scripts_off,
            }
        )

    async def _apply_viewport(self, session: str) -> None:
        """Lay pages out for the viewer's screen (a phone), or for the window."""
        assert self.cdp is not None
        if self.viewport:
            await self.cdp.send(
                "Emulation.setDeviceMetricsOverride", self.viewport, session=session, timeout=5
            )
        else:
            await self.cdp.send("Emulation.clearDeviceMetricsOverride", session=session, timeout=5)

    async def _navigate(self, url: str, session: str) -> None:
        assert self.cdp is not None
        res = await self.cdp.send(
            "Page.navigate", {"url": url}, session=session, timeout=NAVIGATE_S
        )
        error = str(res.get("errorText") or "")
        if error and error != "net::ERR_ABORTED":  # a download aborts the navigation
            await self._error(f"The page did not open ({error.removeprefix('net::')}).")

    async def _send_tabs(self) -> None:
        await self.send(
            {
                "type": "tabs",
                "active": self.target,
                "tabs": [
                    {
                        "id": tid,
                        "url": info.get("url") or "",
                        "title": info.get("title") or "",
                        "active": tid == self.target,
                    }
                    for tid, info in self.tabs.items()
                ],
            }
        )

    # ── Tabs ─────────────────────────────────────────────────────────────
    async def _attach(self, target_id: str) -> None:
        assert self.cdp is not None
        async with self._attach_lock:
            if self.session:
                old = self.session
                self.session = None
                with contextlib.suppress(CdpError, asyncio.TimeoutError):
                    await self.cdp.send("Page.stopScreencast", session=old, timeout=5)
                with contextlib.suppress(CdpError, asyncio.TimeoutError):
                    await self.cdp.send("Target.detachFromTarget", {"sessionId": old}, timeout=5)
            res = await self.cdp.send(
                "Target.attachToTarget", {"targetId": target_id, "flatten": True}
            )
            session = str(res.get("sessionId") or "")
            self.target = target_id
            with contextlib.suppress(CdpError, asyncio.TimeoutError):
                await self.cdp.send("Target.activateTarget", {"targetId": target_id}, timeout=5)
            if self.scripts_off:
                await self._mute(session)
            await self.cdp.send("Page.enable", session=session)
            if self.viewport:
                await self._apply_viewport(session)
            self.session = session
            await self.cdp.send(
                "Page.startScreencast",
                {"format": "jpeg", "quality": self.quality, "everyNthFrame": 1},
                session=session,
            )
        await self._send_tabs()

    async def _follow(self, target_id: str, opener: str) -> None:
        """Go to a tab the page opened. One that only starts a download closes
        again at once, perhaps while we attach: then stay where we were."""
        try:
            await self._attach(target_id)
        except (CdpError, asyncio.TimeoutError):
            if self.session is None and opener in self.tabs:
                await self._attach(opener)

    async def _new_tab(self, url: str, *, opener: str = "") -> str:
        assert self.cdp is not None
        later = ""
        if self.scripts_off:
            # Chromium does not hold a tab made here: load the page only once
            # its scripts are off.
            url, later = "about:blank", url
        res = await self.cdp.send(
            "Target.createTarget",
            {
                "url": url or "about:blank",
                **({"browserContextId": self.context} if self.context else {}),
            },
        )
        tid = str(res.get("targetId") or "")
        self.tabs.setdefault(
            tid,
            {
                "targetId": tid,
                "type": "page",
                "url": url,
                "title": "",
                "browserContextId": self.context,
            },
        )
        if opener:
            self.openers[tid] = opener
        await self._attach(tid)
        if later and later != "about:blank" and self.session:
            self._spawn(self._navigate(later, self.session))
        return tid

    async def _attach_any(self) -> None:
        if self.tabs:
            await self._attach(next(iter(self.tabs)))
        else:
            await self._new_tab("about:blank")

    async def _start_cdp(self, ws_url: str) -> None:
        self.cdp = await Cdp.connect(ws_url, self._on_event)
        self.openers = {}
        await self._open_context()
        res = await self.cdp.send("Target.getTargets")
        self.tabs = {t["targetId"]: t for t in res.get("targetInfos") or [] if self._mine(t)}
        await self.cdp.send("Target.setDiscoverTargets", {"discover": True})
        if self.scripts_off:
            await self._watch_new_pages(True)
        if self.start_url:
            existing = next(
                (tid for tid, t in self.tabs.items() if t.get("url") == self.start_url), None
            )
            if existing:
                await self._attach(existing)
            else:
                await self._new_tab(self.start_url)
            self.start_url = ""  # a reconnect keeps the viewer's tab
        elif self.target in self.tabs:
            await self._attach(self.target)
        else:
            await self._attach_any()

    # ── Viewer input ─────────────────────────────────────────────────────
    async def _handle(self, msg: dict[str, Any]) -> None:
        kind = str(msg.get("type") or "")
        if kind in INPUT_TYPES:
            self.activity = time.time()
        if kind == "bye":
            self.end("closed")
            return
        if kind == "ping":
            await self.send({"type": "pong"})
            return
        if self.scripts_off:
            msg = plain_click(msg)
        cdp, session = self.cdp, self.session
        if cdp is None or cdp.closed.is_set():
            return
        try:
            if kind == "mouse" and session:
                await cdp.send("Input.dispatchMouseEvent", mouse_event(msg), session=session)
            elif kind == "wheel" and session:
                await cdp.send(
                    "Input.dispatchMouseEvent",
                    {
                        "type": "mouseWheel",
                        "x": float(msg.get("x") or 0),
                        "y": float(msg.get("y") or 0),
                        "deltaX": float(msg.get("dx") or 0),
                        "deltaY": float(msg.get("dy") or 0),
                        "modifiers": int(msg.get("modifiers") or 0),
                    },
                    session=session,
                )
            elif kind == "key" and session:
                await cdp.send("Input.dispatchKeyEvent", key_event(msg), session=session)
            elif kind == "text" and session:
                text = str(msg.get("text") or "")[:10000]
                if text:
                    await cdp.send("Input.insertText", {"text": text}, session=session)
            elif kind == "navigate" and session:
                url = safe_url(str(msg.get("url") or ""))
                why = refused(url, self.profile) if url else "Only http(s) addresses open here."
                if not url or why:
                    await self._error(why)
                    return
                self._spawn(self._navigate(url, session))
            elif kind == "reload" and session:
                await cdp.send("Page.reload", session=session)
            elif kind in ("back", "forward") and session:
                hist = await cdp.send("Page.getNavigationHistory", session=session)
                idx = int(hist.get("currentIndex") or 0) + (-1 if kind == "back" else 1)
                entries = hist.get("entries") or []
                if 0 <= idx < len(entries):
                    await cdp.send(
                        "Page.navigateToHistoryEntry",
                        {"entryId": entries[idx]["id"]},
                        session=session,
                    )
            elif kind == "select":
                tid = str(msg.get("tab") or "")
                if tid in self.tabs and tid != self.target:
                    await self._attach(tid)
            elif kind == "new_tab":
                raw = str(msg.get("url") or "")
                url = safe_url(raw) if raw else "about:blank"
                why = refused(url, self.profile) if url else "Only http(s) addresses open here."
                if not url or why:
                    await self._error(why)
                    return
                await self._new_tab(url)
            elif kind == "close_tab":
                tid = str(msg.get("tab") or "")
                if tid in self.tabs:
                    await cdp.send("Target.closeTarget", {"targetId": tid})
            elif kind == "stop" and session:
                await cdp.send("Page.stopLoading", session=session)
            elif kind == "viewport":
                self.viewport = viewport_of(msg)
                if session:
                    await self._apply_viewport(session)
            elif kind == "new_identity":
                await self._new_identity()
            elif kind == "scripts":
                await self._set_scripts(bool(msg.get("on")))
            elif kind == "save_page":
                self._spawn(self._save_page())
            elif kind == "cancel_download":
                if str(msg.get("id") or "") in self.running:
                    await self._cancel_download(str(msg["id"]))
        except (CdpError, asyncio.TimeoutError, KeyError, ValueError, TypeError) as exc:
            logger.debug("live view: %s failed: %s", kind, exc)

    async def _reader(self) -> None:
        while not self.ended.is_set():
            try:
                msg = await self._receive()
            except Exception:  # noqa: BLE001 — disconnect
                self.end("gone")
                return
            if isinstance(msg, dict):
                try:
                    await self._handle(msg)
                except Exception:  # noqa: BLE001 — one bad message never ends the session
                    logger.warning("live view: %s failed", msg.get("type"), exc_info=True)

    # ── Run ──────────────────────────────────────────────────────────────
    async def run(self) -> str:
        """Serve the viewer until it leaves, goes idle or the browser stays away."""
        tasks = [
            asyncio.create_task(self._heartbeat()),
            asyncio.create_task(self._idle_watch()),
            asyncio.create_task(self._reader()),
        ]
        reconnecting = False
        try:
            while not self.ended.is_set():
                info = await self._wait_port(announce=not reconnecting)
                if self.ended.is_set():
                    break
                if not info:
                    self.end("unavailable")
                    break
                try:
                    await self._start_cdp(str(info["ws_url"]))
                except Exception as exc:  # noqa: BLE001
                    logger.info("live view: cannot attach: %s", exc)
                    if self.cdp:
                        await self.cdp.close()
                        self.cdp = None
                    await asyncio.sleep(1.0)
                    continue
                await self._send_live()
                await self._send_downloads()
                if reconnecting and self.private:
                    await self._error("The browser restarted: your private tabs are gone.")
                assert self.cdp is not None
                closed = asyncio.create_task(self.cdp.closed.wait())
                ended = asyncio.create_task(self.ended.wait())
                await asyncio.wait({closed, ended}, return_when=asyncio.FIRST_COMPLETED)
                closed.cancel()
                ended.cancel()
                if not self.ended.is_set():
                    # Chromium restarted under us; wait for the new port file.
                    await self.send({"type": "status", "state": "reconnecting"})
                    reconnecting = True
                    await self.cdp.close()
                    self.cdp = None
                    self.session = None
                    self.context = None
                    await self._drop_running()
                    await asyncio.to_thread(clear_stale_port, self.paths, str(info["ws_url"]))
        finally:
            self.end(self.end_reason or "closed")
            for task in list(self._tasks):
                task.cancel()
            await self._drop_running()
            if self.cdp is not None:
                if self.context:
                    # Also done by Chromium itself once this connection closes.
                    with contextlib.suppress(Exception):
                        await self.cdp.send(
                            "Target.disposeBrowserContext",
                            {"browserContextId": self.context},
                            timeout=3,
                        )
                    self.session = None
                if self.session:
                    with contextlib.suppress(Exception):
                        await self.cdp.send("Page.stopScreencast", session=self.session, timeout=3)
                await self.cdp.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.to_thread(clear_want, self.paths, self.viewer)
            await self.send({"type": "ended", "reason": self.end_reason})
        return self.end_reason


def _is_text(mime: str) -> bool:
    """A page to keep as an article (not a PDF, a song or a picture)."""
    mime = mime.lower()
    return not mime or mime.startswith("text/") or "html" in mime or mime.endswith(("json", "xml"))


def as_attachment(headers: list[dict[str, str]]) -> list[dict[str, str]]:
    """*headers* telling Chromium to download the answer, keeping its file name."""
    kept, params = [], ""
    for header in headers:
        if str(header.get("name") or "").lower() == "content-disposition":
            _, sep, rest = str(header.get("value") or "").partition(";")
            params = sep + rest
        else:
            kept.append(header)
    return [*kept, {"name": "Content-Disposition", "value": f"attachment{params}"}]


def viewport_of(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """``Emulation.setDeviceMetricsOverride`` params; None → the browser's window."""
    try:
        width, height = int(msg.get("width") or 0), int(msg.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return {
        "width": max(280, min(1920, width)),
        "height": max(280, min(1920, height)),
        "deviceScaleFactor": 2,
        "mobile": True,
    }


def save_page_html(
    cfg: Any, url: str, html: str, title: str, profile: str
) -> tuple[dict[str, Any], bool]:
    """Save a page the user is looking at as a Library article."""
    from pawn_server.core import library, link_preview  # noqa: PLC0415

    read = link_preview.read_supplied(url, html=html, title=title)
    if profile == TOR:
        read = link_preview.without_remote(read)
    origin = {"kind": "browser", "via": "tor" if profile == TOR else "web"}
    item, created = library.save(cfg, read, origin=origin)
    if cfg.library.auto_enrich and (created or item["enrich_status"] in ("pending", "failed")):
        threading.Thread(
            target=library.enrich, args=(cfg, item["id"]), name="library-enrich", daemon=True
        ).start()
    return item, created


def clear_stale_port(paths: BrowserPaths, ws_url: str) -> None:
    """Forget a port file that still names a connection that just closed."""
    if read_port(paths).get("ws_url") == ws_url:
        clear_port(paths)


# ── Hub: one viewer per browser ─────────────────────────────────────────────

_viewers: dict[str, LiveSession] = {}


def current(profile: str = SERVER) -> Optional[LiveSession]:
    session = _viewers.get(profile)
    return session if session is not None and not session.ended.is_set() else None


async def serve_viewer(session: LiveSession) -> str:
    """Run *session*, replacing any other viewer of that browser (it has one screen)."""
    old = current(session.profile)
    if old is not None:
        old.end("replaced")
    _viewers[session.profile] = session
    try:
        return await session.run()
    finally:
        if _viewers.get(session.profile) is session:
            del _viewers[session.profile]


def check_token(cfg: Any, token: str) -> bool:
    expected = str(getattr(cfg, "api_token", "") or "")
    if not expected:
        return True
    return hmac.compare_digest(expected.encode(), (token or "").encode())
