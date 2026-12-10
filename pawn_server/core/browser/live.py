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
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from pawn_server.core.browser.paths import BrowserPaths

logger = logging.getLogger(__name__)

MODES = ("on_demand", "always", "off")
#: A viewer heartbeat older than this no longer holds the port open.
WANT_STALE_S = 20.0
#: How often the viewer side refreshes ``want.json``.
HEARTBEAT_S = 5.0


def live_mode(cfg: Any) -> str:
    mode = str(getattr(cfg.browse.server, "live_view", "on_demand") or "off").strip().lower()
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
    mode = live_mode(cfg)
    if mode == "always":
        return True
    if mode != "on_demand":
        return False
    now = time.time() if now is None else now
    want = read_want(paths)
    heartbeat = float(want.get("heartbeat") or 0)
    activity = float(want.get("activity") or heartbeat)
    idle = float(cfg.browse.server.live_idle_s)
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
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(CdpError(str(msg["error"].get("message") or msg)))
                        else:
                            fut.set_result(msg.get("result") or {})
                elif "method" in msg:
                    self._events.put_nowait(msg)
        except Exception as exc:  # noqa: BLE001 — connection closed
            logger.debug("live view: DevTools connection closed: %s", exc)
        finally:
            self.closed.set()
            for fut in self._waiting.values():
                if not fut.done():
                    fut.set_exception(CdpError("the browser connection closed"))
            self._waiting.clear()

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
        url = f"https://{url}"  # a bare host (or host:port)
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    return url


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
}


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
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self._send = send
        self._receive = receive
        self.start_url = safe_url(start_url) or ""
        self.start_timeout = start_timeout
        self.viewer = uuid.uuid4().hex[:12]
        self.idle_s = float(cfg.browse.server.live_idle_s)
        self.quality = max(1, min(100, int(cfg.browse.server.live_quality)))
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
            if _is_user_page(info):
                self.tabs[info["targetId"]] = info
                await self._send_tabs()
            elif info.get("targetId") in self.tabs:
                self.tabs.pop(info["targetId"], None)
                await self._send_tabs()
        elif method == "Target.targetDestroyed":
            tid = str(params.get("targetId") or "")
            if self.tabs.pop(tid, None) is not None:
                await self._send_tabs()
                if tid == self.target:
                    await self._attach_any()
        elif method == "Target.detachedFromTarget":
            if params.get("sessionId") == self.session:
                self.session = None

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
            await self.cdp.send("Page.enable", session=session)
            self.session = session
            await self.cdp.send(
                "Page.startScreencast",
                {"format": "jpeg", "quality": self.quality, "everyNthFrame": 1},
                session=session,
            )
        await self._send_tabs()

    async def _new_tab(self, url: str) -> str:
        assert self.cdp is not None
        res = await self.cdp.send("Target.createTarget", {"url": url or "about:blank"})
        tid = str(res.get("targetId") or "")
        self.tabs.setdefault(tid, {"targetId": tid, "type": "page", "url": url, "title": ""})
        await self._attach(tid)
        return tid

    async def _attach_any(self) -> None:
        if self.tabs:
            await self._attach(next(iter(self.tabs)))
        else:
            await self._new_tab("about:blank")

    async def _start_cdp(self, ws_url: str) -> None:
        self.cdp = await Cdp.connect(ws_url, self._on_event)
        res = await self.cdp.send("Target.getTargets")
        self.tabs = {t["targetId"]: t for t in res.get("targetInfos") or [] if _is_user_page(t)}
        await self.cdp.send("Target.setDiscoverTargets", {"discover": True})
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
                if not url:
                    await self.send(
                        {"type": "error", "message": "Only http(s) addresses open here."}
                    )
                    return
                await cdp.send("Page.navigate", {"url": url}, session=session)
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
                if url:
                    await self._new_tab(url)
            elif kind == "close_tab":
                tid = str(msg.get("tab") or "")
                if tid in self.tabs:
                    await cdp.send("Target.closeTarget", {"targetId": tid})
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
                await self.send({"type": "status", "state": "live", "idle_s": self.idle_s})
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
                    await asyncio.to_thread(clear_stale_port, self.paths, str(info["ws_url"]))
        finally:
            self.end(self.end_reason or "closed")
            if self.cdp is not None:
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


def clear_stale_port(paths: BrowserPaths, ws_url: str) -> None:
    """Forget a port file that still names a connection that just closed."""
    if read_port(paths).get("ws_url") == ws_url:
        clear_port(paths)


# ── Hub: one viewer at a time ───────────────────────────────────────────────

_current: Optional[LiveSession] = None


def current() -> Optional[LiveSession]:
    return _current if _current is not None and not _current.ended.is_set() else None


async def serve_viewer(session: LiveSession) -> str:
    """Run *session*, replacing any other viewer (the server browser has one screen)."""
    global _current
    old = current()
    if old is not None:
        old.end("replaced")
    _current = session
    try:
        return await session.run()
    finally:
        if _current is session:
            _current = None


def check_token(cfg: Any, token: str) -> bool:
    expected = str(getattr(cfg, "api_token", "") or "")
    if not expected:
        return True
    return hmac.compare_digest(expected.encode(), (token or "").encode())
