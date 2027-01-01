"""``pawn-server browser setup``: install and pair the server browser headlessly.

Steps (each skipped when already done, unless forced):

1. Browse: ``npm install @opencode/browse`` into ``{dir}/browse-npm``.
2. Chromium: Chrome for Testing (accepts ``--load-extension``, unlike Google
   Chrome) into ``{dir}/chrome``.
3. Extension: the Web Store ``.crx``, unpacked with the store key so the relay
   accepts it (:mod:`.crx`).
4. Pairing: start the relay and Chromium with a localhost DevTools port, run
   ``browse pair``, type the code into the extension's onboarding page over
   DevTools, then stop Chromium (the worker restarts it without that port).

Proven by the spike in docs/plans/BROWSE.md §9.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

from pawn_server.core.browser.crx import unpack_with_key
from pawn_server.core.browser.paths import BROWSE_PACKAGE, EXTENSION_ID, TOR, BrowserPaths
from pawn_server.core.browser.runtime import BrowserRuntime

CFT_INDEX = (
    "https://googlechromelabs.github.io/chrome-for-testing/"
    "last-known-good-versions-with-downloads.json"
)
CRX_URL = (
    "https://clients2.google.com/service/update2/crx?response=redirect"
    "&prodversion={major}&acceptformat=crx2,crx3&x=id%3D{ext_id}%26uc"
)

Log = Callable[[str], None]


class SetupError(RuntimeError):
    pass


def _download(url: str, *, timeout: float = 300.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pawn-server-browser-setup"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 — fixed hosts
        return bytes(response.read())


def extract_zip(data: bytes, dest: Path) -> None:
    """Extract keeping Unix permissions (``zipfile`` drops the exec bit)."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = dest.resolve()
        for info in archive.infolist():
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(root)):
                raise SetupError(f"unsafe path in archive: {info.filename}")
            archive.extract(info, dest)
            mode = (info.external_attr >> 16) & 0o777
            if mode and not info.is_dir():
                os.chmod(target, mode)


# ── Steps ─────────────────────────────────────────────────────────────────


def install_browse(paths: BrowserPaths, *, version: str = "latest", log: Log = print) -> str:
    npm = shutil.which("npm")
    if not npm:
        raise SetupError("npm is required to install Browse (Node.js >= 22)")
    paths.npm_dir.mkdir(parents=True, exist_ok=True)
    log(f"Installing {BROWSE_PACKAGE}@{version} …")
    proc = subprocess.run(
        [
            npm,
            "install",
            "--prefix",
            str(paths.npm_dir),
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            f"{BROWSE_PACKAGE}@{version}",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0 or not paths.browse_bin.is_file():
        raise SetupError(f"npm install failed: {(proc.stderr or proc.stdout).strip()[-500:]}")
    out = subprocess.run(
        [str(paths.browse_bin), "version"], capture_output=True, text=True, timeout=20
    ).stdout.strip()
    return out.split()[-1] if out else ""


def install_chrome(paths: BrowserPaths, *, log: Log = print) -> str:
    index = json.loads(_download(CFT_INDEX, timeout=60))
    stable = index["channels"]["Stable"]
    url = next(d["url"] for d in stable["downloads"]["chrome"] if d.get("platform") == "linux64")
    log(f"Downloading Chrome for Testing {stable['version']} …")
    data = _download(url)
    if paths.chrome_dir.exists():
        shutil.rmtree(paths.chrome_dir)
    paths.chrome_dir.mkdir(parents=True)
    extract_zip(data, paths.chrome_dir)
    if not paths.chrome_bin.is_file():
        raise SetupError("Chrome for Testing archive has no chrome-linux64/chrome")
    return str(stable["version"])


def install_extension(paths: BrowserPaths, *, chrome_major: str, log: Log = print) -> str:
    log("Downloading the Browse extension from the Chrome Web Store …")
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.crx.write_bytes(
        _download(CRX_URL.format(major=chrome_major or "130", ext_id=EXTENSION_ID), timeout=120)
    )
    return unpack_with_key(paths.crx, paths.extension, EXTENSION_ID)


# ── Pairing ───────────────────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cdp_targets(port: int) -> list[dict[str, Any]]:
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/json/list", timeout=5
    ) as resp:  # noqa: S310
        data = json.loads(resp.read())
    return [t for t in data if isinstance(t, dict)] if isinstance(data, list) else []


def _onboarding_target(port: int, timeout: float = 30.0) -> dict[str, Any]:
    prefix = f"chrome-extension://{EXTENSION_ID}/"
    deadline = time.monotonic() + timeout
    opened = False
    while time.monotonic() < deadline:
        try:
            targets = _cdp_targets(port)
        except OSError:
            time.sleep(0.5)
            continue
        for target in targets:
            url = str(target.get("url") or "")
            if target.get("type") == "page" and url.startswith(prefix) and "onboarding" in url:
                return target
        if not opened and any(str(t.get("url") or "").startswith(prefix) for t in targets):
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/json/new?{prefix}onboarding.html", method="PUT"
            )
            urllib.request.urlopen(request, timeout=5).close()  # noqa: S310
            opened = True
        time.sleep(0.5)
    raise SetupError("the Browse extension did not start in Chromium")


_FILL_CODE = """(async (code, address) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const button = label => [...document.querySelectorAll('button')]
    .find(b => b.innerText.trim() === label);
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  const put = (input, value) => {
    setter.call(input, value);
    input.dispatchEvent(new Event('input', {bubbles: true}));
  };
  if (address) {
    // A relay on a non-default port: the "agent on another computer" form
    // takes its address next to the code.
    const open = button('Connect to it');
    if (!open) return 'no "Connect to it" button on the page';
    open.click();
    await sleep(800);
    const field = [...document.querySelectorAll('label')]
      .find(l => l.innerText.trim() === 'Relay address');
    const input = field && document.getElementById(field.htmlFor) ||
      document.querySelector('input[placeholder*="devbox"]');
    if (!input) return 'no relay address field on the page';
    put(input, address);
  }
  const codeInput = document.querySelector('input[placeholder="XXXX-XXXX"]');
  if (!codeInput) return 'no pairing field on the page';
  put(codeInput, code);
  await sleep(300);
  const submit = button(address ? 'Connect' : 'Pair');
  if (!submit) return 'no submit button on the page';
  submit.click();
  return 'ok';
})(%s, %s)"""


def _enter_code(target: dict[str, Any], code: str, address: Optional[str] = None) -> str:
    """Type the pairing code (and a relay address) into the onboarding page."""
    from websockets.sync.client import connect  # noqa: PLC0415

    with connect(target["webSocketDebuggerUrl"], open_timeout=10) as ws:
        ws.send(
            json.dumps(
                {
                    "id": 1,
                    "method": "Runtime.evaluate",
                    "params": {
                        "expression": _FILL_CODE % (json.dumps(code), json.dumps(address or "")),
                        "awaitPromise": True,
                        "returnByValue": True,
                    },
                }
            )
        )
        while True:
            message = json.loads(ws.recv(timeout=15))
            if message.get("id") == 1:
                result = message.get("result", {}).get("result", {})
                return str(result.get("value") or message.get("error") or result)


def pair(runtime: BrowserRuntime, *, log: Log = print, timeout: float = 120.0) -> None:
    port = _free_port()
    runtime.start_relay()
    runtime.stop_chrome()
    runtime.start_chrome(debug_port=port)
    try:
        if runtime.wait_connected(timeout=8):
            log("The browser is already paired.")
            return
        target = _onboarding_target(port)
        proc = subprocess.Popen(
            [str(runtime.paths.browse_bin), "pair", "--wait-seconds", str(int(timeout))],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=runtime.env(),
        )
        assert proc.stdout is not None
        code: Optional[str] = None
        lines: list[str] = []
        for line in proc.stdout:
            lines.append(line.rstrip())
            if code is None and line.startswith("Pairing code:"):
                code = line.split(":", 1)[1].strip()
                log(f"Pairing with code {code} …")
                relay_port = int(getattr(runtime.cfg, "relay_port", 0) or 0)
                address = f"127.0.0.1:{relay_port}" if relay_port else None
                outcome = _enter_code(target, code, address)
                if outcome != "ok":
                    proc.kill()
                    raise SetupError(f"could not enter the pairing code: {outcome}")
        if proc.wait(timeout=timeout + 10) != 0 or not runtime.wait_connected(timeout=15):
            raise SetupError("pairing failed: " + " | ".join(lines[-3:]))
        log("Paired.")
    finally:
        runtime.stop_chrome()


# ── Orchestration ─────────────────────────────────────────────────────────


def setup_tor(cfg: Any, *, force: bool = False, log: Log = print) -> dict[str, Any]:
    """Install Tor and pair the Tor browser's own profile (docs/BROWSE.md#tor).

    Uses the Browse, Chromium and extension of the server browser, installing
    them first when they are missing. *force* fetches the current Tor and pairs
    again; it does not touch the server browser.
    """
    from pawn_server.core.browser import tor  # noqa: PLC0415

    if BrowserPaths.from_cfg(cfg).missing():
        setup(cfg, log=log)
    paths = BrowserPaths.from_cfg(cfg, TOR)
    paths.root.mkdir(parents=True, exist_ok=True)
    try:
        external = tor.external_socks(cfg.browse.tor) is not None
        if external:
            log("Using your own Tor (browse.tor.external_socks).")
        elif force or not paths.tor_bin.is_file():
            paths.write_state(tor_version=tor.install_tor(paths, log=log))
        state = paths.write_state(external_tor=external)
    except tor.TorError as exc:
        raise SetupError(str(exc)) from exc
    if force or not state.get("paired"):
        runtime = tor.TorRuntime(paths, cfg.browse.tor)
        try:
            log("Connecting to the Tor network …")
            if not runtime.prepare():
                raise SetupError(f"Tor did not connect; see {paths.logs / 'tor.log'}")
            pair(runtime, log=log)
        finally:
            runtime.close()
        state = paths.write_state(paired=True, paired_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return state


def setup(cfg: Any, *, force: bool = False, log: Log = print) -> dict[str, Any]:
    paths = BrowserPaths.from_cfg(cfg)
    paths.root.mkdir(parents=True, exist_ok=True)
    state = paths.read_state()
    if force or not paths.browse_bin.is_file():
        state = paths.write_state(browse_version=install_browse(paths, log=log))
    if force or not paths.chrome_bin.is_file():
        state = paths.write_state(chrome_version=install_chrome(paths, log=log))
    runtime = BrowserRuntime(paths, cfg.browse.server)
    major = (runtime.chrome_version().split(".") or [""])[0]
    if force or not (paths.extension / "manifest.json").is_file():
        state = paths.write_state(
            extension_version=install_extension(paths, chrome_major=major, log=log)
        )
    if force or not state.get("paired"):
        try:
            pair(runtime, log=log)
        finally:
            runtime.stop()
        state = paths.write_state(paired=True, paired_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return state
