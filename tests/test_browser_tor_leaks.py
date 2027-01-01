"""What really leaves the machine when a page tries to get around Tor.

Chromium ignores switches it does not know, so checking the command line is not
enough: a renamed switch once let WebRTC send packets directly. This starts the
installed Chromium as ``TorRuntime`` does, in a network namespace whose only
way out is a dummy card that is recorded. Tor itself is not running there.

    PAWN_TOR_LEAK_TEST=1 pytest --no-cov tests/test_browser_tor_leaks.py

Run it after every Chromium update. Needs ``pawn-server browser setup`` and
unprivileged user namespaces.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("PAWN_TOR_LEAK_TEST"), reason="set PAWN_TOR_LEAK_TEST=1 (needs Chromium)"
)

REPO = Path(__file__).resolve().parents[1]
CARD = (
    "ip link set lo up",
    "ip link add d0 type dummy",
    "ip addr add 10.9.9.2/24 dev d0",
    "ip link set d0 up",
    "ip route add default via 10.9.9.1 dev d0",
    "ip neigh add 10.9.9.1 lladdr 02:00:00:00:00:01 dev d0",
)
PAGE = """<link rel=dns-prefetch href=//leak1.example.com><link rel=preconnect href=https://1.1.1.1>
<img src=http://leak2.example.com/a><script>
fetch('http://93.184.215.14/').catch(()=>{}); new WebSocket('ws://leak3.example.com/');
try { new WebTransport('https://1.0.0.1/').ready.catch(()=>{}) } catch {}
const r = new RTCPeerConnection({iceServers: [{urls: 'stun:stun.l.google.com:19302'},
  {urls: 'stun:8.8.8.8:3478'}, {urls: 'turn:9.9.9.9:3478?transport=tcp', username: 'u', credential: 'p'}]});
r.createDataChannel('x'); r.createOffer().then(o => r.setLocalDescription(o));
</script>"""


def _record(seen: set[str]) -> None:
    """Every IPv4 packet on the dummy card, and any DNS question, as text."""
    names = {6: "tcp", 17: "udp"}
    with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3)) as raw:
        while True:
            data, where = raw.recvfrom(2048)
            if where[1] != 0x0800 or len(data) < 38:
                continue
            ip = data[14:]
            port = struct.unpack("!H", ip[(ip[0] & 15) * 4 + 2 :][:2])[0]
            host = socket.inet_ntoa(ip[16:20])
            local = host.startswith("224.")  # discovery inside the home network
            if ip[9] in names and not local and (where[0] != "lo" or port == 53):
                seen.add(f"{names[ip[9]]} {host}:{port}")


async def _visit(port: int, private: bool) -> list[str]:
    from pawn_server.core.browser.live import Cdp, browser_ws_url

    async def ignore(_msg: dict) -> None:
        return None

    cdp = await Cdp.connect(browser_ws_url(port), ignore)
    where = {}
    if private:
        made = await cdp.send("Target.createBrowserContext", {"disposeOnDetach": True})
        where = {"browserContextId": made["browserContextId"]}
    tab = await cdp.send("Target.createTarget", {"url": "about:blank", **where})
    got = await cdp.send("Target.attachToTarget", {"targetId": tab["targetId"], "flatten": True})
    session, errors = got["sessionId"], []
    for url in ("https://example.com/", "http://127.0.0.1:1234/"):
        try:
            res = await cdp.send("Page.navigate", {"url": url}, session=session, timeout=4)
            errors.append(str(res.get("errorText") or ""))
        except asyncio.TimeoutError:  # no answer to a DNS question it was free to ask
            errors.append("timeout")
    await cdp.send("Page.navigate", {"url": f"data:text/html,{quote(PAGE)}"}, session=session)
    await asyncio.sleep(5)
    await cdp.close()
    return errors


def _inside(root: Path, protected: bool, private: bool) -> dict:
    """Runs in the namespace (see the bottom of this file)."""
    from pawn_agent.utils.config import load_config
    from pawn_server.core.browser.downloads import refuse_by_default
    from pawn_server.core.browser.live import free_port
    from pawn_server.core.browser.paths import TOR, BrowserPaths
    from pawn_server.core.browser.tor import TorRuntime

    for line in CARD:
        subprocess.run(line.split(), check=True)
    cfg = load_config(None)
    runtime = TorRuntime(BrowserPaths.from_cfg(cfg, TOR), cfg.browse.tor)
    port = free_port()
    argv = [
        f"--user-data-dir={root}" if a.startswith("--user-data-dir") else a
        for a in runtime.chrome_argv(debug_port=port)
    ]
    if protected:
        scratch = BrowserPaths(root.parent, TOR)
        assert scratch.profile == root
        refuse_by_default(scratch)
    else:
        argv = [a for a in argv if a not in runtime.network_args()] + ["--password-store=basic"]
    seen: set[str] = set()
    threading.Thread(target=_record, args=(seen,), daemon=True).start()
    # Chromium's own sandbox cannot be set up inside this one.
    chrome = subprocess.Popen(
        [*argv, "--no-sandbox"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        errors = asyncio.run(_visit(port, private))
    finally:
        os.killpg(chrome.pid, signal.SIGTERM)
        chrome.wait(10)
        time.sleep(0.3)
    return {"errors": errors, "seen": sorted(seen)}


def _run(tmp_path: Path, protected: bool, private: bool) -> dict:
    args = [str(tmp_path / "profile"), str(int(protected)), str(int(private))]
    out = subprocess.run(
        ["unshare", "-rn", sys.executable, __file__, *args],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("private", [True, False])
def test_nothing_leaves_when_tor_is_gone(tmp_path: Path, private: bool) -> None:
    result = _run(tmp_path, protected=True, private=private)
    assert result["seen"] == []
    assert all("PROXY" in e for e in result["errors"])


def test_the_recorder_sees_an_unprotected_browser(tmp_path: Path) -> None:
    seen = " ".join(_run(tmp_path, protected=False, private=True)["seen"])
    assert ":53" in seen and "8.8.8.8:3478" in seen and "93.184.215.14:80" in seen


if __name__ == "__main__":
    print(json.dumps(_inside(Path(sys.argv[1]), sys.argv[2] == "1", sys.argv[3] == "1")))
