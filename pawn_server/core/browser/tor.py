"""The Tor browser (docs/BROWSE.md#tor): Tor itself, and Chromium behind it.

:func:`install_tor` downloads the Tor Project's Expert Bundle and checks its
signature; :class:`TorRuntime` runs ``tor`` next to a Chromium whose only way
out is Tor's SOCKS port. If Tor is down pages fail; nothing goes out directly:

- the proxy applies to every address, loopback included, except the Browse
  relay the extension talks to, so a page cannot reach local services;
- local name resolution is off (Tor resolves names);
- WebRTC may not use UDP outside the proxy, and QUIC is off.

Tor's control port (localhost, cookie authentication) gives the bootstrap
state and new circuits. Its port and cookie are files in ``tor_data``, so the
API process can use them when the worker runs elsewhere.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pawn_server.core.browser.paths import TOR, BrowserPaths, profile_settings
from pawn_server.core.browser.runtime import BrowserRuntime

logger = logging.getLogger(__name__)

RELEASE_URL = "https://aus1.torproject.org/torbrowser/update_3/release/download-linux-x86_64.json"
BUNDLE_URL = "https://dist.torproject.org/torbrowser/{v}/tor-expert-bundle-linux-x86_64-{v}.tar.gz"
#: The Tor Browser Developers key (WKD of torbrowser@torproject.org). Signing
#: subkeys rotate, so the primary key is what is pinned.
KEY_URL = (
    "https://openpgpkey.torproject.org/.well-known/openpgpkey/torproject.org/hu/"
    "kounek7zrdx745qydx6p59t9mqjpuhdf"
)
KEY_FINGERPRINT = "EF6E286DDA85EA2A4BA7DE684E2C6E8793298290"
BOOTSTRAP_TIMEOUT_S = 90.0

Log = Callable[[str], None]


class TorError(RuntimeError):
    pass


# ── Install ───────────────────────────────────────────────────────────────


def verify_signature(bundle: Path, signature: Path, keyring: Path) -> None:
    """Raise :class:`TorError` unless *bundle* is signed by the pinned key."""
    gpgv = shutil.which("gpgv")
    if not gpgv:
        raise TorError("gpgv (GnuPG) is required to check Tor's signature")
    proc = subprocess.run(
        [gpgv, "--status-fd", "1", "--keyring", str(keyring), str(signature), str(bundle)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    status = [ln.split() for ln in proc.stdout.splitlines() if ln.startswith("[GNUPG:] ")]
    kinds = {parts[1] for parts in status}
    # VALIDSIG ends with the primary key's fingerprint.
    signers = {parts[-1] for parts in status if parts[1] == "VALIDSIG"}
    if proc.returncode != 0 or "GOODSIG" not in kinds or signers != {KEY_FINGERPRINT}:
        detail = (proc.stderr or "").strip().splitlines()
        raise TorError(
            "the Tor bundle's signature is not valid; nothing was installed"
            + (f" ({detail[-1]})" if detail else "")
        )


def install_tor(
    paths: BrowserPaths, *, log: Log = print, download: Optional[Callable[..., bytes]] = None
) -> str:
    """Download, verify and unpack the current Tor Expert Bundle; return its version."""
    from pawn_server.core.browser import install  # noqa: PLC0415

    fetch: Callable[..., bytes] = download or install._download
    version = str(json.loads(fetch(RELEASE_URL, timeout=60)).get("version") or "")
    if not re.fullmatch(r"\d+(\.\d+){1,3}", version):
        raise TorError(f"unexpected Tor release version {version!r}")
    url = BUNDLE_URL.format(v=version)
    log(f"Downloading Tor Expert Bundle {version} …")
    paths.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.root, prefix=".tor-") as tmp:
        work = Path(tmp)
        data = fetch(url)
        (work / "bundle.tar.gz").write_bytes(data)
        (work / "bundle.asc").write_bytes(fetch(url + ".asc", timeout=60))
        (work / "key.gpg").write_bytes(fetch(KEY_URL, timeout=60))
        verify_signature(work / "bundle.tar.gz", work / "bundle.asc", work / "key.gpg")
        log("Signature checked: Tor Browser Developers.")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(work / "out", filter="data")
        if not (work / "out" / "tor" / "tor").is_file():
            raise TorError("the Tor bundle has no tor/tor")
        if paths.tor_dir.exists():
            shutil.rmtree(paths.tor_dir)
        (work / "out").replace(paths.tor_dir)
    return version


# ── Configuration ─────────────────────────────────────────────────────────


def external_socks(settings: Any) -> Optional[tuple[str, int]]:
    """``(host, port)`` of the user's own Tor, or None when Pawn runs it."""
    raw = str(getattr(settings, "external_socks", "") or "").strip()
    if not raw:
        return None
    host, _, port = raw.removeprefix("socks5://").rpartition(":")
    if not host or not port.isdigit():
        raise TorError(f"browse.tor.external_socks must be host:port, not {raw!r}")
    return host, int(port)


def socks_address(settings: Any) -> tuple[str, int]:
    return external_socks(settings) or ("127.0.0.1", int(settings.socks_port))


def _quoted(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_torrc(paths: BrowserPaths, settings: Any, *, owner_pid: int) -> str:
    lines = [
        # A circuit per destination: two sites cannot be tied by a shared exit.
        f"SocksPort 127.0.0.1:{int(settings.socks_port)} IsolateDestAddr",
        # A TCP port, not a socket file: those paths may not pass 107 characters.
        "ControlPort auto",
        f"ControlPortWriteToFile {_quoted(paths.tor_data / 'control-port')}",
        "CookieAuthentication 1",
        f"DataDirectory {_quoted(paths.tor_data)}",
        f"GeoIPFile {_quoted(paths.tor_dir / 'data' / 'geoip')}",
        f"GeoIPv6File {_quoted(paths.tor_dir / 'data' / 'geoip6')}",
        "ClientOnly 1",
        "AvoidDiskWrites 1",
        "Log notice stdout",
        # Tor stops by itself when the server is gone, however it ended.
        f"__OwningControllerProcess {owner_pid}",
    ]
    bridges = [" ".join(str(b).split()) for b in getattr(settings, "bridges", None) or []]
    bridges = [b.removeprefix("Bridge ") for b in bridges if b]
    if bridges:
        # Tor splits this line on spaces and takes no quotes: relative to tor_dir.
        lines += [
            "UseBridges 1",
            "ClientTransportPlugin meek_lite,obfs4,webtunnel,snowflake exec "
            "tor/pluggable_transports/lyrebird",
            *(f"Bridge {b}" for b in bridges),
        ]
    return "\n".join(lines) + "\n"


# ── Control port ──────────────────────────────────────────────────────────


def control(paths: BrowserPaths, *commands: str, timeout: float = 5.0) -> list[str]:
    """Run control-port commands; return the reply lines of all of them."""
    try:
        port_text = (paths.tor_data / "control-port").read_text(encoding="utf-8")
        cookie = (paths.tor_data / "control_auth_cookie").read_bytes().hex()
    except OSError as exc:
        raise TorError("Tor is not running") from exc
    match = re.search(r"PORT=127\.0\.0\.1:(\d+)", port_text)
    if not match:
        raise TorError("Tor has no control port")
    out: list[str] = []
    try:
        with socket.create_connection(("127.0.0.1", int(match.group(1))), timeout=timeout) as sock:
            stream = sock.makefile("rw", encoding="utf-8", newline="\r\n")
            for command in (f"AUTHENTICATE {cookie}", *commands):
                stream.write(command + "\n")
                stream.flush()
                while True:
                    line = stream.readline().strip()
                    if not line:
                        raise TorError("Tor closed the control connection")
                    if not line.startswith("2"):
                        raise TorError(f"Tor refused {command.split()[0]}: {line}")
                    out.append(line)
                    if line[3:4] == " ":
                        break
    except OSError as exc:
        raise TorError(f"Tor does not answer: {exc}") from exc
    return out


def bootstrap(paths: BrowserPaths) -> dict[str, Any]:
    """``{"progress": 0-100, "summary": …}`` from the running Tor."""
    for line in control(paths, "GETINFO status/bootstrap-phase"):
        match = re.search(r"PROGRESS=(\d+)", line)
        if match:
            summary = re.search(r'SUMMARY="([^"]*)"', line)
            return {
                "progress": int(match.group(1)),
                "summary": summary.group(1) if summary else "",
            }
    return {"progress": 0, "summary": ""}


def _port_open(address: tuple[str, int], timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection(address, timeout=timeout):
            return True
    except OSError:
        return False


def tor_status(cfg: Any) -> dict[str, Any]:
    """Tor's state for the portal and the CLI (never raises)."""
    settings = profile_settings(cfg, TOR)
    try:
        if external_socks(settings):
            up = _port_open(socks_address(settings))
            return {
                "ready": up,
                "progress": 100 if up else 0,
                "summary": "your own Tor" if up else "your own Tor does not answer",
                "managed": False,
            }
        state = bootstrap(BrowserPaths.from_cfg(cfg, TOR))
    except TorError as exc:
        return {"ready": False, "progress": 0, "summary": str(exc), "managed": True}
    return {"ready": state["progress"] >= 100, "managed": True, **state}


def new_circuits(cfg: Any) -> bool:
    """Ask Tor for fresh circuits; False when it is the user's own Tor."""
    if external_socks(profile_settings(cfg, TOR)):
        return False
    control(BrowserPaths.from_cfg(cfg, TOR), "SIGNAL NEWNYM")
    return True


# ── Runtime ───────────────────────────────────────────────────────────────


class TorRuntime(BrowserRuntime):
    """:class:`BrowserRuntime` behind Tor. Tor outlives Chromium restarts."""

    #: See :func:`.commands._open_tab`.
    retry_open = True

    def __init__(self, paths: BrowserPaths, server_cfg: Any) -> None:
        super().__init__(paths, server_cfg)
        self.tor: Optional[subprocess.Popen] = None

    def network_args(self) -> list[str]:
        host, port = socks_address(self.cfg)
        return [
            f"--proxy-server=socks5://{host}:{port}",
            # Loopback goes through the proxy too (and fails there), except
            # for the relay the Browse extension needs.
            f"--proxy-bypass-list=<-loopback>;127.0.0.1:{int(self.cfg.relay_port)}",
            "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"
            + ("" if host == "127.0.0.1" else f" , EXCLUDE {host}"),
            # Chromium ignores switches it does not know, and this one was renamed
            # once: the same policy is also a preference (see refuse_by_default),
            # and tests/test_browser_tor_leaks.py watches what really leaves.
            "--webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--disable-quic",
            # Onion sites are http; an upgrade attempt only adds a slow failure.
            "--disable-features=HttpsUpgrades,HttpsFirstBalancedModeAutoEnable",
            # With a locked desktop keyring Chromium waits for it before its
            # first request, so every page hangs until someone unlocks the desktop.
            "--password-store=basic",
        ]

    def start_tor(self) -> None:
        if external_socks(self.cfg) or (self.tor is not None and self.tor.poll() is None):
            return
        self.paths.tor_data.mkdir(parents=True, exist_ok=True)
        self.paths.tor_data.chmod(0o700)
        (self.paths.tor_data / "control-port").unlink(missing_ok=True)
        torrc = self.paths.root / "torrc"
        torrc.write_text(
            render_torrc(self.paths, self.cfg, owner_pid=os.getpid()), encoding="utf-8"
        )
        self.tor = self._spawn(
            [
                "/usr/bin/env",
                "-C",
                str(self.paths.tor_dir),
                str(self.paths.tor_bin),
                "-f",
                str(torrc),
                "--defaults-torrc",
                "/dev/null",
            ],
            "tor.log",
            env={**os.environ, "LD_LIBRARY_PATH": str(self.paths.tor_bin.parent)},
        )

    def tor_ready(self) -> bool:
        try:
            if external_socks(self.cfg):
                return _port_open(socks_address(self.cfg))
            return int(bootstrap(self.paths)["progress"]) >= 100
        except TorError:
            return False

    def prepare(self, timeout: float = BOOTSTRAP_TIMEOUT_S) -> bool:
        self.start_tor()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.tor_ready():
                return True
            if self.tor is not None and self.tor.poll() is not None:
                logger.warning("tor: exited at start; see %s", self.paths.logs / "tor.log")
                return False
            time.sleep(0.5)
        logger.warning("tor: not connected to the network after %.0f s", timeout)
        return False

    def tor_alive(self) -> bool:
        if external_socks(self.cfg):
            return True
        return self.tor is not None and self.tor.poll() is None

    def processes_alive(self) -> bool:
        return self.tor_alive() and super().processes_alive()

    def connected(self) -> bool:
        return self.tor_ready() and super().connected()

    def close(self) -> None:
        self.stop()
        self._stop(self.tor)
        self.tor = None


def runtime_for(paths: BrowserPaths, settings: Any) -> BrowserRuntime:
    """The runtime of a profile (``server`` or ``tor``)."""
    if paths.profile_name == TOR:
        return TorRuntime(paths, settings)
    return BrowserRuntime(paths, settings)
