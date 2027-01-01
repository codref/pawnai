"""Run the Browse relay and headless Chromium; call ``browse`` tools.

Both processes are children of the caller (the ``browser`` worker or
``pawn-server browser setup``) and run in their own process groups so a stop
also takes Chromium's helpers down. Browse keeps its state under
``OPENCODE_BROWSER_HOME`` and never auto-updates here.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import time
from typing import Any, Optional

from pawn_server.core.browser.downloads import refuse_by_default
from pawn_server.core.browser.paths import BrowserPaths

logger = logging.getLogger(__name__)


class BrowseError(RuntimeError):
    """A ``browse`` call failed; ``code`` is a contract error code."""

    def __init__(self, message: str, *, code: str = "browse_error") -> None:
        super().__init__(message)
        self.code = code


def parse_output(text: str) -> Any:
    """The JSON value in ``browse`` stdout, else the text itself.

    ``execute`` wraps its value: a ``tab: <id>`` line when it ran in a tab,
    then the JSON, then a summary (``Page: 1 navigation``).
    """
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    # The JSON starts a line, or follows the ``tab: <id>`` prefix on the same line.
    for match in re.finditer(r"^(?:tab: \S+[ \t]+)?([\[{])", stripped, re.MULTILINE):
        try:
            value, _ = decoder.raw_decode(stripped, match.start(1))
            return value
        except ValueError:
            continue
    return stripped


class BrowserRuntime:
    def __init__(self, paths: BrowserPaths, server_cfg: Any) -> None:
        self.paths = paths
        self.cfg = server_cfg
        self.relay: Optional[subprocess.Popen] = None
        self.chrome: Optional[subprocess.Popen] = None
        # Localhost DevTools port Chromium runs with (live view), else None.
        self.debug_port: Optional[int] = None

    # ── Environment ───────────────────────────────────────────────────────
    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        home = self.paths.browse_home
        env.update(
            OPENCODE_BROWSER_HOME=str(home),
            OPENCODE_BROWSER_AUTO_UPDATE="off",
            # Chromium writes crash reports and caches under XDG dirs.
            XDG_CONFIG_HOME=str(self.paths.root / "xdg" / "config"),
            XDG_CACHE_HOME=str(self.paths.root / "xdg" / "cache"),
        )
        port = int(getattr(self.cfg, "relay_port", 0) or 0)
        if port:
            env["OPENCODE_BROWSER_PORT"] = str(port)
        display = str(getattr(self.cfg, "display", "headless") or "headless")
        if display != "headless":
            env["DISPLAY"] = display
        return env

    def chrome_version(self) -> str:
        try:
            out = subprocess.run(
                [str(self.paths.chrome_bin), "--version"],
                capture_output=True,
                text=True,
                timeout=20,
                env=self.env(),
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
        match = re.search(r"(\d+)\.\d+\.\d+\.\d+", out)
        return match.group(0) if match else ""

    def user_agent(self) -> str:
        configured = str(getattr(self.cfg, "user_agent", "") or "").strip()
        if configured:
            return configured
        major = (self.chrome_version().split(".") or [""])[0] or "130"
        return (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
            f"Chrome/{major}.0.0.0 Safari/537.36"
        )

    def chrome_argv(self, *, debug_port: Optional[int] = None) -> list[str]:
        ext = str(self.paths.extension)
        argv = [
            str(self.paths.chrome_bin),
            f"--user-data-dir={self.paths.profile}",
            f"--load-extension={ext}",
            f"--disable-extensions-except={ext}",
            f"--user-agent={self.user_agent()}",
            # Headless defaults to ~780x440, which gets mobile layouts that hide
            # search boxes and menus.
            f"--window-size={getattr(self.cfg, 'window_size', '') or '1366,900'}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-dev-shm-usage",
        ]
        if str(getattr(self.cfg, "display", "headless") or "headless") == "headless":
            argv.append("--headless=new")
        if debug_port:
            argv += [
                f"--remote-debugging-port={debug_port}",
                "--remote-debugging-address=127.0.0.1",
            ]
        argv += self.network_args()
        argv += [str(a) for a in (getattr(self.cfg, "chrome_args", None) or [])]
        argv.append("about:blank")
        return argv

    def network_args(self) -> list[str]:
        """An onion name must not reach a DNS server: this browser has no Tor."""
        return ["--host-resolver-rules=MAP *.onion ~NOTFOUND"]

    # ── Processes ─────────────────────────────────────────────────────────
    def prepare(self) -> bool:
        """Start what Chromium needs first (Tor); False when it is not ready."""
        return True

    def close(self) -> None:
        """Stop for good (:meth:`stop` may keep helpers for a restart)."""
        self.stop()

    def _spawn(
        self, argv: list[str], log_name: str, env: Optional[dict[str, str]] = None
    ) -> subprocess.Popen:
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        log = open(self.paths.logs / log_name, "ab")  # noqa: SIM115 — owned by the child
        try:
            return subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env or self.env(),
                start_new_session=True,
            )
        finally:
            log.close()

    def start_relay(self) -> None:
        if self.relay is not None and self.relay.poll() is None:
            return
        self.relay = self._spawn([str(self.paths.browse_bin), "serve"], "relay.log")

    def start_chrome(self, *, debug_port: Optional[int] = None) -> None:
        """Start Chromium; without *debug_port* it uses :attr:`debug_port`."""
        if self.chrome is not None and self.chrome.poll() is None:
            return
        refuse_by_default(self.paths)
        port = debug_port if debug_port is not None else self.debug_port
        self.chrome = self._spawn(self.chrome_argv(debug_port=port), "chrome.log")

    @staticmethod
    def _stop(proc: Optional[subprocess.Popen], timeout: float = 5.0) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.wait(timeout=timeout)

    def stop_chrome(self) -> None:
        self._stop(self.chrome)
        self.chrome = None

    def stop(self) -> None:
        self.stop_chrome()
        self._stop(self.relay)
        self.relay = None

    def processes_alive(self) -> bool:
        return all(p is not None and p.poll() is None for p in (self.relay, self.chrome))

    # ── browse CLI ────────────────────────────────────────────────────────
    def run(self, args: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                [str(self.paths.browse_bin), *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self.env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowseError(
                f"browse {args[0]} timed out after {timeout:.0f} s", code="timeout"
            ) from exc
        except OSError as exc:
            raise BrowseError(f"cannot run browse: {exc}", code="browse_not_running") from exc

    def status(self) -> dict[str, Any]:
        proc = self.run(["status", "--json"], timeout=15)
        data = parse_output(proc.stdout)
        return data if isinstance(data, dict) else {}

    def connected(self) -> bool:
        try:
            return bool(self.status().get("connected"))
        except BrowseError:
            return False

    def wait_connected(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.connected():
                return True
            time.sleep(0.5)
        return False

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        """Run one Browse tool with JSON args; return its parsed output."""
        proc = self.run([tool, "--json", json.dumps(args)], timeout=timeout)
        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout or "").strip().splitlines()
            text = message[-1] if message else f"exit {proc.returncode}"
            code = "browse_not_running" if "not connected" in text.lower() else "browse_error"
            raise BrowseError(text.removeprefix("browse: ")[:500], code=code)
        return parse_output(proc.stdout)
