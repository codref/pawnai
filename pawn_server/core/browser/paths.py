"""Filesystem layout of the server browser (``browse.server.dir``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

#: The Browse extension's Chrome Web Store id. The relay only accepts this
#: origin, so the unpacked copy gets the store's key (see :mod:`.crx`).
EXTENSION_ID = "mfnicocicmmlkpjnaffgihfjhdgjkdjg"
#: npm package that ships the ``browse`` binary.
BROWSE_PACKAGE = "@opencode/browse"


@dataclass(frozen=True)
class BrowserPaths:
    root: Path

    @classmethod
    def from_cfg(cls, cfg: Any) -> "BrowserPaths":
        raw = str(getattr(cfg.browse.server, "dir", "") or "").strip()
        if raw:
            return cls(Path(raw).expanduser().resolve())
        from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

        return cls(state_dir_of(cfg) / "browser")

    # ── Browse ────────────────────────────────────────────────────────────
    @property
    def npm_dir(self) -> Path:
        return self.root / "browse-npm"

    @property
    def browse_bin(self) -> Path:
        return self.npm_dir / "node_modules" / "@opencode" / "browse-linux-x64" / "bin" / "browse"

    @property
    def browse_home(self) -> Path:
        """``OPENCODE_BROWSER_HOME``: relay token, pairings, logs."""
        return self.root / "browse"

    # ── Chromium ──────────────────────────────────────────────────────────
    @property
    def chrome_dir(self) -> Path:
        return self.root / "chrome"

    @property
    def chrome_bin(self) -> Path:
        return self.chrome_dir / "chrome-linux64" / "chrome"

    @property
    def profile(self) -> Path:
        return self.root / "profile"

    # ── Extension ─────────────────────────────────────────────────────────
    @property
    def crx(self) -> Path:
        return self.root / "extension.crx"

    @property
    def extension(self) -> Path:
        return self.root / "extension"

    # ── Runtime ───────────────────────────────────────────────────────────
    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def state_file(self) -> Path:
        """Setup results: device id, versions, paired flag."""
        return self.root / "state.json"

    def read_state(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def write_state(self, **updates: Any) -> dict[str, Any]:
        state = {**self.read_state(), **updates}
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_file)
        return state

    def missing(self) -> Optional[str]:
        """What setup still has to do, or None when the browser can run."""
        if not self.browse_bin.is_file():
            return "Browse is not installed"
        if not self.chrome_bin.is_file():
            return "Chromium is not installed"
        if not (self.extension / "manifest.json").is_file():
            return "the Browse extension is not installed"
        if not self.read_state().get("paired"):
            return "the browser is not paired with the relay"
        return None
