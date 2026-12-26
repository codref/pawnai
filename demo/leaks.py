"""Words that must never appear on the public site, read from this machine at run time.

Nothing personal is written in the repo: the list comes from the git user, the
host, the home folder and the live pawnai.yaml (names, hosts, tokens).
"""

from __future__ import annotations

import getpass
import re
import socket
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parent.parent
FIXED = ("codref", "davide", "pawnai.yaml", "/home/", "vnd.", "192.168.", "10.0.0.")
# Fine on the built site: the portal names its settings file, and these repositories are public there.
SITE_OK = (
    "pawnai.yaml",
    "https://github.com/codref/sallm-agent",
    # The longer address first: find() removes these one after the other.
    "https://github.com/codref/pawnai-assistant-android",
    "https://github.com/codref/pawnai-assistant",
    "https://github.com/codref/pawn-queue",
)
HARMLESS = {"localhost", "127.0.0.1", "0.0.0.0", "user", "pawn", "ollama", "none", "admin", "true", "false", "demo", "root"}


def _walk(node: Any, key: str = "") -> list[tuple[str, str]]:
    if isinstance(node, dict):
        return [x for k, v in node.items() for x in _walk(v, str(k))]
    if isinstance(node, list):
        return [x for v in node for x in _walk(v, key)]
    return [(key, node)] if isinstance(node, str) else []


def words() -> set[str]:
    import yaml

    out = {getpass.getuser(), socket.gethostname().split(".")[0]}
    for field in ("user.name", "user.email"):
        out.add(subprocess.run(["git", "config", field], capture_output=True, text=True, cwd=REPO).stdout.strip())
    live = REPO / "pawnai.yaml"
    if live.exists():
        for key, value in _walk(yaml.safe_load(live.read_text())):
            if re.search(r"token|key|secret|password", key, re.I) and len(value) >= 8:
                out.add(value)
            elif key == "me":
                out.add(value)
            elif "://" in value:
                host = urlparse(value).hostname or ""
                known = ("openrouter.ai", "openai.com", "googleapis.com", "groq.com", "mistral.ai", "anthropic.com")
                if "." in host and not host.endswith(known):
                    out.add(host)
    return {w for w in out if len(w) >= 4 and w.lower() not in HARMLESS} | set(FIXED)


def find(text: str, allowed: tuple[str, ...] = ()) -> list[str]:
    """The forbidden words in *text*, shortened so that a report never prints a secret."""
    low = text.lower()
    for ok in allowed:
        low = low.replace(ok.lower(), "")
    return sorted({w[:6] + "…" if len(w) > 14 else w for w in words() if re.search(r"(?<![a-z0-9])" + re.escape(w.lower()), low)})


def main(root: str) -> int:
    """Scan the text files of a built site."""
    bad = 0
    for path in sorted(Path(root).rglob("*")):
        if path.suffix in (".html", ".js", ".css", ".json", ".xml", ".txt", ".svg", ".webmanifest", ".map"):
            hits = find(path.read_text(errors="replace"), SITE_OK)
            if hits:
                bad += 1
                print(f"{path.relative_to(root)}: {hits}")
    print(f"{bad} file(s) with private words" if bad else "no private words")
    return min(bad, 1)


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1]))
