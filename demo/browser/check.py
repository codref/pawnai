"""Click through the built browser demo and report what it could not play back.

Usage: ``python demo/run.py python demo/browser/check.py http://127.0.0.1:1414/demo/ [shot-folder]``
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["PAWN_DEMO_HOME"]) / "pylib"))

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", os.environ["PAWN_DEMO_HOME"] + "/chromium")
from playwright.sync_api import sync_playwright  # noqa: E402

URL = sys.argv[1]
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else None
ROUTES = ["", "inbox", "day", "sessions", "session/kestrel-call", "speakers", "library", "pulses", "assistants", "browser",
          "drops", "webnotes", "trail", "shares", "settings", "brainmap/wall", "file?key=Goals.md"]
SETTINGS = ["skills", "analytics", "storage", "backups", "activity", "config", "speech", "extension"]


def visit(job: tuple[str, str, dict[str, str]]) -> list[str]:
    name, route, store = job
    notes: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("console", lambda m: notes.append(m.text) if m.type == "error" or "[demo]" in m.text else None)
        page.on("pageerror", lambda e: notes.append(f"pageerror {e}"))
        origin = URL.split("/demo")[0]
        page.on("request", lambda r: None if r.url.startswith((origin, "data:", "blob:")) else notes.append(f"outside {r.url[:100]}"))
        page.add_init_script("".join(f"localStorage.setItem('pawn.portal.{k}', '{v}');" for k, v in {"skin": "cyberpunk", "theme": "dark", **store}.items()))
        page.goto(f"{URL}#/{route}")
        page.wait_for_timeout(3500)
        if SHOTS:
            page.screenshot(path=str(SHOTS / f"demo-{name}.png"))
        browser.close()
    return [f"{name}: {n}" for n in dict.fromkeys(notes)]


jobs = [(r.split("?")[0].replace("/", "-") or "home", r, {}) for r in ROUTES] + [(f"set-{g}", "settings", {"settings.group": g}) for g in SETTINGS]
with ThreadPoolExecutor(4) as pool:
    found = [n for notes in pool.map(visit, jobs) for n in notes]
print("\n".join(found) or "everything played back")
raise SystemExit(bool(found))
