"""Check that every page of the browser demo reads the same on any date and in any time zone.

Usage: ``python demo/run.py python demo/browser/zones.py http://127.0.0.1:1414/demo/``
"""

from __future__ import annotations

import difflib
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["PAWN_DEMO_HOME"]) / "pylib"))
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", os.environ["PAWN_DEMO_HOME"] + "/chromium")
from playwright.sync_api import sync_playwright  # noqa: E402

URL = sys.argv[1]
ROUTES = ["", "day", "inbox", "sessions", "session/kestrel-call", "speakers", "library", "pulses", "trail", "webnotes",
          "drops", "shares", "settings", "brainmap/wall", "assistants"]
# The first is the day and place of the recording; the others must match it.
WHEN = [("2026-12-24T07:50:00Z", "Europe/Rome"), ("2028-07-15T10:00:00Z", "Europe/Rome"),
        ("2027-03-03T10:00:00Z", "America/Los_Angeles"), ("2027-06-03T10:00:00Z", "Asia/Tokyo"),
        ("2027-03-03T10:00:00Z", "Pacific/Kiritimati")]


def visit(when: tuple[str, str]) -> dict[str, tuple[list[str], list[str]]]:
    seen = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        for route in ROUTES:
            context = browser.new_context(timezone_id=when[1], locale="en-GB", viewport={"width": 1280, "height": 800})
            page = context.new_page()
            log: list[str] = []
            page.clock.install(time=when[0])
            page.on("console", lambda m, log=log: log.append(m.text) if m.type == "error" or "[demo]" in m.text else None)
            page.on("pageerror", lambda e, log=log: log.append(f"pageerror {e}"))
            page.goto(f"{URL}#/{route}")
            page.wait_for_timeout(3000)
            text = page.inner_text("body")
            if route == "pulses":  # ages of entries that only have a date may round to the next day
                text = re.sub(r"\b(\d+(h|d|mo)|now)\b", "AGE", text)
            seen[route] = (text.splitlines(), log)
            context.close()
        browser.close()
    return seen


with ThreadPoolExecutor(len(WHEN)) as pool:
    results = list(pool.map(visit, WHEN))
bad = 0
for when, seen in zip(WHEN, results):
    for route in ROUTES:
        text, log = seen[route]
        changed = [x for x in difflib.unified_diff(results[0][route][0], text, lineterm="", n=0) if x[0] in "+-" and x[:3] not in ("+++", "---")]
        if changed or log:
            bad += 1
            print(when, route or "home", changed[:8], log[:3])
print(f"{bad} page(s) differ" if bad else f"{len(ROUTES)} pages read the same in all {len(WHEN)} cases")
raise SystemExit(bool(bad))
