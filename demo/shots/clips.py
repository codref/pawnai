"""Short silent clips, filmed in the browser demo so that nothing on the server changes.

Usage: ``python demo/run.py python demo/shots/clips.py [name …]`` with the site
preview running (``PAWN_DEMO_URL``, default http://127.0.0.1:1414/demo/).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from shoot import OUT, leaks
from playwright.sync_api import Page, sync_playwright

URL = os.environ.get("PAWN_DEMO_URL", "http://127.0.0.1:1414/demo/")
CLIPS = OUT.parent / "clips"
SIZE = {"width": 1280, "height": 800}


def slow(page: Page, text: str) -> None:
    page.keyboard.type(text, delay=35 if len(text) > 80 else 70)


def search(page: Page) -> None:
    page.keyboard.press("Control+k")
    page.wait_for_timeout(700)
    slow(page, "kestrel")
    page.wait_for_timeout(2200)
    page.keyboard.press("ArrowDown")
    page.wait_for_timeout(500)
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)


def triage(page: Page) -> None:
    for key in ("j", "j", "c", "j", "e", "e"):
        page.wait_for_timeout(1100)
        page.keyboard.press(key)
    page.wait_for_timeout(1500)


def chat(page: Page) -> None:
    page.get_by_role("button", name="New chat").first.click()
    page.wait_for_timeout(900)
    page.locator("textarea").last.click()
    slow(page, os.environ.get("PAWN_CLIP_QUESTION", "Kestrel can't deliver the enclosures on time. What did we decide, what is still open, and does 10 March still hold? Check the meetings."))
    page.wait_for_timeout(500)
    page.keyboard.press("Enter")
    page.wait_for_timeout(6500)


def brainmap(page: Page) -> None:
    page.mouse.move(500, 420)
    for _ in range(5):
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(350)
    page.mouse.down(button="middle")
    page.mouse.move(700, 520, steps=30)
    page.mouse.up(button="middle")
    page.wait_for_timeout(1200)
    page.evaluate("""() => {  // a lead near the middle that nothing covers
      const mid = (e) => { const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; };
      const far = (e) => Math.hypot(mid(e)[0] - 480, mid(e)[1] - 420);
      const free = [...document.querySelectorAll('.bm-card')].filter((e) => /COMMITMENT|DECISION/i.test(e.innerText) && e.contains(document.elementFromPoint(...mid(e))));
      free.sort((a, b) => far(a) - far(b))[0].setAttribute('data-clip', '1');
    }""")
    page.locator("[data-clip]").click()
    page.wait_for_timeout(2600)


CLIP: dict[str, tuple[str, Callable[[Page], None], dict[str, str]]] = {
    "search": ("day", search, {}),
    "inbox-triage": ("inbox", triage, {"inbox.view": "list"}),
    "chat": ("", chat, {"layout.left": "1"}),
    "brainmap": ("brainmap/items", brainmap, {}),
}


def film(name: str) -> str:
    route, act, store = CLIP[name]
    keys = {"skin": "cyberpunk", "theme": "dark", "layout.left": "0", "layout.vault.mode": "hidden", **store}
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport=SIZE, record_video_dir=tmp, record_video_size=SIZE, locale="en-GB", timezone_id="Europe/Rome")
        ctx.add_init_script("".join(f"localStorage.setItem('pawn.portal.{k}', '{v}');" for k, v in keys.items()))
        page = ctx.new_page()
        page.set_default_timeout(8000)
        page.goto(f"{URL}#/{route}")
        page.wait_for_timeout(2500)
        CLIPS.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(CLIPS / f"{name}.png"))
        try:
            act(page)
        except Exception as exc:  # noqa: BLE001 - report and go on
            page.screenshot(path=os.environ["PAWN_DEMO_HOME"] + f"/failed-clip-{name}.png")
            return f"{name}: FAILED {str(exc).splitlines()[0]}"
        hits = leaks.find(page.evaluate("document.body.innerText"))
        ctx.close()
        browser.close()
        if hits:
            return f"{name}: LEAK {hits}"
        raw = next(Path(tmp).glob("*.webm"))
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-ss", "2.2", "-i", str(raw), "-an", "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0",
             "-row-mt", "1", "-threads", "4", str(CLIPS / f"{name}.webm")], check=True)
    return f"{name}: ok, {(CLIPS / f'{name}.webm').stat().st_size // 1024} KB"


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(film, sys.argv[1:] or list(CLIP)):
            print(line, flush=True)
