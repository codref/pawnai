"""The browser companion on a public page, against the demo server.

Usage: ``python demo/run.py python demo/shots/companion.py``. Loads the unpacked
extension from this checkout into a throwaway profile.
"""

from __future__ import annotations

import tempfile

from shoot import API, OUT, REPO, leaks
from playwright.sync_api import sync_playwright

EXT = REPO / "browser-extension/pawn"
SETTINGS = {"serverUrl": API, "apiToken": "pawn-demo", "popover": True}
SELECT = """(words) => {
  const p = [...document.querySelectorAll('p')].find(e => e.innerText.includes(words));
  p.scrollIntoView({block: 'center'});
  const w = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode()) {
    const at = n.data.indexOf(words);
    if (at < 0) continue;
    const r = document.createRange(); r.setStart(n, at); r.setEnd(n, at + words.length);
    getSelection().removeAllRanges(); getSelection().addRange(r);
    const b = r.getBoundingClientRect();
    return [b.left, b.top, b.right, b.bottom];
  }
}"""


def main() -> None:
    with tempfile.TemporaryDirectory() as profile, sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            profile, channel="chromium", headless=True, viewport={"width": 1100, "height": 720}, device_scale_factor=2,
            args=[f"--disable-extensions-except={EXT}", f"--load-extension={EXT}"], locale="en-GB", color_scheme="dark",
        )
        worker = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
        worker.evaluate("s => chrome.storage.local.set({settings: s, pawnTheme: 'dark'})", SETTINGS)
        page = ctx.new_page()
        page.goto("https://en.wikipedia.org/wiki/Exponential_backoff")
        page.wait_for_timeout(2500)
        words = "gradually find an acceptable rate"
        box = page.evaluate(SELECT, words)
        page.mouse.move(box[0], box[1] + 5)
        page.mouse.move(box[2], box[3] - 5)
        page.evaluate("document.dispatchEvent(new MouseEvent('mouseup', {bubbles: true}))")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "companion-bar.png"))

        rail = ctx.new_page()
        rail.set_viewport_size({"width": 420, "height": 640})
        # In a real side panel the active tab is the article, not the panel itself.
        worker.evaluate("""async () => {
          const real = chrome.tabs.query.bind(chrome.tabs);
          const [article] = await real({url: 'https://en.wikipedia.org/*'});
          chrome.tabs.query = async (q) => (q.active ? [article] : real(q));
        }""")
        rail.goto(f"chrome-extension://{worker.url.split('/')[2]}/rail.html")
        rail.wait_for_timeout(2000)
        rail.get_by_text("Recent", exact=False).first.click()
        rail.wait_for_timeout(1500)
        for name, target in (("companion-bar", page), ("companion-rail", rail)):
            hits = leaks.find(target.evaluate("document.body.innerText"))
            print(f"{name}: {'LEAK ' + str(hits) if hits else 'ok'}")
        rail.screenshot(path=str(OUT / "companion-rail.png"))
        ctx.close()


if __name__ == "__main__":
    main()
