"""Take the site's screenshots from the running demo server.

    demo/run.py python demo/shots/shoot.py [NAME ...]

Reads shots.yaml, writes 2x PNG files to ../hugo-pawnai/assets/shots. The visible
text of every shot is checked for private words (demo/leaks.py); a hit deletes
nothing but fails the run and the file is not written.
"""

from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", os.environ["PAWN_DEMO_HOME"] + "/chromium")

import httpx  # noqa: E402
import leaks  # noqa: E402
import yaml  # noqa: E402
from common import API, HEADERS, REPO  # noqa: E402
from playwright.sync_api import Page, sync_playwright  # noqa: E402

OUT = Path(os.environ.get("PAWN_SITE") or REPO.parent / "hugo-pawnai") / "assets/shots"


# The demo's folders sit in somebody's home; the picture shows a neutral path.
HIDE_HOME = """([home, demo]) => {
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode())
    if (n.data.includes(home)) n.data = n.data.replaceAll(demo, '/srv/pawn').replaceAll(home, '/srv');
}"""


def article_title(route: Any) -> None:
    """Wikipedia refuses the plain preview fetch; name the tab after the article instead."""
    answer = route.fetch()
    body = answer.json()
    if body.get("title") == "Wikimedia Error":
        body["title"] = body["url"].rsplit("/", 1)[-1].replace("_", " ")
    route.fulfill(response=answer, json=body)


def lookup(kind: str, name: str) -> str:
    """The id of a demo object by its title, for routes such as #/chat/{chat:Title}."""
    if kind == "file":
        files = httpx.get(f"{API}/v1/portal/files?recursive=true", headers=HEADERS, timeout=20).json()["files"]
        return next(f for f in sorted(files, reverse=True) if name in f)
    if kind == "tag":
        chats = httpx.get(f"{API}/v1/portal/chats", headers=HEADERS, timeout=20).json()["chats"]
        return next(c["id"] for c in chats if name in c["tags"])
    path, field = {
        "chat": ("/v1/portal/chats", "chats"),
        "board": ("/v1/portal/boards", "boards"),
    }[kind]
    rows = httpx.get(API + path, headers=HEADERS, timeout=20).json()[field]
    return next(r.get("id") or r["name"] for r in rows if name.lower() in (r.get("title") or r.get("name") or "").lower())


def fill(value: str) -> str:
    return re.sub(r"\{(chat|board|file|tag):([^}]+)\}", lambda m: lookup(m[1], m[2]), value)


def step(page: Page, action: dict[str, Any]) -> None:
    (what, arg), *_ = action.items()
    if what == "click":
        page.locator(arg).first.click()
    elif what == "dblclick":
        page.locator(arg).first.dblclick()
    elif what == "rightclick":
        page.locator(arg).first.click(button="right")
    elif what == "text":
        page.get_by_text(arg, exact=False).first.click()
    elif what == "button":
        page.get_by_role("button", name=re.compile(arg, re.I)).first.click()
    elif what == "hover":
        page.locator(arg).first.hover()
    elif what == "fill":
        page.locator(arg[0]).first.fill(arg[1])
    elif what == "type":
        page.keyboard.type(arg, delay=25)
    elif what == "away":  # off the button, so its tooltip closes
        page.mouse.move(*arg)
    elif what == "zoom":  # x, y, wheel steps
        page.mouse.move(arg[0], arg[1])
        for _ in range(arg[2]):
            page.mouse.wheel(0, -120)
            page.wait_for_timeout(60)
    elif what == "goto":
        page.evaluate("route => { location.hash = route }", fill(arg))
    elif what == "press":
        page.keyboard.press(arg)
    elif what == "wait":
        page.locator(arg).first.wait_for(timeout=20000)
    elif what == "sleep":
        page.wait_for_timeout(int(arg))
    elif what == "scroll":
        page.locator(arg).first.evaluate("e => e.scrollIntoView({block: 'start'})")
    elif what == "eval":
        page.evaluate(arg)
    else:
        raise ValueError(f"unknown step {what}")


def shoot(browser: Any, spec: dict[str, Any]) -> str:
    bare = spec.get("bare", False)  # a detail shot: smaller window, no sidebars
    size = spec.get("size", [1100, 720] if bare else [1440, 900])
    sides = {"layout.left": "0", "layout.vault.mode": "hidden"} if bare else {}
    context = browser.new_context(
        viewport={"width": size[0], "height": size[1]},
        device_scale_factor=2,
        timezone_id="Europe/Rome",
        locale="en-GB",
        reduced_motion="reduce",
        has_touch=size[0] < 600,
        is_mobile=size[0] < 600,
    )
    store = {"token": "pawn-demo", "skin": spec.get("skin", "cyberpunk"), "theme": spec.get("theme", "dark"), **sides, **spec.get("store", {})}
    context.add_init_script(
        "for (const [k, v] of Object.entries(%s)) localStorage.setItem('pawn.portal.' + k, v);" % json.dumps(store)
    )
    if not spec.get("deck"):  # the queue is shared: what plays in one shot shows up in the next
        context.add_init_script("addEventListener('DOMContentLoaded', () => document.head.insertAdjacentHTML('beforeend', '<style>.deck,.deck-foot{display:none!important}</style>'))")
    page = context.new_page()
    page.route("**/v1/portal/link-preview?*", article_title)
    page.set_default_timeout(8000)
    try:
        if spec.get("url") == "share":
            spec["url"] = json.loads((Path(os.environ["PAWN_DEMO_HOME"]) / "state/demo-share.json").read_text())["path"]
            spec["url"] = API + spec["url"]
        page.goto(spec["url"] if "url" in spec else f"{API}/portal/#{fill(spec['route'])}", wait_until="domcontentloaded")
        page.wait_for_timeout(spec.get("settle", 2500))
        for action in spec.get("steps", []):
            step(page, action)
        page.wait_for_timeout(400)
        page.evaluate(HIDE_HOME, [str(REPO.parent.parent), os.environ["PAWN_DEMO_HOME"]])
        page.evaluate("document.fonts.ready")
        seen = page.evaluate("document.body.innerText + [...document.querySelectorAll('input,textarea')].map(e => e.value).join(' ')")
        hits = leaks.find(seen, tuple(spec.get("allow", ())))
        if hits:
            return f"{spec['name']}: LEAK {hits}"
        target = page.locator(spec["crop"]).first if "crop" in spec else page
        target.screenshot(path=str(OUT / f"{spec['name']}.png"))
        return f"{spec['name']}: ok"
    except Exception as exc:  # noqa: BLE001 - report and go on with the next shot
        page.screenshot(path=os.environ["PAWN_DEMO_HOME"] + f"/failed-{spec['name']}.png")
        return f"{spec['name']}: FAILED {str(exc).splitlines()[0][:200]}"
    finally:
        context.close()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = yaml.safe_load((HERE / "shots.yaml").read_text())
    wanted = sys.argv[1:]
    specs = [spec for spec in specs if not wanted or spec["name"] in wanted]

    def run(share: list[dict[str, Any]]) -> int:
        bad = 0
        with sync_playwright() as play:
            browser = play.chromium.launch()
            for spec in share:
                line = shoot(browser, spec)
                bad += not line.endswith(": ok")
                print(line, flush=True)
            browser.close()
        return bad

    with ThreadPoolExecutor(4) as pool:
        bad = sum(pool.map(run, [specs[n::4] for n in range(4)]))
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
