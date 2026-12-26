"""Encrypt one demo note. Only a browser can: the server never sees the passphrase.

Usage: ``python demo/run.py python demo/encrypt.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "shots"))
from shoot import API, HEADERS, httpx, sync_playwright  # noqa: E402

KEY = "Pawn/Scratch/Offer for Ines.md"
TEXT = """# Offer for Ines

- Salary: 58,000 a year, reviewed after six months
- Starts on 1 February
- One day a week from home

Her other offer runs out on Friday. Go up to 61,000 if she asks, not further.
"""


def main() -> None:
    files = httpx.get(f"{API}/v1/portal/files?recursive=true", headers=HEADERS).json()["files"]
    if any(f.endswith("Offer for Ines.md.enc") for f in files):
        return
    if KEY not in files:
        httpx.put(f"{API}/v1/portal/files/content", headers=HEADERS, json={"key": KEY, "content": TEXT}).raise_for_status()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_default_timeout(8000)
        page.add_init_script("localStorage.setItem('pawn.portal.token', 'pawn-demo')")
        page.goto(f"{API}/portal/#/file?key={KEY}")
        page.locator('[aria-label="Note actions"]').click()
        page.get_by_text("Encrypt…").click()
        page.locator(".q-dialog button").last.click()
        page.get_by_text("Set a passphrase", exact=True).wait_for()
        for field in page.locator(".q-dialog input[type=password]").all():
            field.fill("greenhouse-in-march-7")
        page.wait_for_timeout(300)
        page.locator(".q-dialog button").last.click()
        page.wait_for_timeout(4000)
        browser.close()


if __name__ == "__main__":
    main()
