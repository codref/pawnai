"""Pictures of the Android assistant on a real phone, against the demo server.

    demo/run.py python demo/shots/phone.py open       # a second, empty Android user with the app; demo server on the cable
    demo/run.py python demo/shots/phone.py ui         # what is on the screen, with positions
    demo/run.py python demo/shots/phone.py tap TEXT   # or: type TEXT, swipe left|right|up, back
    demo/run.py python demo/shots/phone.py shot NAME [TOP]  # checks the text on the screen, then takes the picture
    demo/run.py python demo/shots/phone.py close      # back to the owner, the extra user is removed

The app must be installed for the phone's owner already. Nothing of the owner is opened or changed.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import time
from xml.etree import ElementTree

from shoot import OUT, leaks

from PIL import Image

APP = "com.pawnai.assistant"
NAME = "Pawn demo"
BARS = (96, 2268)  # what is between the status bar and the navigation buttons; those are the phone's, not the app's


def adb(*args: str) -> bytes:
    return subprocess.run(["adb", *args], capture_output=True, check=True, timeout=60).stdout


def shell(command: str) -> str:
    return adb("shell", command).decode()


def user() -> str | None:
    found = re.search(r"UserInfo\{(\d+):" + NAME, shell("pm list users"))
    return found[1] if found else None


def open_() -> None:
    who = user() or re.search(r"id (\d+)", shell(f'pm create-user "{NAME}"'))[1]  # type: ignore[index]
    shell(f"pm install-existing --user {who} {APP}; settings put --user {who} secure user_setup_complete 1; am start-user -w {who}; am switch-user {who}")
    for permission in ("RECORD_AUDIO", "POST_NOTIFICATIONS"):
        shell(f"pm grant --user {who} {APP} android.permission.{permission}")
    for port in ("8100", "9100"):
        adb("reverse", f"tcp:{port}", f"tcp:{port}")
    while shell("am get-current-user").strip() != who:
        time.sleep(0.5)
    shell(f"am start --user {who} -n {APP}/.MainActivity")


def close() -> None:
    who = user()
    shell("am switch-user 0")
    adb("reverse", "--remove-all")
    if who and who != "0":
        time.sleep(3)
        print(shell(f"am stop-user -w -f {who}; pm remove-user {who}; pm list users"))


def screen() -> list[tuple[str, tuple[int, int]]]:
    raw = shell("uiautomator dump /data/local/tmp/ui.xml >/dev/null 2>&1; cat /data/local/tmp/ui.xml; rm -f /data/local/tmp/ui.xml")
    rows = []
    for node in ElementTree.fromstring(raw[raw.index("<?xml"):]).iter("node"):
        text = node.get("text") or node.get("content-desc") or ("[field]" if "EditText" in node.get("class", "") else "")
        x1, y1, x2, y2 = map(int, re.findall(r"\d+", node.get("bounds", "")))
        if text:
            rows.append((text, ((x1 + x2) // 2, (y1 + y2) // 2)))
    return rows


def tap(text: str) -> None:
    rows = screen()
    hits = [at for seen, at in rows if seen == text] or [at for seen, at in rows if text.lower() in seen.lower()]
    if not hits:
        raise SystemExit(f"not on the screen: {text}")
    shell(f"input tap {hits[0][0]} {hits[0][1]}")
    time.sleep(1)


def swipe(way: str) -> None:
    points = {"left": "950 1500 130 1500", "right": "130 1500 950 1500", "up": "540 1800 540 700", "down": "540 700 540 1800"}
    shell(f"input swipe {points[way]} 250")
    time.sleep(1)


def shot(name: str, top: int = BARS[0]) -> None:
    hits = leaks.find("\n".join(text for text, _ in screen()))
    if hits:
        raise SystemExit(f"{name}: LEAK {hits}")
    image = Image.open(io.BytesIO(adb("exec-out", "screencap", "-p"))).convert("RGB")
    image.crop((0, top, image.width, BARS[1])).save(OUT / f"{name}.png", optimize=True)
    print(f"{name}: ok; look at it too, not all text can be read by a program")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["open"]:
            open_()
        case ["close"]:
            close()
        case ["ui"]:
            for text, at in screen():
                print(at, text)
        case ["tap", text]:
            tap(text)
        case ["type", text]:
            shell("input text " + "'" + text.replace(" ", "%s") + "'")
        case ["swipe", way]:
            swipe(way)
        case ["back"]:
            shell("input keyevent BACK")
        case ["shot", name, *top]:
            shot(name, *map(int, top))
        case _:
            raise SystemExit(__doc__)
