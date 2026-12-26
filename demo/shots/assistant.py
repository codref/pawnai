"""Pictures and a clip of the Linux assistant, against the demo server.

    demo/run.py python demo/shots/assistant.py prepare       # config, virtual microphone, registration
    ~/.local/share/pawn-demo/assistant/serve.sh              # another terminal
    demo/run.py python demo/shots/assistant.py [NAME ...]    # the pictures
    demo/run.py python demo/shots/assistant.py film          # the clip
    demo/run.py python demo/shots/assistant.py remove        # take the virtual microphone away

The app is a separate clone in ``{demo home}/assistant/pawnai-assistant`` (``make setup config``,
see demo/README.md), never the checkout next to this one. Nothing is drawn by hand: commands go
through the app's own prompt or, for the clip and the recording, through a virtual microphone.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from shoot import API, HEADERS, OUT, leaks

import httpx
from common import RUNTIME
from playwright.sync_api import Page, sync_playwright

HOME = RUNTIME / "assistant"
APP = HOME / "pawnai-assistant"
PORT = 8797
HUD = f"http://127.0.0.1:{PORT}"
MIC, OUTPUT = "pawn_demo_mic", "pawn_demo_out"
BROWSER = RUNTIME / "state/browser"
CLIPS = OUT.parent / "clips"
SIZE = {"width": 1280, "height": 800}
QUESTION = "What do I have to do today?"
EXPECT = "page review"  # on every seeded day, so the answer is the real one

SERVE = f"""#!/bin/sh
# The demo's assistant: own config, state and sound devices.
export XDG_CONFIG_HOME={HOME}/config XDG_STATE_HOME={HOME}/state
export PULSE_SOURCE={MIC}.monitor PULSE_SINK={OUTPUT}
cd {APP} && exec .venv/bin/pawn-assistant "${{@:-serve}}"
"""
# The desktop browser of the story is the demo server's Chromium.
BROWSE = f"""#!/bin/sh
export OPENCODE_BROWSER_HOME={BROWSER}/browse OPENCODE_BROWSER_AUTO_UPDATE=off OPENCODE_BROWSER_PORT=19998
export XDG_CONFIG_HOME={BROWSER}/xdg/config XDG_CACHE_HOME={BROWSER}/xdg/cache
exec {BROWSER}/browse-npm/node_modules/.bin/browse "$@"
"""


def sinks() -> dict[str, str]:
    """Our virtual sound devices: name -> module id."""
    out = subprocess.run(["pactl", "list", "short", "modules"], capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t") for line in out.splitlines()]
    return {n: r[0] for r in rows for n in (MIC, OUTPUT) if len(r) > 2 and f"sink_name={n} " in r[2] + " "}


def prepare() -> None:
    import yaml

    for name in {MIC, OUTPUT} - set(sinks()):
        subprocess.run(["pactl", "load-module", "module-null-sink", f"sink_name={name}"], check=True, stdout=subprocess.DEVNULL)
    for name, text in (("serve.sh", SERVE), ("browse.sh", BROWSE)):
        (HOME / name).write_text(text)
        (HOME / name).chmod(0o755)
    path = APP / "pawn-assistant.yaml"
    c = yaml.safe_load(path.read_text())
    c["server"]["port"] = PORT
    c["audio"]["device"] = None
    c["wake"].update(model="hey_jarvis", harvest=False)
    c["languages"].update(allowed=["en", "it"], lock="auto")
    c["commands"]["pawn"].update(server_url=API, token="pawn-demo", unlock_code="2468", model="ollama@gemma4:e4b-it-qat")
    c["backends"]["models"]["phrase"] = "ollama@gemma4:e4b-it-qat"
    c["commands"]["browse"]["binary"] = str(HOME / "browse.sh")
    s3 = {"bucket": "demo-audio", "endpoint_url": "http://127.0.0.1:9100", "access_key": "demo", "secret_key": "demo-local-only"}
    c["recorder"]["s3"].update(s3, prefix="assistant")
    c["recorder"]["recording"]["output_dir"] = str(HOME / "takes")
    c["recorder"]["api"]["bind"] = ""
    c["debug"]["audio_dir"] = None
    path.write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
    if not (HOME / "state/pawn-assistant/device.json").exists():
        for d in httpx.get(f"{API}/v1/devices", headers=HEADERS).json()["devices"]:
            if d["name"] == "Desk computer":  # the seeded one has no app behind it
                httpx.delete(f"{API}/v1/devices/{d['device_id']}", headers=HEADERS)
        subprocess.run([str(HOME / "serve.sh"), "device", "register", "--name", "Desk computer"], check=True)


def health() -> dict[str, Any]:
    return httpx.get(f"{HUD}/health", timeout=5).json()


def idle(page: Page, limit: float = 60) -> None:
    """Until the assistant has finished what it is doing."""
    end = time.monotonic() + limit
    page.wait_for_timeout(500)
    while health()["state"] not in ("IDLE", "LISTEN") and time.monotonic() < end:
        page.wait_for_timeout(200)


def say(text: str) -> Path:
    """*text* as a WAV in Nora's voice, spoken by the demo server."""
    path = HOME / "said" / ("".join(ch for ch in text.lower() if ch.isalnum()) + ".wav")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        body = {"input": text, "voice": "bf_emma", "response_format": "wav", "model": "kokoro"}
        r = httpx.post(f"{API}/v1/audio/speech", headers=HEADERS, json=body, timeout=60)
        path.write_bytes(r.raise_for_status().content)
    return path


def play(*files: Path, gap: float = 0.9) -> None:
    for n, file in enumerate(files):
        time.sleep(gap if n else 0)
        subprocess.run(["paplay", f"--device={MIC}", str(file)], check=True)


def ask(page: Page, text: str) -> None:
    if page.locator(".dp-form").count() == 0:
        page.locator(".dp-toggle").click()
    page.locator(".dp-form input").fill(text)
    page.keyboard.press("Enter")
    idle(page)


def speak(page: Page, text: str, *, wake: bool = True) -> None:
    """Say it through the virtual microphone, after the wake word if the mic is closed."""
    play(*([say("Hey Jarvis.")] if wake else []), say(text))
    page.wait_for_timeout(1200)
    idle(page)


def speak_only(text: str) -> None:
    """The same without waiting for the answer; the mic may be open already."""
    play(*([] if health()["state"] == "LISTEN" else [say("Hey Jarvis.")]), say(text))


def desk() -> dict[str, Any]:
    rows = httpx.get(f"{API}/v1/devices", headers=HEADERS).json()["devices"]
    return next(d for d in rows if d["name"] == "Desk computer")


def command(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """What the agent does when it wants something from this laptop."""
    url = f"{API}/v1/devices/{desk()['device_id']}/commands"
    r = httpx.post(url, headers=HEADERS, json={"tool": tool, "args": args}, timeout=60)
    print(tool, args["op"], r.text[:400], flush=True)
    return r.json()


def start_over(page: Page) -> None:
    """No windows left from an earlier picture."""
    for _ in range(6):
        cancel = page.locator(".wm-win").get_by_role("button", name="Cancel", exact=True)
        close = page.locator(".wm-win").get_by_role("button", name="Close")
        button = cancel if cancel.count() else close
        if not button.count():
            return
        button.first.click()
        page.wait_for_timeout(500)


def hud(page: Page) -> None:
    speak(page, "What time is it?")
    page.wait_for_timeout(1500)
    speak(page, "Set a timer for ten minutes.")
    page.locator(".wm-win", has_text="minutes").wait_for(timeout=15000)
    page.wait_for_timeout(800)


def unlock(page: Page) -> None:
    ask(page, "unlock the sessions skills")
    if not page.locator(".kp-key").count():
        return
    for key in "2468":
        page.locator(".kp-key", has_text=key).first.dispatch_event("pointerdown")
    page.locator(".kp-key", has_text="OK").dispatch_event("pointerdown")
    idle(page)


def conversation(page: Page) -> None:
    ask(page, "new conversation")
    unlock(page)
    page.locator(".dp-toggle").click()
    answer(page)


def answer(page: Page) -> None:
    """Ask the question aloud and stop while the answer is being spoken.

    A small model often says goodbye with its answer: the conversation window closes then, and the
    transcript on the right still shows both.
    """
    speak_only(QUESTION)
    page.wait_for_timeout(4000)
    end = time.monotonic() + 40
    while EXPECT not in (seen := page.evaluate("document.body.innerText")).lower() and time.monotonic() < end:
        page.wait_for_timeout(250)
    if EXPECT not in seen.lower() or "_" in seen:
        raise SystemExit("take it again: the answer was not the one from the planner")
    page.wait_for_timeout(1500)


def recording(page: Page) -> None:
    httpx.post(f"{HUD}/api/recorder/start", json={"label": "Kestrel call"}, timeout=20).raise_for_status()
    threading.Thread(target=play, args=(RUNTIME / "audio/kestrel-call.wav",), daemon=True).start()
    dock = page.locator(".dock-prompt")
    for note in ("Ask for the new date in writing", "Second supplier: get a quote by Friday"):
        page.wait_for_timeout(5000)
        dock.locator("input").fill(note)
        dock.get_by_role("button", name="Note", exact=True).click()
    page.wait_for_timeout(4000)


def after_recording() -> None:
    httpx.post(f"{HUD}/api/recorder/stop", json={}, timeout=60)
    subprocess.run(["pkill", "-f", f"paplay --device={MIC}"])


def media(page: Page) -> None:
    ask(page, "play my latest article")
    page.locator(".dp-toggle").click()
    page.wait_for_timeout(5000)


def browser(page: Page) -> None:
    page.keyboard.press("m")
    row = page.locator(".mod-item", has_text="Lend my browser")
    if row.get_attribute("data-enabled") != "true":
        row.locator(".mod-switch").click()
    page.wait_for_timeout(2500)
    page.locator(".wm-win", has=page.locator(".mod-item")).get_by_role("button", name="Close").click()
    end = time.monotonic() + 75  # offered again at the next check of the browser
    while "browse_act" not in desk()["capabilities"] and time.monotonic() < end:
        page.wait_for_timeout(1000)
    site = {"url": "https://en.wikipedia.org/wiki/IP_code", "allowed_origins": ["en.wikipedia.org"], "op": "open"}
    tab = command("browse_act", site)["result"]["tab"]
    fill = {"op": "fill", "tab": tab, "selector": "input[name=search]", "value": "ingress protection", "submit": True}
    threading.Thread(target=command, args=("browse_act", fill), daemon=True).start()
    page.locator(".cf").wait_for(timeout=20000)
    page.wait_for_timeout(1200)


def after_browser(page: Page) -> None:
    page.locator(".cf").get_by_role("button", name="Deny").click()
    page.wait_for_timeout(500)


def pill(page: Page) -> None:
    page.wait_for_timeout(800)


SHOTS: dict[str, tuple[Callable[[Page], None], dict[str, int], str]] = {
    "assistant-hud": (hud, SIZE, "/"),
    "assistant-conversation": (conversation, SIZE, "/"),
    "assistant-browser": (browser, SIZE, "/"),
    "assistant-recording": (recording, {"width": 1760, "height": 1100}, "/"),
    "assistant-media": (media, SIZE, "/"),
    "assistant-pill": (pill, {"width": 300, "height": 100}, "/pill"),  # the size of the desktop app's window
}


def film() -> None:
    """The clip: one spoken question, from the wake word to the answer."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        b = p.chromium.launch()
        first = b.new_page(viewport=SIZE)
        first.goto(HUD)
        ask(first, "new conversation")
        unlock(first)
        ask(first, "that's all")
        first.close()
        ctx = b.new_context(viewport=SIZE, record_video_dir=tmp, record_video_size=SIZE, locale="en-GB", timezone_id="Europe/Rome")
        page = ctx.new_page()
        page.goto(HUD)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(CLIPS / "assistant-orb.png"))
        answer(page)
        page.wait_for_timeout(4000)
        hits = leaks.find(page.evaluate("document.body.innerText"))
        ctx.close()
        b.close()
        if hits:
            raise SystemExit(f"LEAK {hits}")
        raw = next(f for f in Path(tmp).glob("*.webm"))
        encode = ["-an", "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", "-row-mt", "1", "-threads", "4"]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "2.2", "-i", str(raw), *encode, str(CLIPS / "assistant-orb.webm")], check=True)
    print("assistant-orb: ok", flush=True)


# Shown small on the page: only the part of the window that matters (x, y, width, height).
CLIP = {"assistant-browser": (102, 182, 720, 450), "assistant-media": (20, 100, 720, 450), "assistant-recording": (20, 290, 1240, 775)}


def main(names: list[str]) -> int:
    bad = 0
    with sync_playwright() as p:
        b = p.chromium.launch()
        for name in names or SHOTS:
            act, size, route = SHOTS[name]
            ctx = b.new_context(viewport=size, device_scale_factor=2, locale="en-GB", timezone_id="Europe/Rome")
            page = ctx.new_page()
            page.goto(HUD + route)
            page.wait_for_timeout(700)
            if route == "/":
                start_over(page)
            act(page)
            hits = leaks.find(page.evaluate("document.body.innerText"))
            clip = dict(zip(("x", "y", "width", "height"), CLIP[name])) if name in CLIP else None
            page.screenshot(path=str(OUT / f"{name}.png"), clip=clip)
            if hits:
                (OUT / f"{name}.png").unlink()
            bad += bool(hits)
            print(f"{name}: {'LEAK ' + str(hits) if hits else 'ok'}", flush=True)
            if name == "assistant-browser":
                after_browser(page)
            ctx.close()
            if name == "assistant-recording":
                after_recording()
        b.close()
    return bad


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["prepare"]:
            prepare()
        case ["remove"]:
            for module in sinks().values():
                subprocess.run(["pactl", "unload-module", module], check=True)
        case ["film"]:
            film()
        case names:
            raise SystemExit(main(names))
