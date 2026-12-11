"""Watch me: turn a Browse ``demonstrate`` recording into a workflow draft.

Browse 0.1.5's recorder (``crates/browse-relay/src/demonstrate.rs``) injects
capture-phase ``click`` / ``input`` / ``change`` listeners and returns
``{startedUrl, steps, summary}`` when the user clicks Continue. Steps:

- ``{kind: "click", selector, role?, name?}``: only on actionable elements
  (button, link, summary, role=button|link|tab|menuitem).
- ``{kind: "fill", selector, value, redacted?}``: one per ``input`` event, so
  typing gives one step per keystroke with the field's whole value; passwords
  come back as ``value: ""`` with ``redacted: true``.
- ``{kind: "check", selector, checked}``, ``{kind: "select", selector, value}``.
- navigations (``kind: "navigate"``; ``url``).

Samples: ``contracts/browse/demonstrate/``.

Because clicks on plain areas (an answer ``div``) are not recorded, the page
areas a workflow writes to and reads from are **marked** with a separate
picker (:func:`pick_code`): an overlay in the tab that highlights what is under
the pointer, swallows the click (so marking the Send button does not send) and
returns a stable selector, plus a broader ``group`` selector for "the last of
these" reads.

:func:`draft` makes the workflow body the portal editor shows: recorded steps
before the message become the setup script (typed values become params), the
last typed field becomes the ``write`` slot (``submit`` when the field emptied
itself, i.e. Enter sent it), a click right after it becomes the ``click``
slot, and marks add slots and run steps. Nothing here saves or approves.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Callable, Optional
from urllib.parse import urlparse

USES = ("setup", "write", "click", "skip")
MARK_ROLES = ("write", "read", "click", "ready")
MAX_STEPS = 400
DEFAULT_RECORD_S = 900
DEFAULT_PICK_S = 180

# ── recording → steps ─────────────────────────────────────────────────────


def normalize(raw_steps: Any) -> list[dict[str, Any]]:
    """Recorder steps, cleaned: keystroke fills collapsed, passwords marked.

    A field that was typed into and then emptied (a chat box after Enter) is
    one fill with ``submitted: true`` and the text that was sent.
    """
    out: list[dict[str, Any]] = []
    for raw in list(raw_steps or [])[:MAX_STEPS]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or raw.get("type") or "")
        selector = str(raw.get("selector") or "")
        if kind in ("navigate", "navigation", "goto"):
            url = str(raw.get("url") or raw.get("to") or "")
            if url.startswith(("http://", "https://")):
                if out and out[-1]["kind"] == "navigate":
                    out[-1]["url"] = url  # redirects: keep where it landed
                else:
                    out.append({"kind": "navigate", "url": url})
            continue
        if not selector:
            continue
        if kind == "fill":
            value = str(raw.get("value") or "")
            secret = bool(raw.get("redacted"))
            last = out[-1] if out else None
            if last and last["kind"] == "fill" and last["selector"] == selector:
                if value:
                    last["value"] = value
                    last.pop("submitted", None)
                elif last.get("value"):
                    last["submitted"] = True
                last["secret"] = last.get("secret") or secret
                continue
            step = {"kind": "fill", "selector": selector, "value": "" if secret else value}
            if secret:
                step["secret"] = True
            out.append(step)
        elif kind == "click":
            step = {"kind": "click", "selector": selector}
            for key in ("role", "name"):
                if raw.get(key):
                    step[key] = str(raw[key])[:120]
            out.append(step)
        elif kind == "check":
            out.append({"kind": "check", "selector": selector, "checked": bool(raw.get("checked"))})
        elif kind == "select":
            out.append(
                {"kind": "select", "selector": selector, "value": str(raw.get("value") or "")}
            )
    # A fill that ended empty and was never sent carries nothing.
    return [
        s for s in out if not (s["kind"] == "fill" and not s.get("value") and not s.get("secret"))
    ]


_ATTR_RE = re.compile(
    r'\[(?:aria-label|name|data-testid|data-test|data-tid|placeholder)="([^"]+)"\]'
)


def field_name(step: dict[str, Any], taken: set[str]) -> str:
    """A param name for a typed field: from its label-ish attribute or id."""
    sel = step.get("selector") or ""
    m = _ATTR_RE.search(sel)
    base = m.group(1) if m else ""
    if not base:
        ident = re.match(r"#([A-Za-z][\w-]*)", sel)
        base = ident.group(1) if ident and not re.search(r"\d{3,}", ident.group(1)) else ""
    base = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")[:24] or "text"
    if not base[0].isalpha():
        base = "f_" + base
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def default_uses(steps: list[dict[str, Any]]) -> list[str]:
    """setup | write | click | skip for each step (see the module doc)."""
    uses = ["setup"] * len(steps)
    typed = [i for i, s in enumerate(steps) if s["kind"] == "fill" and not s.get("secret")]
    for i, s in enumerate(steps):
        if s["kind"] == "fill" and s.get("secret"):
            uses[i] = "skip"
    if not typed:
        return uses
    last = typed[-1]
    uses[last] = "write"
    j = last + 1
    while j < len(steps) and steps[j]["kind"] == "navigate":
        j += 1
    if j < len(steps) and steps[j]["kind"] == "click" and not steps[last].get("submitted"):
        uses[j] = "click"
        j += 1
    for k in range(j, len(steps)):
        uses[k] = "skip"
    return uses


# ── draft ─────────────────────────────────────────────────────────────────


def _js(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def setup_script(
    steps: list[dict[str, Any]], uses: list[str], params: dict[int, str], started_url: str
) -> str:
    """The setup script for the steps used as ``setup``."""
    lines = [f"// Recorded with Watch me on {date.today().isoformat()}. Runs before the slots."]
    prev = ""
    for i, (s, use) in enumerate(zip(steps, uses)):
        if s["kind"] == "fill" and s.get("secret"):
            lines.append(
                f"// A password was typed into {s['selector']}: not recorded. Sign in once in the Browser tab instead."
            )
            continue
        if use != "setup":
            continue
        loc = f"page.locator({_js(s.get('selector', ''))})"
        if s["kind"] == "navigate":
            # A navigation right after a click is that click's result.
            if prev != "click" and s["url"] != started_url:
                lines.append(f"await page.goto({_js(s['url'])});")
        elif s["kind"] == "click":
            note = f"  // {s['name']}" if s.get("name") else ""
            lines.append(f"await {loc}.click();{note}")
        elif s["kind"] == "fill":
            value = f"params.{params[i]}" if i in params else _js(s.get("value", ""))
            lines.append(f"await {loc}.fill({value});")
            if s.get("submitted"):
                lines.append('await page.keyboard.press("Enter");')
        elif s["kind"] == "check":
            lines.append(f"await {loc}.{'check' if s['checked'] else 'uncheck'}();")
        elif s["kind"] == "select":
            lines.append(f"await {loc}.selectOption({_js(s['value'])});")
        prev = s["kind"]
    lines.append("return { ready: true };")
    return "\n".join(lines)


def _slot_name(base: str, slots: dict[str, Any]) -> str:
    base = re.sub(r"[^a-z0-9_]+", "_", base.lower()).strip("_")[:24] or "area"
    if not base[0].isalpha():
        base = "a_" + base
    name, n = base, 2
    while name in slots:
        name, n = f"{base}_{n}", n + 1
    return name


def draft(
    recording: Optional[dict[str, Any]],
    *,
    name: str = "",
    url: str = "",
    uses: Optional[list[str]] = None,
    param_names: Optional[dict[int, str]] = None,
    marks: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """A workflow body (``name``, ``start_url``, ``origins``, ``script``,
    ``params``, ``slots``, ``run``, ``steps``) plus ``recorded``: the steps
    with the use and param name each got, for the editor to change."""
    recording = recording or {}
    steps = normalize(recording.get("steps"))
    start = str(recording.get("started_url") or recording.get("startedUrl") or url or "")
    if not start and steps and steps[0]["kind"] == "navigate":
        start = steps[0]["url"]
    chosen = list(uses or [])
    defaults = default_uses(steps)
    if len(chosen) != len(steps) or any(u not in USES for u in chosen):
        chosen = defaults
    taken: set[str] = set()
    params: dict[int, str] = {}
    spec_params: list[dict[str, Any]] = []
    for i, s in enumerate(steps):
        if s["kind"] != "fill" or s.get("secret") or chosen[i] not in ("setup", "write"):
            continue
        wanted = (param_names or {}).get(i) or ""
        wanted = re.sub(r"[^a-z0-9_]+", "_", wanted.lower()).strip("_")
        if not wanted and chosen[i] == "write" and "text" not in taken:
            wanted = "text"  # the message the workflow sends
        pname = (
            wanted
            if wanted and wanted[0].isalpha() and wanted not in taken
            else field_name(s, taken)
        )
        taken.add(pname)
        params[i] = pname
        spec_params.append(
            {
                "name": pname,
                "description": "",
                "required": True,
                "example": s.get("value", "")[:200],
            }
        )
    slots: dict[str, dict[str, Any]] = {}
    writes: list[dict[str, Any]] = []
    clicks: list[dict[str, Any]] = []
    reads: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    for i, s in enumerate(steps):
        if chosen[i] == "write" and s["kind"] == "fill" and i in params:
            slot = _slot_name("message" if not slots else params[i], slots)
            slots[slot] = {"selector": s["selector"], "role": "write"}
            writes.append({"write": slot, "from": params[i], "submit": bool(s.get("submitted"))})
        elif chosen[i] == "click" and s["kind"] == "click":
            slot = _slot_name(s.get("name") or "send", slots)
            slots[slot] = {"selector": s["selector"], "role": "click"}
            clicks.append({"click": slot})
    for mark in marks or []:
        role = str(mark.get("role") or "read")
        selector = str(mark.get("selector") or "").strip()
        if role not in MARK_ROLES or not selector:
            continue
        slot = _slot_name(str(mark.get("name") or role), slots)
        spec: dict[str, Any] = {"selector": selector, "role": role}
        if role == "read":
            spec["mode"] = str(mark.get("mode") or "last")
            reads.append({"read": slot, "new": True})
        elif role == "ready":
            waits.append({"wait": slot})
        elif role == "click" and not clicks:
            clicks.append({"click": slot})
        elif role == "write" and not writes:
            if not spec_params:
                spec_params.append(
                    {"name": "text", "description": "What to write", "required": True}
                )
            # Enter sends unless a click slot does.
            writes.append({"write": slot, "from": spec_params[-1]["name"], "submit": True})
        if mark.get("description"):
            spec["description"] = str(mark["description"])[:200]
        slots[slot] = spec
    if clicks:
        for w in writes:
            w["submit"] = False
    for r in reads:
        # Only wait for a new answer when the run sends something first.
        r["new"] = bool(clicks or any(w["submit"] for w in writes))
    run = waits + writes + clicks + reads
    origins: list[str] = []
    for u in [start] + [s["url"] for s in steps if s["kind"] == "navigate"]:
        host = urlparse(u).hostname or ""
        if host and host not in origins:
            origins.append(host)
    summary = recording.get("summary")
    if isinstance(summary, list):
        summary = "\n".join(str(x) for x in summary)
    return {
        "body": {
            "name": name.strip() or (urlparse(start).hostname or "workflow"),
            "start_url": start,
            "origins": origins,
            "script": setup_script(steps, chosen, params, start),
            "params": spec_params,
            "slots": slots,
            "run": run,
            "steps": str(summary or "").strip()[:2000],
        },
        "recorded": [
            {**s, "use": chosen[i], **({"param": params[i]} if i in params else {})}
            for i, s in enumerate(steps)
        ],
    }


# ── the picker (mark mode) ────────────────────────────────────────────────

_PICK_FN = r"""(opts) => new Promise((resolve) => {
  const esc = (v) => CSS.escape(v);
  // Generated names: long numbers or hex, React/Ember ids, and CSS-in-JS atomic
  // classes such as Fluent UI's Griffel output ("f18zxyen", "r1qnnbg5").
  const dynamic = (v) => /\d{3,}|[a-f0-9]{8,}|^:r|__[a-z0-9_-]*\d|^ember|^react|^css-|^sc-/i.test(v) || /^(?=[a-z0-9]*\d)[a-z][a-z0-9]{4,8}$/.test(v);
  const ATTRS = ["data-tid", "data-testid", "data-test", "data-qa", "aria-label", "name", "placeholder", "role", "title"];
  const unique = (s) => { try { return document.querySelectorAll(s).length === 1; } catch (e) { return false; } };
  const count = (s) => { try { return document.querySelectorAll(s).length; } catch (e) { return 0; } };
  const attrSel = (el) => {
    const tag = el.tagName.toLowerCase();
    for (const a of ATTRS) {
      const v = el.getAttribute(a);
      if (v && v.length < 80 && !dynamic(v)) return `${tag}[${a}="${esc(v)}"]`;
    }
    return null;
  };
  const uniqueSel = (el) => {
    if (el.id && !dynamic(el.id) && unique("#" + esc(el.id))) return "#" + esc(el.id);
    const own = attrSel(el);
    if (own && unique(own)) return own;
    const parts = [];
    let n = el;
    while (n && n.nodeType === 1 && n !== document.documentElement && parts.length < 7) {
      let part = attrSel(n);
      if (!part) {
        part = n.tagName.toLowerCase();
        const sib = Array.from(n.parentElement ? n.parentElement.children : []).filter((c) => c.tagName === n.tagName);
        if (sib.length > 1) part += `:nth-of-type(${sib.indexOf(n) + 1})`;
      }
      parts.unshift(part);
      const s = parts.join(" > ");
      if (unique(s)) return s;
      n = n.parentElement;
    }
    return parts.join(" > ");
  };
  const classSel = (el) => {
    const cls = Array.from(el.classList).filter((c) => !dynamic(c)).slice(0, 2);
    return cls.length ? el.tagName.toLowerCase() + cls.map((c) => "." + esc(c)).join("") : null;
  };
  const groupSel = (el) => {
    const own = attrSel(el) || classSel(el);
    if (own) return own;
    // Only generated class names: name it by the nearest ancestor with a stable one.
    let n = el.parentElement;
    for (let i = 0; n && n !== document.body && i < 6; i += 1, n = n.parentElement) {
      const up = attrSel(n) || classSel(n);
      if (up && count(up) > 0) return up;
    }
    return el.tagName.toLowerCase();
  };
  const lift = (el) => {
    if (opts.role === "write") return el.closest("input, textarea, [contenteditable=''], [contenteditable='true'], [role='textbox']") || el;
    if (opts.role === "click") return el.closest("button, a[href], [role='button'], [role='link'], [role='menuitem'], [role='tab'], input[type='submit']") || el;
    return el;
  };
  const describe = (el) => {
    const group = groupSel(el);
    const role = el.getAttribute("role") || ({ BUTTON: "button", A: "link", INPUT: "textbox", TEXTAREA: "textbox", SELECT: "combobox" })[el.tagName] || (el.isContentEditable ? "textbox" : "");
    const name = (el.getAttribute("aria-label") || el.getAttribute("placeholder") || el.getAttribute("title") || "").trim();
    return {
      selector: uniqueSel(el),
      group,
      group_count: count(group),
      tag: el.tagName.toLowerCase(),
      role,
      name: name.slice(0, 120),
      text: ((el.innerText || el.value || el.textContent || "") + "").trim().slice(0, 300),
      editable: !!(el.isContentEditable || ["INPUT", "TEXTAREA"].includes(el.tagName)),
    };
  };
  const ours = new Set();
  const box = document.createElement("div");
  box.style.cssText = "position:fixed;pointer-events:none;z-index:2147483647;border:2px solid #ff3d7f;background:rgba(255,61,127,.12);border-radius:3px;left:-9px;top:-9px;width:0;height:0";
  const label = document.createElement("div");
  label.textContent = opts.prompt + "  (Esc cancels)";
  label.style.cssText = "position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:2147483647;background:#111;color:#fff;font:13px/1.3 system-ui,sans-serif;padding:7px 14px;border-radius:7px;pointer-events:none;box-shadow:0 2px 10px rgba(0,0,0,.4)";
  ours.add(box); ours.add(label);
  document.documentElement.append(box, label);
  const under = (e) => e.composedPath().find((n) => n instanceof Element && !ours.has(n));
  let cur = null;
  const move = (e) => {
    const t = under(e);
    if (!t) return;
    cur = lift(t);
    const r = cur.getBoundingClientRect();
    Object.assign(box.style, { left: r.left + "px", top: r.top + "px", width: r.width + "px", height: r.height + "px" });
  };
  const stop = (e) => { e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation(); };
  const swallowed = ["mousedown", "mouseup", "pointerdown", "pointerup", "dblclick", "submit"];
  let timer = null;
  const finish = (value) => {
    clearTimeout(timer);
    document.removeEventListener("mousemove", move, true);
    document.removeEventListener("click", click, true);
    document.removeEventListener("keydown", key, true);
    for (const ev of swallowed) document.removeEventListener(ev, stop, true);
    box.remove(); label.remove();
    resolve(value);
  };
  const click = (e) => { stop(e); const t = under(e); const el = t ? lift(t) : cur; if (el) finish(describe(el)); };
  const key = (e) => { if (e.key === "Escape") { stop(e); finish({ cancelled: true }); } };
  document.addEventListener("mousemove", move, true);
  document.addEventListener("click", click, true);
  document.addEventListener("keydown", key, true);
  for (const ev of swallowed) document.addEventListener(ev, stop, true);
  timer = setTimeout(() => finish({ timed_out: true }), opts.timeoutMs);
})"""


def pick_code(prompt: str, role: str, timeout_s: float = DEFAULT_PICK_S) -> str:
    """``execute`` code that lets the user point at one page area."""
    opts = {"prompt": prompt[:200], "role": role, "timeoutMs": int(timeout_s * 1000)}
    return f"return await page.evaluate({_PICK_FN}, {_js(opts)});"


def pick_selector(pick: dict[str, Any], role: str, mode: str = "") -> str:
    """The selector a mark should keep: the group for multi-match reads."""
    group, count = str(pick.get("group") or ""), int(pick.get("group_count") or 0)
    if role == "read" and mode in ("last", "all", "stable", "") and group and count > 1:
        return group
    return str(pick.get("selector") or group)


# ── browser side (server worker) ──────────────────────────────────────────


def run_browse_demonstrate(
    browser: Any,
    args: dict[str, Any],
    *,
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
    **_: Any,
) -> dict[str, Any]:
    """Execute validated ``browse_demonstrate`` args.

    ``record`` opens a kept tab, reports it through *progress* (so the portal
    can show it in the Browser tab), then waits for the user's Continue.
    ``pick`` runs the marker in that tab; ``close`` closes it.
    """
    from pawn_server.core.browser.commands import (  # noqa: PLC0415
        TAB_GROUP,
        _nav_fields,
        _tab_value,
    )

    op = args["op"]
    if op == "close":
        browser.call("tabs", {"action": "close", "tab": _tab_value(args["tab"])}, timeout=10)
        return {"op": op, "tab": args["tab"]}

    def open_kept() -> dict[str, Any]:
        nav = browser.call(
            "navigate",
            {
                "url": args["url"],
                "readOnly": False,
                "allowedOrigins": list(args.get("allowed_origins") or []),
                "group": TAB_GROUP,
                "keepOpen": True,
                "waitUntil": "load",
                "timeout": 30000,
            },
            timeout=40,
        )
        if not isinstance(nav, dict) or nav.get("tab") in (None, ""):
            raise RuntimeError(f"navigate gave no tab: {str(nav)[:200]}")
        head = {"op": op, "tab": str(nav["tab"]), "url": str(nav.get("url") or args["url"])}
        head.update(_nav_fields(nav))
        if progress is not None:
            progress({**head, "phase": "recording" if op == "record" else "picking"})
        return head

    if op == "pick":
        head = open_kept() if not args.get("tab") else {"op": op, "tab": str(args["tab"])}
        wait = float(args.get("timeout_s") or DEFAULT_PICK_S)
        code = pick_code(
            str(args.get("prompt") or "Click the page area"), args.get("role") or "read", wait
        )
        out = browser.call(
            "execute",
            {"code": code, "tab": _tab_value(head["tab"]), "timeoutMs": int((wait + 10) * 1000)},
            timeout=wait + 20,
        )
        return {**head, "pick": out if isinstance(out, dict) else {"value": out}}
    wait = float(args.get("timeout_s") or DEFAULT_RECORD_S)
    head = open_kept()
    tab = _tab_value(head["tab"])
    try:
        out = browser.call(
            "demonstrate",
            {
                "tab": tab,
                "message": str(args.get("message") or "Show Pawn the steps, then click Continue"),
                "timeoutSeconds": int(wait),
            },
            timeout=wait + 30,
        )
    except Exception:
        try:
            browser.call("tabs", {"action": "close", "tab": tab}, timeout=10)
        except Exception:  # noqa: BLE001
            pass
        raise
    out = out if isinstance(out, dict) else {"steps": []}
    return {
        **head,
        "phase": "done",
        "started_url": str(out.get("startedUrl") or head["url"]),
        "steps": out.get("steps") or [],
        "summary": out.get("summary") or "",
    }
