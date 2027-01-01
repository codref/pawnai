"""Run ``browse_*`` device commands against a Browse relay; describe results.

The same handler serves the server browser (:mod:`.worker`). A desktop
assistant implementing the same contract would post the same result shapes.
Every tab is limited to the origins in the command that opened it.
``browse_read`` tabs are read-only (Browse refuses input on them); only
``browse_act`` ``open`` gives a tab that accepts clicks and typing.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Protocol

#: Tab group shown in the browser for Pawn's tabs.
TAB_GROUP = "pawn"

_PAGE_TEXT = """const r = await page.evaluate(() => {
  const seen = new Set();
  const links = [];
  for (const a of document.querySelectorAll('a[href]')) {
    const href = a.href;
    if (!/^https?:/.test(href) || href.split('#')[0] === location.href.split('#')[0]) continue;
    const text = (a.innerText || a.getAttribute('aria-label') || a.title || '')
      .replace(/\\s+/g, ' ').trim().slice(0, 120);
    if (!text || seen.has(href)) continue;
    seen.add(href);
    links.push([text, href]);
    if (links.length >= 200) break;
  }
  const out = {
    title: document.title,
    url: location.href,
    text: ((document.body && document.body.innerText) || '').slice(0, MAX_TEXT_JS),
    links,
    lang: document.documentElement.lang || '',
  };
  return out;
});
return r;"""

#: ``browse execute`` returns at most 100 000 characters of a value (the rest
#: is replaced by a note, which breaks the JSON), so the text is clipped here
#: and the rendered HTML is fetched in slices.
MAX_TEXT_JS = 60_000
#: Rendered HTML kept for the server-side reader (``html: true``), in characters.
MAX_HTML = 1_200_000
#: One slice of that HTML per ``execute`` (JSON escaping can grow it a little).
HTML_CHUNK = 40_000

_PAGE_HTML = """const r = await page.evaluate(() => {
  if (HTML_OFFSET === 0 || typeof window.__pawnHtml !== 'string') {
    // The DOM as rendered (after scripts ran), without the heavy parts the
    // server-side article extractor ignores anyway.
    const doc = document.documentElement.cloneNode(true);
    doc.querySelectorAll('script,style,noscript,svg,iframe,canvas,template,link[rel=stylesheet]')
      .forEach((n) => n.remove());
    window.__pawnHtml = ('<!doctype html>' + doc.outerHTML).slice(0, MAX_HTML);
  }
  const h = window.__pawnHtml;
  const part = h.slice(HTML_OFFSET, HTML_OFFSET + HTML_CHUNK);
  if (HTML_OFFSET + HTML_CHUNK >= h.length) delete window.__pawnHtml;
  return { part, total: h.length };
});
return r;"""


def _page_text_code() -> str:
    return _PAGE_TEXT.replace("MAX_TEXT_JS", str(MAX_TEXT_JS))


def _page_html_code(offset: int) -> str:
    return (
        _PAGE_HTML.replace("HTML_OFFSET", str(offset))
        .replace("HTML_CHUNK", str(HTML_CHUNK))
        .replace("MAX_HTML", str(MAX_HTML))
    )


def _execute(browser: "Caller", code: str, tab: Any, timeout: float) -> Any:
    return browser.call(
        "execute",
        {"code": code, "tab": _tab_value(tab), "timeoutMs": int(timeout * 1000)},
        timeout=timeout + 5,
    )


def _page_html(browser: "Caller", tab: Any, timeout: float) -> str:
    parts: list[str] = []
    offset = 0
    while True:
        out = _execute(browser, _page_html_code(offset), tab, timeout)
        if not isinstance(out, dict) or not isinstance(out.get("part"), str):
            raise RuntimeError(f"unexpected page html result: {str(out)[:200]}")
        parts.append(out["part"])
        offset += HTML_CHUNK
        if offset >= int(out.get("total") or 0) or not out["part"]:
            return "".join(parts)


#: Links kept in a page text result (text, absolute URL), in page order.
MAX_LINKS = 120


class Caller(Protocol):
    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any: ...


def _tab_value(tab: Any) -> Any:
    text = str(tab).strip()
    return int(text) if text.isdigit() else text


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clip(text: str, limit: int) -> dict[str, Any]:
    text = clean_text(text)
    return {"text": text[:limit], "chars": len(text), "truncated": len(text) > limit}


def _page_text(
    browser: Caller, tab: Any, limit: int, timeout: float, *, html: bool = False
) -> dict[str, Any]:
    out = _execute(browser, _page_text_code(), tab, timeout)
    if not isinstance(out, dict):
        raise RuntimeError(f"unexpected page text result: {str(out)[:200]}")
    result = {
        "title": out.get("title") or "",
        "url": out.get("url") or "",
        **_clip(str(out.get("text") or ""), limit),
    }
    links = clean_links(out.get("links"))
    if links:
        result["links"] = links
    if html:
        result["html"] = _page_html(browser, tab, timeout)[:MAX_HTML]
        result["lang"] = str(out.get("lang") or "")[:20]
    return result


def clean_links(raw: Any, limit: int = MAX_LINKS) -> list[list[str]]:
    """``[[text, url], …]`` from a page: http(s) only, deduplicated, capped."""
    out: list[list[str]] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        text, url = (" ".join(str(item[0]).split())[:120], str(item[1]).strip()[:2000])
        if not text or not re.match(r"https?://", url) or url in seen:
            continue
        seen.add(url)
        out.append([text, url])
        if len(out) >= limit:
            break
    return out


def _open_tab(
    browser: Caller, args: dict[str, Any], *, read_only: bool, timeout: float
) -> dict[str, Any]:
    """Open a tab. Over Tor (``retry_open``) a load that fails early gets a second
    try: the first contact with an onion site often breaks on a stale circuit."""
    started = time.monotonic()
    try:
        return _open_tab_once(browser, args, read_only=read_only, timeout=timeout)
    except Exception:
        left = timeout - (time.monotonic() - started)
        if not getattr(browser, "retry_open", False) or left < timeout / 2:
            raise
        return _open_tab_once(browser, args, read_only=read_only, timeout=left)


def _open_tab_once(
    browser: Caller, args: dict[str, Any], *, read_only: bool, timeout: float
) -> dict[str, Any]:
    try:
        nav = browser.call(
            "navigate",
            {
                "url": args["url"],
                "readOnly": read_only,
                "allowedOrigins": list(args.get("allowed_origins") or []),
                "group": TAB_GROUP,
                "waitUntil": "load",
                "timeout": int(max(timeout - 1.0, 1.0) * 1000),
            },
            timeout=timeout,
        )
    except Exception as exc:
        # A failed load still opens a tab ("Opened tab 123, but loading … failed").
        opened = re.search(r"Opened tab (\d+)", str(exc))
        if opened:
            try:
                browser.call("tabs", {"action": "close", "tab": int(opened.group(1))}, timeout=10)
            except Exception:  # noqa: BLE001 — Browse closes idle tabs anyway
                pass
        raise
    if not isinstance(nav, dict) or nav.get("tab") in (None, ""):
        raise RuntimeError(f"navigate gave no tab: {str(nav)[:200]}")
    return nav


def _nav_fields(nav: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("url", "title", "status"):
        if nav.get(key) not in (None, ""):
            out[key] = nav[key]
    for key in ("challenge", "warning", "pending", "dialog"):
        if nav.get(key):
            out[key] = nav[key] if isinstance(nav[key], (str, bool, int)) else str(nav[key])
    if nav.get("newTabs"):
        out["new_tabs"] = [str(t.get("tab") if isinstance(t, dict) else t) for t in nav["newTabs"]]
    return out


def _snapshot(
    browser: Caller, tab: Any, limit: int, timeout: float, *, controls: bool = False
) -> dict[str, Any]:
    """The page outline. Browse scopes it to ``<main>``; acting needs every
    control on the page instead (search boxes and filters sit in headers and
    sidebars), which ``interactive`` lists without the prose."""
    args: dict[str, Any] = {"tab": _tab_value(tab)}
    if controls:
        args["interactive"] = True
    out = browser.call("snapshot", args, timeout=timeout)
    return {"outline": True, **_clip(out if isinstance(out, str) else str(out), limit)}


#: How long a freshly opened page over Tor may stay blank before it is read as is.
SETTLE_S = 10.0
_BLANK = ("", "(the page has nothing to show)")


def _when_drawn(browser: Caller, read: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Read a page that was just opened. Over Tor many pages draw themselves
    with scripts that arrive after ``load``: read again while it is blank."""
    result = read()
    deadline = time.monotonic() + SETTLE_S
    while (
        getattr(browser, "retry_open", False)
        and str(result.get("text") or "").strip() in _BLANK
        and time.monotonic() < deadline
    ):
        time.sleep(0.5)
        result = read()
    return result


def run_browse_read(
    browser: Caller, args: dict[str, Any], *, max_chars: int = 12000, timeout: float = 35.0
) -> dict[str, Any]:
    """Execute validated ``browse_read`` args; return the result payload."""
    op = args["op"]
    limit = int(args.get("max_chars") or max_chars)
    if op == "open":
        nav = _open_tab(browser, args, read_only=True, timeout=timeout)
        result: dict[str, Any] = {
            "op": op,
            "tab": str(nav["tab"]),
            "url": args["url"],
            "title": "",
            **_nav_fields(nav),
        }
        if args.get("text", True):
            html = bool(args.get("html"))
            result.update(
                _when_drawn(
                    browser,
                    lambda: _page_text(browser, nav["tab"], limit, timeout, html=html),
                )
            )
        return result
    if op == "text":
        page = _page_text(browser, args["tab"], limit, timeout, html=bool(args.get("html")))
        return {"op": op, "tab": args["tab"], **page}
    if op == "snapshot":
        return {"op": op, "tab": args["tab"], **_snapshot(browser, args["tab"], limit, timeout)}
    if op == "close":
        browser.call("tabs", {"action": "close", "tab": _tab_value(args["tab"])}, timeout=timeout)
        return {"op": op, "tab": args["tab"]}
    raise ValueError(f"unknown op {op}")


def _target(args: dict[str, Any]) -> dict[str, Any]:
    return {k: args[k] for k in ("ref", "selector") if args.get(k)}


def _short(value: Any, limit: int = 1500) -> Any:
    """Browse's own action report, kept small for the model."""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, default=str)
        return value if len(text) <= limit else text[:limit] + "…"
    return str(value)[:limit] if value is not None else None


def run_browse_act(
    browser: Caller, args: dict[str, Any], *, max_chars: int = 12000, timeout: float = 35.0
) -> dict[str, Any]:
    """Execute validated ``browse_act`` args, then read the page as ``after`` says."""
    op = args["op"]
    limit = int(args.get("max_chars") or max_chars)
    if op == "open":
        nav = _open_tab(browser, args, read_only=False, timeout=timeout)
        tab: Any = nav["tab"]
        result: dict[str, Any] = {"op": op, "tab": str(tab), "url": args["url"], **_nav_fields(nav)}
    else:
        tab = _tab_value(args["tab"])
        result = {"op": op, "tab": str(args["tab"])}
        base: dict[str, Any] = {"tab": tab, "timeout": int(min(timeout, 20.0) * 1000)}
        if op == "click":
            out = browser.call("click", {**base, **_target(args)}, timeout=timeout)
        elif op == "fill":
            out = browser.call(
                "fill",
                {**base, **_target(args), "value": args["value"], "submit": args["submit"]},
                timeout=timeout,
            )
        elif op == "type":
            out = browser.call(
                "type",
                {**base, **_target(args), "text": args["text"], "submit": args["submit"]},
                timeout=timeout,
            )
        elif op == "press":
            out = browser.call(
                "press", {**base, **_target(args), "key": args["key"]}, timeout=timeout
            )
        elif op == "select":
            out = browser.call(
                "select", {**base, **_target(args), "values": args["value"]}, timeout=timeout
            )
        elif op == "scroll":
            move = {"up": {"deltaY": -800}, "down": {"deltaY": 800}}.get(args["to"]) or {
                "to": args["to"]
            }
            out = browser.call("scroll", {**base, **move}, timeout=timeout)
        elif op == "goto":
            out = browser.call(
                "navigate", {**base, "url": args["url"], "waitUntil": "load"}, timeout=timeout
            )
        elif op == "back":
            out = browser.call("navigate", {**base, "action": "back"}, timeout=timeout)
        elif op == "wait":
            wait = {"text": args["text"]} if args.get("text") else {"ms": args["ms"]}
            out = browser.call(
                "wait_for", {**base, **wait, "timeout": int(args["ms"])}, timeout=timeout
            )
        else:
            raise ValueError(f"unknown op {op}")
        if isinstance(out, dict):
            result.update(_nav_fields(out))
        result["done"] = _short(out)
    after = args.get("after", "snapshot")
    if after == "snapshot":

        def outline() -> dict[str, Any]:
            return _snapshot(browser, tab, limit, timeout, controls=True)

        result.update(_when_drawn(browser, outline) if op == "open" else outline())
    elif after == "text":
        result.update(_page_text(browser, tab, limit, timeout))
    return result


#: Hosts that only ever show a sign-in page.
LOGIN_HOSTS = (
    "login.microsoftonline.com",
    "login.live.com",
    "login.microsoft.com",
    "accounts.google.com",
    "github.com/login",
    "auth0.com",
    "okta.com",
)
_LOGIN_PATH = re.compile(r"/(log-?in|sign-?in|signon|sso|oauth2?|authorize|auth)(/|$|\?)", re.I)


def login_wall(start_url: str, nav: dict[str, Any]) -> str:
    """Why the page *nav* landed on needs a person (a login or a bot check), else ""."""
    from urllib.parse import urlparse  # noqa: PLC0415

    final = str(nav.get("url") or "")
    if nav.get("challenge"):
        return f"the site showed a bot check at {final or start_url}"
    if not final:
        return ""
    start, end = urlparse(start_url), urlparse(final)
    host = (end.hostname or "").lower()
    if any(
        host == h or host.endswith("." + h) or f"{host}{end.path}".startswith(h)
        for h in LOGIN_HOSTS
    ):
        return f"the site asked to sign in at {final}"
    if _LOGIN_PATH.search(end.path or "") and not _LOGIN_PATH.search(start.path or ""):
        return f"the site asked to sign in at {final}"
    return ""


def run_browse_run(
    browser: Caller,
    args: dict[str, Any],
    *,
    load_recipe: Callable[[str], Any],
    is_approved: Callable[[str, str], bool],
    max_chars: int = 12000,
    timeout: float = 35.0,
) -> dict[str, Any]:
    """Run a stored recipe in a fresh tab limited to its origins; return its JSON.

    Refuses a recipe whose hash differs from the one asked for, and (unless
    ``dry_run``) a hash the user has not approved.
    """
    from urllib.parse import urlparse  # noqa: PLC0415

    from pawn_server.core.browser.recipes import RecipeError, check_script  # noqa: PLC0415
    from pawn_server.core.browser.runtime import BrowseError  # noqa: PLC0415

    try:
        recipe = load_recipe(args["recipe"])
        check_script(recipe.script)
    except RecipeError as exc:
        raise BrowseError(str(exc), code="bad_recipe") from exc
    if recipe.sha256 != args["sha256"]:
        raise BrowseError(
            f"recipe {recipe.slug} changed since it was approved (hash {recipe.sha256[:12]})",
            code="recipe_changed",
        )
    if not args.get("dry_run") and not is_approved(recipe.slug, recipe.sha256):
        raise BrowseError(f"recipe {recipe.slug} is not approved", code="not_approved")
    host = urlparse(recipe.start_url).hostname or ""
    origins = [host] + [o for o in recipe.origins if o != host]
    budget = float(args.get("timeout_s") or timeout)
    nav = _open_tab(
        browser,
        {"url": recipe.start_url, "allowed_origins": origins},
        read_only=recipe.read_only,
        timeout=min(budget, max(timeout, 30.0)),
    )
    tab = nav["tab"]
    wall = login_wall(recipe.start_url, nav)
    if wall:
        try:
            browser.call("tabs", {"action": "close", "tab": _tab_value(tab)}, timeout=10)
        except Exception:  # noqa: BLE001
            pass
        raise BrowseError(wall, code="needs_human")
    try:
        output = browser.call(
            "execute",
            {"code": recipe.script, "tab": _tab_value(tab), "timeoutMs": int(budget * 1000)},
            timeout=budget + 5,
        )
    finally:
        try:
            browser.call("tabs", {"action": "close", "tab": _tab_value(tab)}, timeout=10)
        except Exception:  # noqa: BLE001 — Browse closes idle tabs anyway
            pass
    result: dict[str, Any] = {
        "op": "run",
        "recipe": recipe.slug,
        "sha256": recipe.sha256,
        "dry_run": bool(args.get("dry_run")),
        "url": recipe.start_url,
        **_nav_fields(nav),
        "output": output,
    }
    return result


# ── Text for the model ────────────────────────────────────────────────────


def describe_browse(view: dict[str, Any]) -> str:
    status = view.get("status")
    result = view.get("result") or {}
    args = view.get("args") or {}
    op = result.get("op") or args.get("op") or "read"
    device = view.get("device") or "the browser"
    if status == "ok" and view.get("tool") == "browse_run":
        output = result.get("output")
        text = json.dumps(output, ensure_ascii=False, indent=1, default=str)
        limit = int(args.get("max_chars") or 6000)
        count = f"{len(output)} entries" if isinstance(output, list) else "one object"
        run_lines = [
            f"Recipe {result.get('recipe')} ran"
            + (" (dry run)" if result.get("dry_run") else "")
            + f" on {result.get('url')}: {count}.",
            f"Hash: {result.get('sha256')}",
        ]
        if result.get("challenge"):
            run_lines.append("Warning: the site showed a bot check.")
        run_lines += ["", "Output:", text[:limit]]
        if len(text) > limit:
            run_lines.append(f"[… cut at {limit} of {len(text)} characters]")
        return "\n".join(run_lines)
    if status == "ok":
        tab = result.get("tab") or args.get("tab")
        if op == "close":
            return f"Closed tab {tab}."
        lines: list[str] = []
        if result.get("title"):
            lines.append(f"Page: {result['title']}")
        if result.get("url"):
            lines.append(f"URL: {result['url']}")
        if result.get("status") not in (None, "", 200):
            lines.append(f"HTTP status: {result['status']}")
        if view.get("tool") == "browse_act":
            lines.append(
                f"Tab: {tab} (accepts input: pass --tab {tab} to browser_act; "
                "idle tabs close by themselves)"
            )
            if op != "open":
                lines.append(f"Did: {op}" + (f" → {result['done']}" if result.get("done") else ""))
        else:
            lines.append(
                f"Tab: {tab} (read-only: pass --tab {tab} to browser_read; "
                "idle tabs close by themselves)"
            )
        if result.get("new_tabs"):
            lines.append(f"Opened new tabs: {', '.join(result['new_tabs'])}")
        if result.get("challenge"):
            lines.append(
                "Warning: the site showed a bot check. Nobody is at the server "
                "browser to solve it; tell the user."
            )
        if result.get("warning"):
            lines.append(f"Warning: {result['warning']}")
        if "text" in result:
            label = "Outline (refs like e12 are targets)" if result.get("outline") else "Text"
            lines.append("")
            lines.append(f"{label}:")
            lines.append(result.get("text") or "(empty)")
            if result.get("truncated"):
                lines.append(
                    f"[… cut at {len(result.get('text') or '')} of {result.get('chars')} "
                    "characters; pass --max-chars to read more]"
                )
        links = clean_links(result.get("links"))
        if links:
            lines.append("")
            lines.append("Links on the page (text → URL; cite these, never invent URLs):")
            lines.extend(f"- {text} → {url}" for text, url in links)
        return "\n".join(lines)
    note = str(result.get("message") or "").strip().rstrip(".")
    code = result.get("code") or ""
    if status == "error":
        hint = ""
        if code == "needs_human":
            hint = " Only a person can get past this page (login, 2FA or captcha)."
        elif code == "browse_not_running":
            hint = " The browser is not connected; check `pawn-server browser status`."
        elif code == "not_approved":
            hint = " Propose a pulse (pulse_propose) so the user can approve it."
        elif code == "recipe_changed":
            hint = " The note was edited; the new version needs approval."
        elif code == "origin_denied" or "allowlist" in note.lower():
            hint = " That site is outside this tab's allowed sites; open it with --allow."
        what = (
            f"run recipe {args.get('recipe')}"
            if view.get("tool") == "browse_run"
            else f"{op} the page"
        )
        return f"Error: {device} could not {what}: {note or 'unknown error'}.{hint}"
    if status == "denied":
        return f"The user declined the browser request ({op})." + (f" ({note})" if note else "")
    return (
        f"Error: {device} did not answer in time. Is the browser worker running "
        "(`pawn-server serve` with browse.server.enabled)?"
    )
