"""Link preview for the portal (docs/PORTAL.md#link-preview).

The portal shows a clicked web link in a popup. Whether a site may be framed
is in its response headers (``X-Frame-Options``, CSP ``frame-ancestors``),
which the portal's JavaScript cannot read for another origin and a refused
iframe does not report. So the server fetches the page once and answers:
can it be framed, and what is it (title, description, image).

The fetch refuses private, loopback, link-local and reserved addresses (also
after each redirect) unless ``portal.link_preview.allow_private`` is set, so
the portal cannot be used to probe the server's network.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from collections import OrderedDict
from html.parser import HTMLParser
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlparse, urlsplit

import requests

from pawn_core.onion import is_onion, is_onion_url, valid_onion

MAX_BYTES = 512 * 1024
MAX_REDIRECTS = 5
CACHE_SIZE = 500
CACHE_TTL_S = 600.0
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
FRAMABLE_TYPES = ("text/html", "application/xhtml+xml", "application/pdf", "text/plain")


class PreviewError(Exception):
    """The URL cannot be previewed (bad scheme, private address, …)."""


# ── address guard ────────────────────────────────────────────────────────────


def _private(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return not addr.is_global or addr.is_multicast


def check_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve: Callable[[str], list[str]] | None = None,
) -> str:
    """Return the URL if it may be fetched, else raise :class:`PreviewError`."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PreviewError("only http and https links can be previewed")
    if allow_private and not is_onion(parts.hostname):
        return url.strip()
    host = parts.hostname
    if is_onion(host):
        # Asking a DNS server would tell it which onion site is being read.
        raise PreviewError(f"{host} is an onion site: it only opens in the Tor browser")
    try:
        ips = (resolve or _resolve)(host)
    except OSError as exc:
        raise PreviewError(f"cannot resolve {host}") from exc
    if not ips:
        raise PreviewError(f"cannot resolve {host}")
    if any(_private(ip) for ip in ips):
        raise PreviewError(f"{host} is a private or local address")
    return url.strip()


def _resolve(host: str) -> list[str]:
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})


# ── header rules ─────────────────────────────────────────────────────────────


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}".lower()


def frame_ancestors(csp: str) -> Optional[list[str]]:
    """The ``frame-ancestors`` sources of a CSP header, or None if absent."""
    for directive in csp.split(";"):
        bits = directive.strip().split()
        if bits and bits[0].lower() == "frame-ancestors":
            return [b.lower() for b in bits[1:]]
    return None


def _source_allows(source: str, portal_origin: str, page_origin: str) -> bool:
    portal = urlsplit(portal_origin)
    if source == "*":
        return True
    if source == "'self'":
        return portal_origin == page_origin
    if source in ("'none'",):
        return False
    if source.endswith(":") and "/" not in source:  # scheme source: https:
        return portal.scheme == source[:-1]
    if "://" not in source:
        source = f"{portal.scheme}://{source}"
    src = urlsplit(source)
    if src.scheme != portal.scheme:
        return False
    host = (src.hostname or "").lower()
    portal_host = (portal.hostname or "").lower()
    if host.startswith("*."):
        host_ok = portal_host.endswith(host[1:])
    else:
        host_ok = host == portal_host
    if not host_ok:
        return False
    if src.netloc.endswith(":*"):
        return True
    try:
        port = src.port
    except ValueError:
        return False
    default = {"http": 80, "https": 443}.get(portal.scheme)
    return (port or default) == (portal.port or default)


def framing(headers: Any, *, page_url: str, portal_origin: str) -> tuple[bool, str]:
    """Whether ``portal_origin`` may show ``page_url`` in an iframe, and why not."""
    page_origin = _origin(page_url)
    portal_origin = portal_origin.lower().rstrip("/")
    if portal_origin.startswith("https:") and page_url.lower().startswith("http:"):
        return False, "plain http page inside the https portal (mixed content)"
    csp_values = _header_list(headers, "content-security-policy")
    sources: Optional[list[str]] = None
    for csp in csp_values:
        found = frame_ancestors(csp)
        if found is not None:
            sources = found
            break
    if sources is not None:
        if any(_source_allows(s, portal_origin, page_origin) for s in sources):
            return True, ""
        return False, "the site does not allow being shown inside other sites (CSP frame-ancestors)"
    xfo = ",".join(_header_list(headers, "x-frame-options")).strip().lower()
    if xfo:
        if "deny" in xfo:
            return False, "the site refuses to be shown inside other pages (X-Frame-Options: DENY)"
        if "sameorigin" in xfo and portal_origin != page_origin:
            return False, "the site only allows being framed by its own pages (X-Frame-Options)"
    return True, ""


def _header_list(headers: Any, name: str) -> list[str]:
    getter = getattr(headers, "get_all", None) or getattr(headers, "getlist", None)
    if getter:
        return [str(v) for v in getter(name) or []]
    value = headers.get(name)
    return [str(value)] if value else []


# ── metadata ─────────────────────────────────────────────────────────────────


class _Meta(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title = ""
        self.icon = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            key = (a.get("property") or a.get("name") or "").lower()
            if key and a.get("content") and key not in self.meta:
                self.meta[key] = a["content"]
        elif tag == "link" and not self.icon:
            rel = a.get("rel", "").lower().split()
            if "icon" in rel and a.get("href"):
                self.icon = a["href"]

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title and len(self.title) < 500:
            self.title += data


def _clean(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[: limit - 1] + "…" if len(text) > limit else text


def parse_meta(html: str, base_url: str) -> dict[str, str]:
    """Title, description, site name, image and favicon of an HTML page."""
    parser = _Meta()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 — broken HTML still gives what was parsed
        pass
    m = parser.meta

    def first(*keys: str) -> str:
        return next((m[k] for k in keys if m.get(k)), "")

    out = {
        "title": _clean(first("og:title", "twitter:title") or parser.title, 300),
        "description": _clean(first("og:description", "twitter:description", "description"), 600),
        "site_name": _clean(first("og:site_name", "application-name"), 120),
        "image": first("og:image", "og:image:url", "twitter:image"),
        "icon": parser.icon or "/favicon.ico",
    }
    for key in ("image", "icon"):
        if out[key]:
            joined = urljoin(base_url, out[key])
            out[key] = joined if joined.startswith(("http://", "https://")) else ""
    return out


# ── fetch ────────────────────────────────────────────────────────────────────


def _charset(content_type: str) -> str:
    found = re.search(r"charset=([\w.-]+)", content_type, re.I)
    return found.group(1) if found else "utf-8"


def fetch_preview(
    url: str,
    *,
    portal_origin: str,
    timeout_s: float = 8.0,
    allow_private: bool = False,
    session: Optional[requests.Session] = None,
    resolve: Callable[[str], list[str]] | None = None,
    max_bytes: int = MAX_BYTES,
    keep_html: bool = False,
) -> dict[str, Any]:
    """Fetch ``url`` once and describe it for the popup (``keep_html``: also
    return the page's HTML, for the reader when the server browser is down)."""
    http = session or requests.Session()
    current = check_url(url, allow_private=allow_private, resolve=resolve)
    deadline = time.monotonic() + timeout_s
    for _ in range(MAX_REDIRECTS + 1):
        left = max(1.0, deadline - time.monotonic())
        resp = http.get(
            current,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
                "Accept-Language": "en,it;q=0.8",
            },
            allow_redirects=False,
            stream=True,
            timeout=(min(5.0, left), left),
        )
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            nxt = urljoin(current, resp.headers["location"])
            resp.close()
            current = check_url(nxt, allow_private=allow_private, resolve=resolve)
            continue
        break
    else:
        raise PreviewError("too many redirects")
    try:
        content_type = str(resp.headers.get("content-type") or "")
        mime = content_type.split(";")[0].strip().lower()
        body = b""
        if mime in ("text/html", "application/xhtml+xml"):
            for chunk in resp.iter_content(16384):
                body += chunk
                if len(body) >= max_bytes or time.monotonic() > deadline:
                    break
        raw_headers = getattr(getattr(resp, "raw", None), "headers", None) or resp.headers
        framable, reason = framing(raw_headers, page_url=current, portal_origin=portal_origin)
        if framable and mime and not mime.startswith(FRAMABLE_TYPES):
            framable, reason = False, f"not a web page ({mime})"
        if resp.status_code >= 400:
            framable = False
            reason = reason or f"the site answered HTTP {resp.status_code}"
        html = body.decode(_charset(content_type), errors="replace") if body else ""
        meta = (
            parse_meta(html[:MAX_BYTES], current)
            if body
            else {"title": "", "description": "", "site_name": "", "image": "", "icon": ""}
        )
    finally:
        resp.close()
    out = {
        "url": current,
        "status": resp.status_code,
        "content_type": mime,
        "framable": framable,
        "reason": reason,
        **meta,
    }
    if keep_html:
        out["html"] = html
    return out


# ── cache ────────────────────────────────────────────────────────────────────


class PreviewCache:
    """A small thread-safe LRU of previews, keyed by (url, portal origin)."""

    def __init__(self, size: int = CACHE_SIZE, ttl_s: float = CACHE_TTL_S) -> None:
        self.size = size
        self.ttl_s = ttl_s
        self._data: OrderedDict[tuple[str, str], tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]) -> Optional[dict[str, Any]]:
        with self._lock:
            hit = self._data.get(key)
            if not hit or time.monotonic() - hit[0] > self.ttl_s:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return hit[1]

    def put(self, key: tuple[str, str], value: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)


CACHE = PreviewCache()


def onion_preview(url: str) -> dict[str, Any]:
    """The popup for an onion link. Nothing is fetched: only Pawn's Tor browser
    opens these, when the user picks the reader or the Tor tab."""
    host = urlsplit(url.strip()).hostname or ""
    known = valid_onion(host)
    return {
        "url": url.strip(),
        "framable": False,
        "onion": True,
        "reason": "onion site: it opens in Pawn's Tor browser" if known else "",
        **({} if known else {"error": "not a valid onion address (a typo?)"}),
        "title": "",
        "description": "",
        "site_name": f"{host[:16]}….onion" if known else host,
        "image": "",
        "icon": "",
    }


def preview(url: str, *, portal_origin: str, cfg: Any) -> dict[str, Any]:
    """Cached :func:`fetch_preview` with ``portal.link_preview`` settings.

    Fetch failures come back as ``{"error": …, "framable": False}`` so the
    popup can still offer "Open in browser"; bad or private URLs raise
    :class:`PreviewError`.
    """
    if is_onion_url(url):
        return onion_preview(url)
    settings = cfg.portal.link_preview
    key = (url.strip(), portal_origin.lower())
    hit = CACHE.get(key)
    if hit is not None:
        return hit
    from pawn_server.core import reddit  # noqa: PLC0415

    post = reddit.preview(url, timeout_s=float(settings.timeout_s))
    if post is not None:
        CACHE.put(key, post)
        return post
    try:
        result = fetch_preview(
            url,
            portal_origin=portal_origin,
            timeout_s=float(settings.timeout_s),
            allow_private=bool(settings.allow_private),
        )
    except PreviewError:
        raise
    except requests.RequestException as exc:
        result = {
            "url": url.strip(),
            "framable": False,
            "error": _clean(f"could not load the page: {exc.__class__.__name__}", 200),
            "reason": "",
            "title": "",
            "description": "",
            "site_name": "",
            "image": "",
            "icon": "",
        }
    CACHE.put(key, result)
    return result


# ── read with Pawn ───────────────────────────────────────────────────────────

READ_CACHE = PreviewCache(size=100)


#: The reader fetches at most this much HTML itself (browser down).
READER_FETCH_BYTES = 3 * 1024 * 1024


def _browser_read(
    url: str, cfg: Any, run: Callable[..., dict[str, Any]], *, tor: bool = False
) -> dict[str, Any]:
    """One read-only tab on Pawn's server browser: text, links and HTML."""
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.routing import (  # noqa: PLC0415
        command_timeout_s,
        resolve_browser,
        tor_name,
    )

    device = resolve_browser(cfg, tor_name(cfg) if tor else "server", "browse_read", url)
    common = {
        "device": device,
        "timeout_s": command_timeout_s(cfg, device),
        "fresh_s": float(cfg.devices.presence_fresh_s),
    }
    max_chars = max(20_000, int(cfg.browse.max_chars))
    view = run(
        cfg.db_dsn,
        "browse_read",
        device_commands.validate_args(
            "browse_read",
            {"op": "open", "url": url, "max_chars": max_chars, "html": True},
        ),
        **common,
    )
    result = view.get("result") or {}
    if view.get("status") in ("expired", "delivered"):
        # The browser never answered: let the caller fall back to a fetch.
        raise device_commands.CommandError("Pawn's browser did not answer in time")
    if view.get("status") != "ok":
        note = str(result.get("message") or view.get("status") or "no answer")
        raise PreviewError(f"Pawn's browser could not read the page: {note}")
    tab = str(result.get("tab") or "")
    if tab:
        try:
            run(cfg.db_dsn, "browse_read", {"op": "close", "tab": tab}, **common)
        except Exception:  # noqa: BLE001 — Browse closes idle tabs anyway
            pass
    return result


#: Largest page HTML a client (the browser companion) may hand over.
MAX_SUPPLIED_HTML = 2_000_000


_MD_IMAGE = re.compile(r"!\[((?:\\.|[^\]\\])*)\]\([^)]*\)")


def without_remote(read: dict[str, Any]) -> dict[str, Any]:
    """A page read over Tor, safe to show: its pictures become their captions
    (the user's own browser would fetch them, outside Tor), and it is filed
    under the address it was read from, whatever address it claims."""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    markdown = str(read.get("markdown") or "")
    markdown = _MD_IMAGE.sub(lambda m: f"({m[1].strip()})" if m[1].strip() else "", markdown)
    # Whatever the pattern missed is a link now, and HTML is only text.
    markdown = re.sub(r"<(?=[A-Za-z/!?])", "&lt;", markdown.replace("![", "["))
    return {
        **read,
        "markdown": markdown,
        "image": "",
        "site": urlparse(str(read.get("url") or "")).hostname or "",
        "canonical": canonical_url(str(read.get("url") or "")),
    }


def read_supplied(url: str, *, html: str = "", text: str = "", title: str = "") -> dict[str, Any]:
    """A :func:`read_page`-shaped result from HTML (or text) the client
    already has, e.g. the browser companion on a logged-in or intranet page.
    Nothing is fetched, so the URL only has to be http(s)."""
    from pawn_server.core.reader import extract_article  # noqa: PLC0415

    url = (url or "").strip()
    if urlparse(url).scheme not in ("http", "https") or not urlparse(url).hostname:
        raise PreviewError("only http(s) pages can be read")
    if len(html) > MAX_SUPPLIED_HTML:
        raise PreviewError(f"the page HTML is larger than {MAX_SUPPLIED_HTML // 1_000_000} MB")
    if not html.strip() and not text.strip():
        raise PreviewError("no page HTML or text was sent")
    article = extract_article(html, url, title=title, fallback_text=text)
    return {
        "url": url,
        "title": article.title or title,
        "status": None,
        "text": text,
        "truncated": False,
        "links": [],
        "challenge": False,
        "via": "client",
        **{k: v for k, v in article.to_dict().items() if k not in ("url", "title")},
    }


def read_page(
    url: str,
    *,
    cfg: Any,
    run: Optional[Callable[..., dict[str, Any]]] = None,
    fetch: Optional[Callable[..., dict[str, Any]]] = None,
    fresh: bool = False,
    tor: bool = False,
) -> dict[str, Any]:
    """Read ``url`` for the portal reader: Pawn's server browser renders the
    page (one read-only tab, closed afterwards) and :mod:`reader` keeps the
    article as Markdown with its metadata. No model tokens.

    When the browser is not available the page is fetched plainly (no
    scripts) and extracted the same way; ``via`` says which one answered.
    Raises :class:`PreviewError` for bad/private URLs and when both fail.
    """
    from pawn_server.core import device_commands, reddit  # noqa: PLC0415
    from pawn_server.core.browser.commands import clean_links  # noqa: PLC0415
    from pawn_server.core.reader import extract_article  # noqa: PLC0415

    allow_private = bool(cfg.portal.link_preview.allow_private)
    # Over Tor (onion sites, and pages that were saved that way) nothing about
    # the page may be asked from here: no name lookup, no plain fetch.
    tor = tor or is_onion_url(url)
    url = url.strip() if tor else check_url(url, allow_private=allow_private)
    key = (url, "tor" if tor else "read")
    hit = None if fresh else READ_CACHE.get(key)
    if hit is not None:
        return hit
    run = run or device_commands.run_command
    via = "browser"
    server = getattr(getattr(cfg, "browse", None), "server", None)
    try:
        if not tor and (server is None or not server.enabled):
            raise device_commands.CommandError("browse.server.enabled is off")
        result = _browser_read(url, cfg, run, tor=tor)
    except device_commands.CommandError as exc:
        if tor:
            raise PreviewError(str(exc)) from exc
        # Browser off or not connected: a plain fetch still gives an article
        # for most server-rendered pages.
        try:
            got = (fetch or fetch_preview)(
                url,
                portal_origin="",
                timeout_s=float(cfg.portal.link_preview.timeout_s) + 7.0,
                allow_private=allow_private,
                max_bytes=READER_FETCH_BYTES,
                keep_html=True,
            )
        except (PreviewError, requests.RequestException) as fetch_exc:
            raise PreviewError(
                f"Pawn's browser is not available ({exc}) and the page "
                f"could not be fetched: {fetch_exc}"
            ) from fetch_exc
        if not got.get("html"):
            raise PreviewError(f"Pawn's browser is not available: {exc}") from exc
        via = "fetch"
        result = {
            "url": got.get("url") or url,
            "title": got.get("title") or "",
            "html": got["html"],
            "status": got.get("status"),
        }
    final_url = str(result.get("url") or url)
    html = str(result.get("html") or "")
    article = reddit.article_from_page(html, final_url)
    if article is None and (reddit.post_path(url) or reddit.post_path(final_url)):
        # Never pass a bot check off as the post; the popup shows the embed.
        raise PreviewError("Reddit did not show the post to Pawn's browser (a bot check?)")
    if article is None:
        article = extract_article(
            html,
            final_url,
            title=str(result.get("title") or ""),
            lang=str(result.get("lang") or ""),
            fallback_text=str(result.get("text") or ""),
        )
    out = {
        "url": final_url,
        "title": article.title or str(result.get("title") or ""),
        "status": result.get("status"),
        "text": result.get("text") or "",
        "truncated": bool(result.get("truncated")),
        "links": clean_links(result.get("links")),
        "challenge": bool(result.get("challenge")),
        "via": via,
        **{k: v for k, v in article.to_dict().items() if k not in ("url", "title")},
    }
    if tor:
        out = without_remote(out)
    READ_CACHE.put(key, out)
    return out
