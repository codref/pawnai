"""Portal link preview: framing rules, metadata, SSRF guard, endpoint."""

from __future__ import annotations

from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient
from requests.structures import CaseInsensitiveDict

from pawn_server.core import api_server
from pawn_server.core import link_preview as lp
from tests.test_portal_api import env  # noqa: F401 — fixture

PORTAL = "https://pawn.example:4000"
PUBLIC = lambda _h: ["93.184.216.34"]  # noqa: E731


def _framing(headers: dict[str, str], page: str = "https://site.example/a") -> tuple[bool, str]:
    return lp.framing(CaseInsensitiveDict(headers), page_url=page, portal_origin=PORTAL)


@pytest.mark.parametrize(
    "headers, ok",
    [
        ({}, True),
        ({"X-Frame-Options": "DENY"}, False),
        ({"X-Frame-Options": "SAMEORIGIN"}, False),
        ({"Content-Security-Policy": "frame-ancestors 'self'"}, False),
        ({"Content-Security-Policy": "frame-ancestors 'none'"}, False),
        ({"Content-Security-Policy": "default-src 'self'; frame-ancestors *"}, True),
        ({"Content-Security-Policy": "frame-ancestors https:"}, True),
        ({"Content-Security-Policy": "frame-ancestors https://pawn.example:4000"}, True),
        ({"Content-Security-Policy": "frame-ancestors https://*.example:*"}, True),
        ({"Content-Security-Policy": "frame-ancestors https://other.example"}, False),
        ({"Content-Security-Policy": "frame-ancestors pawn.example"}, False),  # port differs
        # CSP frame-ancestors wins over X-Frame-Options
        ({"Content-Security-Policy": "frame-ancestors *", "X-Frame-Options": "DENY"}, True),
        ({"Content-Security-Policy": "script-src 'self'", "X-Frame-Options": "DENY"}, False),
    ],
)
def test_framing_rules(headers: dict[str, str], ok: bool) -> None:
    framable, reason = _framing(headers)
    assert framable is ok
    assert bool(reason) is (not ok)


def test_mixed_content_is_not_framable() -> None:
    framable, reason = _framing({}, page="http://plain.example/")
    assert not framable and "mixed content" in reason
    assert lp.framing({}, page_url="http://plain.example/", portal_origin="http://lan:8000")[0]


def test_parse_meta_prefers_open_graph() -> None:
    html = """<html><head><title> Plain  title </title>
    <meta property="og:title" content="OG title">
    <meta name="description" content="Plain description">
    <meta property="og:image" content="/img/card.png">
    <meta property="og:site_name" content="Site">
    <link rel="shortcut icon" href="//cdn.example/fav.ico">
    </head><body>x</body></html>"""
    meta = lp.parse_meta(html, "https://site.example/post/1")
    assert meta == {
        "title": "OG title",
        "description": "Plain description",
        "site_name": "Site",
        "image": "https://site.example/img/card.png",
        "icon": "https://cdn.example/fav.ico",
    }
    bare = lp.parse_meta("<title>Only &amp; title", "https://s.example/")
    assert bare["title"] == "Only & title" and bare["icon"] == "https://s.example/favicon.ico"


@pytest.mark.parametrize(
    "url, ips, err",
    [
        ("ftp://x.example/", ["93.184.216.34"], "only http"),
        ("javascript:alert(1)", [], "only http"),
        ("http://intranet/", ["192.168.1.61"], "private"),
        ("http://localhost:8000/", ["127.0.0.1"], "private"),
        ("http://meta/", ["169.254.169.254"], "private"),
        ("http://v6/", ["::1"], "private"),
        ("http://mapped/", ["::ffff:10.0.0.1"], "private"),
        ("http://mixed/", ["93.184.216.34", "10.0.0.2"], "private"),
    ],
)
def test_check_url_refuses(url: str, ips: list[str], err: str) -> None:
    with pytest.raises(lp.PreviewError, match=err):
        lp.check_url(url, resolve=lambda _h: ips)


def test_check_url_allows_public_and_opt_in_private() -> None:
    assert lp.check_url("https://site.example/x", resolve=PUBLIC) == "https://site.example/x"
    assert lp.check_url("http://192.168.1.61:8000/", allow_private=True)


class _Resp:
    def __init__(self, status: int, headers: dict[str, str], body: bytes = b"") -> None:
        self.status_code = status
        self.headers = CaseInsensitiveDict(headers)
        self.body = body
        self.raw = None
        self.closed = False

    def iter_content(self, size: int) -> Any:
        for i in range(0, len(self.body), size):
            yield self.body[i : i + size]

    def close(self) -> None:
        self.closed = True


class _Session:
    def __init__(self, pages: dict[str, _Resp]) -> None:
        self.pages = pages
        self.asked: list[str] = []

    def get(self, url: str, **_kw: Any) -> _Resp:
        self.asked.append(url)
        if url not in self.pages:
            raise requests.ConnectionError("nope")
        return self.pages[url]


def test_fetch_follows_redirects_and_reads_meta() -> None:
    html = b'<title>Hello</title><meta name="description" content="World">'
    http = _Session(
        {
            "https://site.example/a": _Resp(301, {"Location": "/b"}),
            "https://site.example/b": _Resp(
                200, {"Content-Type": "text/html; charset=utf-8", "X-Frame-Options": "DENY"}, html
            ),
        }
    )
    out = lp.fetch_preview(
        "https://site.example/a", portal_origin=PORTAL, session=http, resolve=PUBLIC
    )  # type: ignore[arg-type]
    assert out["url"] == "https://site.example/b" and out["status"] == 200
    assert out["title"] == "Hello" and out["description"] == "World"
    assert out["framable"] is False and "DENY" in out["reason"]


def test_redirect_to_a_private_address_is_refused() -> None:
    http = _Session({"https://site.example/a": _Resp(302, {"Location": "http://10.0.0.5/admin"})})

    def resolve(host: str) -> list[str]:
        return ["10.0.0.5"] if host == "10.0.0.5" else ["93.184.216.34"]

    with pytest.raises(lp.PreviewError, match="private"):
        lp.fetch_preview(
            "https://site.example/a", portal_origin=PORTAL, session=http, resolve=resolve
        )  # type: ignore[arg-type]
    assert http.asked == ["https://site.example/a"]


def test_non_pages_and_errors_are_not_framable() -> None:
    http = _Session(
        {
            "https://site.example/f.zip": _Resp(200, {"Content-Type": "application/zip"}),
            "https://site.example/doc.pdf": _Resp(200, {"Content-Type": "application/pdf"}),
            "https://site.example/gone": _Resp(404, {"Content-Type": "text/html"}, b"<title>404"),
        }
    )

    def get(url: str) -> dict[str, Any]:
        return lp.fetch_preview(url, portal_origin=PORTAL, session=http, resolve=PUBLIC)  # type: ignore[arg-type]

    zipped = get("https://site.example/f.zip")
    assert not zipped["framable"] and "application/zip" in zipped["reason"]
    assert get("https://site.example/doc.pdf")["framable"]
    gone = get("https://site.example/gone")
    assert not gone["framable"] and "404" in gone["reason"]


def test_cache_expires_and_evicts() -> None:
    cache = lp.PreviewCache(size=2, ttl_s=60)
    for i in range(3):
        cache.put((f"u{i}", "o"), {"i": i})
    assert cache.get(("u0", "o")) is None and cache.get(("u2", "o")) == {"i": 2}
    cache.ttl_s = -1
    assert cache.get(("u2", "o")) is None


def test_endpoint(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    seen: list[tuple[str, str]] = []

    def fake_fetch(url: str, *, portal_origin: str, **_kw: Any) -> dict[str, Any]:
        seen.append((url, portal_origin))
        if "lan" in url:
            raise lp.PreviewError("lan is a private or local address")
        if "down" in url:
            raise requests.ConnectTimeout("slow")
        return {"url": url, "framable": True, "reason": "", "title": "T"}

    monkeypatch.setattr(lp, "fetch_preview", fake_fetch)
    monkeypatch.setattr(lp, "CACHE", lp.PreviewCache())
    auth = {"Authorization": "Bearer tok"}
    with TestClient(api_server.create_app(env.cfg)) as client:
        path = "/v1/portal/link-preview"
        assert (
            client.get(path, params={"url": "https://a.example", "origin": PORTAL}).status_code
            == 401
        )
        ok = client.get(path, params={"url": "https://a.example", "origin": PORTAL}, headers=auth)
        assert ok.status_code == 200 and ok.json()["framable"] is True
        client.get(path, params={"url": "https://a.example", "origin": PORTAL}, headers=auth)
        assert seen == [("https://a.example", PORTAL)]  # second answer from the cache
        bad = client.get(path, params={"url": "https://a.example", "origin": "evil"}, headers=auth)
        assert bad.status_code == 422
        lan = client.get(path, params={"url": "http://lan/", "origin": PORTAL}, headers=auth)
        assert lan.status_code == 422 and "private" in lan.json()["detail"]
        down = client.get(
            path, params={"url": "https://down.example", "origin": PORTAL}, headers=auth
        )
        assert down.status_code == 200
        assert down.json()["framable"] is False and "ConnectTimeout" in down.json()["error"]
        env.cfg.portal.link_preview.enabled = False
        off = client.get(path, params={"url": "https://a.example", "origin": PORTAL}, headers=auth)
        assert off.status_code == 404


def _read_cfg(**browse: Any) -> Any:
    from types import SimpleNamespace

    from pawn_agent.utils.config import BrowseConfig, PortalConfig

    cfg = SimpleNamespace(
        db_dsn="sqlite://",
        portal=PortalConfig(),
        browse=BrowseConfig(**browse),
        devices=SimpleNamespace(presence_fresh_s=600),
    )
    cfg.browse.server.enabled = True
    return cfg


ARTICLE_HTML = """<html lang="en"><head><title>PQC now - Example Blog</title>
<meta property="og:title" content="PQC now">
<meta name="author" content="Ada Writer">
<link rel="canonical" href="https://blog.example/pqc-now"></head>
<body><nav><a href="/">Home</a> <a href="/blog">Blog</a> <a href="/books">Books</a>
<a href="/essays">Essays</a> <a href="/about">About Me</a> Search Subscribe</nav>
<main><article><h1>PQC now</h1>
""" + "".join(
    f"<p>Paragraph {i}: the agency urges a rapid move to post-quantum key exchange, "
    "and operators should inventory every system that relies on elliptic curves "
    f"before the deadline arrives, see <a href='/notes/{i}'>note {i}</a>.</p>"
    for i in range(8)
) + """</article></main>
<aside><h2>Featured Essays</h2><ul><li>Four Ways AI Is Used</li><li>Data Structures</li></ul></aside>
<footer>Powered by DuckDuckGo · Blog Archives · 100 Latest Comments</footer></body></html>"""


def test_read_page_uses_the_server_browser_and_closes_the_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", PUBLIC)
    calls: list[tuple[str, dict, str]] = []

    def run(_dsn: str, tool: str, args: dict, *, device: str, **_kw: Any) -> dict:
        calls.append((tool, args, device))
        if args["op"] == "open":
            return {
                "status": "ok",
                "result": {
                    "op": "open",
                    "tab": "42",
                    "url": "https://news.example/",
                    "title": "News",
                    "text": "1. Story",
                    "links": [["Story", "https://a.example/1"], ["bad", "javascript:x"]],
                },
            }
        return {"status": "ok", "result": {"op": "close"}}

    cfg = _read_cfg()
    out = lp.read_page("https://news.example/", cfg=cfg, run=run)
    assert out["title"] == "News" and out["text"] == "1. Story"
    assert out["links"] == [["Story", "https://a.example/1"]]
    assert [(t, a["op"], d) for t, a, d in calls] == [
        ("browse_read", "open", "server"),
        ("browse_read", "close", "server"),
    ]
    assert calls[0][1]["max_chars"] >= 20_000 and calls[1][1]["tab"] == "42"
    lp.read_page("https://news.example/", cfg=cfg, run=run)
    assert len(calls) == 2  # cached


def test_read_page_refuses_private_and_reports_browser_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", lambda h: ["10.0.0.1"] if h == "lan" else ["93.184.216.34"])

    def failing(*_a: Any, **_kw: Any) -> dict:
        return {"status": "error", "result": {"op": "open", "message": "bot check"}}

    with pytest.raises(lp.PreviewError, match="private"):
        lp.read_page("http://lan/", cfg=_read_cfg(), run=failing)
    with pytest.raises(lp.PreviewError, match="bot check"):
        lp.read_page("https://x.example/", cfg=_read_cfg(), run=failing)


def test_read_endpoint(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from pawn_agent.utils.config import BrowseConfig

    monkeypatch.setattr(lp, "read_page", lambda url, cfg: {"url": url, "text": "hi", "links": []})
    auth = {"Authorization": "Bearer tok"}
    env.cfg.browse = BrowseConfig()
    with TestClient(api_server.create_app(env.cfg)) as client:
        path = "/v1/portal/link-preview/read"
        ok = client.post(path, json={"url": "https://a.example"}, headers=auth)
        assert ok.status_code == 200 and ok.json()["text"] == "hi"


def test_read_page_extracts_the_article_from_the_rendered_html(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", PUBLIC)
    seen: list[dict] = []

    def run(_dsn: str, tool: str, args: dict, **_kw: Any) -> dict:
        seen.append(args)
        if args["op"] == "open":
            return {
                "status": "ok",
                "result": {
                    "tab": "7",
                    "url": "https://blog.example/pqc-now?utm_source=feed",
                    "title": "PQC now - Example Blog",
                    "text": "Home Blog Books ...",
                    "html": ARTICLE_HTML,
                    "lang": "en-US",
                },
            }
        return {"status": "ok", "result": {}}

    out = lp.read_page("https://blog.example/pqc-now?utm_source=feed", cfg=_read_cfg(), run=run)
    assert seen[0]["html"] is True
    assert out["via"] == "browser" and out["extractor"].startswith("trafilatura")
    assert "post-quantum key exchange" in out["markdown"]
    for chrome in ("Featured Essays", "DuckDuckGo", "About Me"):
        assert chrome not in out["markdown"]
    assert "https://blog.example/notes/3" in out["markdown"]  # links made absolute
    assert out["canonical"] == "https://blog.example/pqc-now"
    assert out["lang"] == "en" and out["byline"] == "Ada Writer"
    assert out["word_count"] > 150 and out["reading_minutes"] >= 1
    assert "html" not in out


def test_read_page_falls_back_to_a_fetch_when_the_browser_is_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", PUBLIC)

    def expired(*_a: Any, **_kw: Any) -> dict:
        return {"status": "expired", "result": {}}

    def fetch(url: str, **kw: Any) -> dict:
        assert kw["keep_html"] is True
        return {"url": url, "title": "PQC now", "html": ARTICLE_HTML, "status": 200}

    out = lp.read_page("https://blog.example/pqc-now", cfg=_read_cfg(), run=expired, fetch=fetch)
    assert out["via"] == "fetch" and "post-quantum" in out["markdown"]

    cfg = _read_cfg()
    cfg.browse.server.enabled = False
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())

    def never(*_a: Any, **_kw: Any) -> dict:
        raise AssertionError("browser is off")

    out = lp.read_page("https://blog.example/pqc-now", cfg=cfg, run=never, fetch=fetch)
    assert out["via"] == "fetch"


def test_canonical_url_drops_tracking() -> None:
    from pawn_server.core.reader import canonical_url

    assert (
        canonical_url("https://Example.com:443/a/?utm_source=x&id=3&fbclid=y#top")
        == "https://example.com/a?id=3"
    )
    html = '<link rel="canonical" href="/b">'
    assert canonical_url("https://example.com/a?x=1", html) == "https://example.com/b"
    other = '<link rel="canonical" href="https://elsewhere.example/b">'
    assert canonical_url("https://example.com/a", other) == "https://example.com/a"


# ── reddit posts ─────────────────────────────────────────────────────────────

POST_URL = "https://www.reddit.com/r/netsec/comments/abc123/a_post/"
POST_HTML = """<html><body><shreddit-post id="t3_abc123" post-title="A   post" author="ada"
 created-timestamp="2026-12-28T04:26:21.812000+0000" subreddit-prefixed-name="r/netsec"
 comment-count="9" content-href="%s">
<div id="t3_abc123-post-rtjson-content"><p>Hello <strong>all</strong>, see
<a href="https://x.example/1">this</a>.</p><ul><li><p>one</p></li><li>two</li></ul>
<pre><code>a  b
c</code></pre></div></shreddit-post>
<shreddit-comment thingid="t1_a" depth="0" author="bob" score="5">
<div id="t1_a-comment-rtjson-content"><div id="t1_a-post-rtjson-content"><p>First</p></div></div>
<shreddit-comment thingid="t1_b" depth="1" author="eve" score="2">
<div id="t1_b-post-rtjson-content"><p>Reply</p><p>more</p></div></shreddit-comment>
</shreddit-comment><shreddit-comment thingid="t1_c" depth="0"></shreddit-comment>
<p>More posts you may like</p></body></html>"""


@pytest.mark.parametrize(
    "url, path",
    [
        (POST_URL + "?utm_source=share", "/r/netsec/comments/abc123/a_post/"),
        ("https://old.reddit.com/r/netsec/comments/abc123", "/r/netsec/comments/abc123/"),
        (POST_URL + "c0mment/", "/r/netsec/comments/abc123/a_post/"),
        ("https://www.reddit.com/r/netsec/", ""),
        ("https://reddit.com.evil.example/r/netsec/comments/abc123/", ""),
        ("https://notreddit.com/r/netsec/comments/abc123/", ""),
    ],
)
def test_reddit_post_path(url: str, path: str) -> None:
    from pawn_server.core import reddit

    assert reddit.post_path(url) == path
    assert reddit.embed_url(url).startswith("https://embed.reddit.com/") is bool(path)


def _browser(html: str) -> Any:
    def run(_dsn: str, _tool: str, args: dict, **_kw: Any) -> dict:
        return {"status": "ok", "result": {"url": POST_URL, "title": "Reddit", "html": html}}

    return run


def test_reddit_post_is_read_with_its_comments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", PUBLIC)
    run = _browser(POST_HTML % "https://news.example/story")
    out = lp.read_page(POST_URL, cfg=_read_cfg(), run=run)
    assert out["url"] == out["canonical"] == POST_URL and out["site"] == "r/netsec"
    assert (out["title"], out["byline"], out["published"]) == ("A post", "u/ada", "2026-12-28")
    assert out["markdown"].split("\n\n") == [
        "Links to [news.example](https://news.example/story)",
        "Hello **all**, see [this](https://x.example/1).",
        "- one\n- two",
        "```\na  b\nc\n```",
        "## Comments (2 of 9)",
        "**u/bob** · 5 points",
        "First",
        "> **u/eve** · 2 points\n>\n> Reply\n>\n> more",
    ]


def test_reddit_bot_check_is_an_error_and_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "READ_CACHE", lp.PreviewCache())
    monkeypatch.setattr(lp, "_resolve", PUBLIC)
    with pytest.raises(lp.PreviewError, match="bot check"):
        lp.read_page(POST_URL, cfg=_read_cfg(), run=_browser("<p>Prove your humanity</p>"))
    good = _browser(POST_HTML % "https://i.redd.it/x.png")
    out = lp.read_page(POST_URL, cfg=_read_cfg(), run=good)
    assert out["image"] == "https://i.redd.it/x.png"
    assert out["markdown"].startswith("![](https://i.redd.it/x.png)")


@pytest.mark.parametrize("status, title", [(200, "A post"), (500, ""), (404, None)])
def test_reddit_preview_frames_the_embed(
    monkeypatch: pytest.MonkeyPatch, status: int, title: str | None
) -> None:
    from pawn_server.core import reddit

    monkeypatch.setattr(lp, "CACHE", lp.PreviewCache())
    resp = requests.Response()
    resp.status_code = status
    resp._content = b'{"title": "A post"}'
    monkeypatch.setattr(reddit.requests, "get", lambda *_a, **_kw: resp)
    plain = {"url": POST_URL, "framable": False}
    monkeypatch.setattr(lp, "fetch_preview", lambda *_a, **_kw: plain)
    info = lp.preview(POST_URL + "?utm_source=x", portal_origin=PORTAL, cfg=_read_cfg())
    if title is None:  # no such post: treated like any page
        assert info is plain
        return
    assert info["url"] == POST_URL and info["title"] == title and info["framable"]
    assert info["frame_url"].startswith("https://embed.reddit.com/r/netsec/comments/abc123/")
