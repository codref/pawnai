"""Reddit posts for the link preview and the reader (docs/PORTAL.md#link-preview).

reddit.com answers plain fetches with a bot check and forbids framing. Two
ways in are open: the portal user's own browser may frame a post's official
embed (``embed.reddit.com``, the post without its comments), and Pawn's server
browser usually gets the real page, which :func:`article_from_page` turns into
the post plus its comments. When Reddit shows the server browser a check
instead, the read fails and the popup falls back to the embed; Pawn does not
try to get past the check.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional
from urllib.parse import urlsplit

import requests

from pawn_server.core.reader import READ_WPM, Article, count_words

OEMBED = "https://www.reddit.com/oembed"
MAX_COMMENTS = 200
#: Deeper replies are shown at this quote level.
MAX_DEPTH = 5

_HOSTS = re.compile(r"^(?:(?:www|old|new|np|m|sh|embed)\.)?reddit\.com$", re.I)
_POST = re.compile(r"^/r/(\w+)/comments/([a-z0-9]+)(?:/([^/]*))?", re.I)
_IMAGE = re.compile(r"\.(?:png|jpe?g|gif|webp)$", re.I)


def post_path(url: str) -> str:
    """``/r/{sub}/comments/{id}/[slug/]`` when ``url`` is a Reddit post, else ''."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not _HOSTS.match(parts.hostname or ""):
        return ""
    found = _POST.match(parts.path)
    if not found:
        return ""
    sub, post, slug = found.groups()
    return f"/r/{sub}/comments/{post}/" + (f"{slug}/" if slug else "")


def embed_url(url: str) -> str:
    """The embed page of a Reddit post, or '' for any other URL."""
    path = post_path(url)
    return f"https://embed.reddit.com{path}?embed=true&showmedia=true" if path else ""


def _inline(node: Any) -> str:
    out = node.text or ""
    for child in node:
        tag = child.tag if isinstance(child.tag, str) else ""
        inner = _inline(child) if tag else ""
        text = inner.strip()
        if tag == "a" and text:
            href = child.get("href") or ""
            if href.startswith("/"):
                href = f"https://www.reddit.com{href}"
            inner = f"[{text}]({href})" if href.startswith(("http://", "https://")) else text
        elif tag in ("strong", "b") and text:
            inner = f"**{text}**"
        elif tag in ("em", "i") and text:
            inner = f"*{text}*"
        elif tag == "code" and text:
            inner = f"`{text}`"
        elif tag == "br":
            inner = "\n"
        out += inner + (child.tail or "")
    return out


def _blocks(node: Any) -> list[str]:
    """The post body as Markdown blocks."""
    out: list[str] = []
    for child in node:
        tag = child.tag if isinstance(child.tag, str) else ""
        if tag == "pre":
            out.append("```\n" + "".join(child.itertext()).strip("\n") + "\n```")
        elif tag in ("ul", "ol"):
            rows = []
            for n, li in enumerate(child.iterfind("li"), 1):
                mark = "- " if tag == "ul" else f"{n}. "
                body = "\n".join(_blocks(li)) if len(li) else ""
                body = body or re.sub(r"\s+", " ", _inline(li)).strip()
                rows.append(mark + body.replace("\n", "\n" + " " * len(mark)))
            out.append("\n".join(rows))
        elif tag == "blockquote":
            inner = "\n\n".join(_blocks(child)) or _inline(child).strip()
            out.append("\n".join(f"> {line}".rstrip() for line in inner.split("\n")))
        elif re.fullmatch(r"h[1-6]", tag):
            out.append("#" * max(2, int(tag[1])) + " " + _inline(child).strip())
        elif tag == "p":
            out.append(re.sub(r"[ \t\r\f\v]*\n\s*|[ \t]+", " ", _inline(child)).strip())
        elif tag in ("div", "section", "table"):
            out.extend(_blocks(child) or [re.sub(r"\s+", " ", _inline(child)).strip()])
    return [b for b in out if b]


def preview(url: str, *, timeout_s: float) -> Optional[dict[str, Any]]:
    """The link preview of a post: framed as its embed, titled by Reddit's
    oEmbed endpoint. None when ``url`` is not a post or cannot be embedded."""
    embed = embed_url(url)
    if not embed:
        return None
    page = f"https://www.reddit.com{post_path(url)}"
    title = ""
    try:
        resp = requests.get(
            OEMBED,
            params={"url": page},
            headers={"User-Agent": "PawnReader/1.0"},
            timeout=timeout_s,
        )
        if resp.status_code == 404:
            return None
        if resp.ok:
            title = str(resp.json().get("title") or "")
    except (requests.RequestException, ValueError, AttributeError):
        pass  # the embed still works without a title
    return {
        "url": page,
        "frame_url": embed,
        "framable": True,
        "reason": "",
        "title": title,
        "description": "",
        "site_name": "r/" + page.split("/")[4],
        "image": "",
        "icon": "https://www.redditstatic.com/shreddit/assets/favicon/64x64.png",
    }


def _body(root: Any, thing: str) -> list[str]:
    found = root.xpath("//*[@id=$i]", i=f"{thing}-post-rtjson-content")
    return _blocks(found[0]) if found else []


def article_from_page(html: str, url: str) -> Optional[Article]:
    """The post and its comments in the rendered page; None when the page is
    not a post (a bot check, a deleted post, or changed markup)."""
    from lxml import html as lxml_html  # noqa: PLC0415

    path = post_path(url)
    if not path or not html.strip():
        return None
    root = lxml_html.fromstring(html.encode("utf-8"), parser=lxml_html.HTMLParser(encoding="utf-8"))
    post = next(root.iter("shreddit-post"), None)
    title = " ".join((post.get("post-title") or "").split()) if post is not None else ""
    if post is None or not title:
        return None
    page = f"https://www.reddit.com{path}"
    art = Article(url=page, canonical=page, title=title, extractor="reddit")
    art.site = post.get("subreddit-prefixed-name") or "r/" + path.split("/")[2]
    art.byline = f"u/{post.get('author')}" if post.get("author") else ""
    art.published = (post.get("created-timestamp") or "")[:10]
    parts: list[str] = []
    linked = post.get("content-href") or ""
    parsed = urlsplit(linked)
    if parsed.scheme in ("http", "https") and not _HOSTS.match(parsed.hostname or ""):
        if _IMAGE.search(parsed.path):
            art.image = linked
            parts.append(f"![]({linked})")
        elif parsed.hostname != "v.redd.it":
            parts.append(f"Links to [{parsed.hostname}]({linked})")
    body = _body(root, post.get("id") or "")
    parts.extend(body)
    art.description = " ".join(" ".join(body).split())[:300]
    comments: list[str] = []
    for node in root.iter("shreddit-comment"):
        text = _body(root, node.get("thingid") or "")
        if not text:
            continue
        depth = node.get("depth") or "0"
        level = min(int(depth) if depth.isdigit() else 0, MAX_DEPTH)
        score = node.get("score") or ""
        meta = f"**u/{node.get('author') or '[deleted]'}**" + (
            f" · {score} points" if score else ""
        )
        quote = "> " * level
        lines = "\n\n".join([meta, *text]).split("\n")
        comments.append("\n".join((quote + line).rstrip() for line in lines))
        if len(comments) >= MAX_COMMENTS:
            break
    if comments:
        total = post.get("comment-count") or ""
        shown = f"{len(comments)} of {total}" if total.isdigit() else str(len(comments))
        parts += [f"## Comments ({shown})", *comments]
    art.markdown = "\n\n".join(parts)
    art.word_count = count_words(art.markdown)
    art.reading_minutes = max(1, math.ceil(art.word_count / READ_WPM))
    return art
