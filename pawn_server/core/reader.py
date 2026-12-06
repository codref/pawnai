"""Turn a rendered web page into a clean article (docs/LIBRARY.md).

The portal reader and the library both start from the HTML Pawn's server
browser rendered (``browse_read`` with ``html: true``). :func:`extract_article`
keeps the article body as Markdown and drops navigation, sidebars and footers
(trafilatura), with the page's metadata. When extraction finds nothing usable
it falls back to the page's visible text, so the reader always shows something.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

logger = logging.getLogger(__name__)

#: Words per minute used for "N min read".
READ_WPM = 230

#: Query parameters that only track the click; dropped from canonical URLs.
_TRACKING = re.compile(
    r"^(utm_[a-z_]+|fbclid|gclid|dclid|msclkid|mc_cid|mc_eid|igshid|yclid|_hsenc|_hsmi"
    r"|ref_src|ref_url|cmpid|s_cid|spm|share|ito)$",
    re.IGNORECASE,
)

_MD_LINK = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
_CANONICAL = re.compile(r"<link\b[^>]*\brel=[\"']?canonical[\"']?[^>]*>", re.IGNORECASE)
_HREF = re.compile(r"\bhref=[\"']([^\"']+)[\"']", re.IGNORECASE)


@dataclass
class Article:
    """What the reader shows and the library stores."""

    url: str
    title: str = ""
    markdown: str = ""
    byline: str = ""
    published: str = ""
    site: str = ""
    description: str = ""
    image: str = ""
    lang: str = ""
    word_count: int = 0
    reading_minutes: int = 0
    extractor: str = "none"
    canonical: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_url(url: str, html: str = "") -> str:
    """``url`` without fragment and tracking parameters; the page's own
    ``<link rel=canonical>`` wins when it stays on the same host."""
    if html:
        for tag in _CANONICAL.findall(html[:200_000]):
            href = _HREF.search(tag)
            if not href:
                continue
            candidate = urljoin(url, href.group(1).strip())
            if urlparse(candidate).hostname == urlparse(url).hostname:
                url = candidate
            break
    parts = urlparse(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return url.strip()
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k)
    ]
    netloc = parts.netloc.lower()
    if netloc.endswith(":443") and parts.scheme == "https":
        netloc = netloc[:-4]
    if netloc.endswith(":80") and parts.scheme == "http":
        netloc = netloc[:-3]
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return urlunparse((parts.scheme, netloc, path, "", urlencode(query), ""))


def _absolute_links(markdown: str, base: str) -> str:
    def fix(m: re.Match[str]) -> str:
        target = m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#", "data:")):
            return m.group(0)
        return f"{m.group(1)}{urljoin(base, target)}{m.group(3)}"

    return _MD_LINK.sub(fix, markdown)


def count_words(text: str) -> int:
    plain = _MD_LINK.sub(lambda m: m.group(0).split("](")[0], text or "")
    return len(re.findall(r"\w+", plain))


def _config() -> Any:
    from trafilatura.settings import use_config  # noqa: PLC0415

    cfg = use_config()
    # trafilatura's timeout uses SIGALRM, which only works on the main thread.
    cfg.set("DEFAULT", "EXTRACTION_TIMEOUT", "0")
    cfg.set("DEFAULT", "MIN_OUTPUT_SIZE", "200")
    cfg.set("DEFAULT", "MIN_EXTRACTED_SIZE", "200")
    return cfg


def _extract(html: str, url: str, *, recall: bool) -> str:
    import trafilatura  # noqa: PLC0415

    return (
        trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            include_comments=False,
            include_tables=True,
            include_images=True,
            include_links=True,
            include_formatting=True,
            favor_recall=recall,
            favor_precision=not recall,
            config=_config(),
        )
        or ""
    )


def _metadata(html: str, url: str) -> dict[str, str]:
    try:
        from trafilatura import extract_metadata  # noqa: PLC0415

        doc = extract_metadata(html, default_url=url)
    except Exception as exc:  # noqa: BLE001 — metadata is a bonus
        logger.debug("reader: metadata for %s failed: %s", url, exc)
        return {}
    if doc is None:
        return {}
    meta = doc.as_dict() if hasattr(doc, "as_dict") else {}
    out = {
        "title": meta.get("title") or "",
        "byline": meta.get("author") or "",
        "published": meta.get("date") or "",
        "site": meta.get("sitename") or meta.get("hostname") or "",
        "description": meta.get("description") or "",
        "image": meta.get("image") or "",
    }
    tags = [t for t in (meta.get("tags") or meta.get("categories") or []) if isinstance(t, str)]
    return {**{k: str(v) for k, v in out.items()}, "tags": tags}  # type: ignore[dict-item]


def _strip_title(markdown: str, title: str) -> str:
    """Drop a leading heading that repeats the title (the reader shows it)."""
    lines = markdown.lstrip().splitlines()
    if lines and title:
        head = lines[0].lstrip("# ").strip().lower()
        if head and head == title.strip().lower():
            return "\n".join(lines[1:]).lstrip()
    return markdown.strip()


def extract_article(
    html: str,
    url: str,
    *,
    title: str = "",
    lang: str = "",
    fallback_text: str = "",
) -> Article:
    """The article in ``html`` (rendered page at ``url``) as Markdown."""
    from pawn_server.core.browser.commands import clean_text  # noqa: PLC0415

    article = Article(url=url, title=title, lang=(lang or "").split("-")[0].lower())
    markdown = ""
    if html:
        meta = _metadata(html, url)
        article.title = meta.get("title") or title  # type: ignore[assignment]
        for key in ("byline", "published", "site", "description", "image"):
            setattr(article, key, meta.get(key) or "")
        article.tags = list(meta.get("tags") or [])[:12]  # type: ignore[arg-type]
        article.canonical = canonical_url(url, html)
        for recall, name in ((False, "trafilatura"), (True, "trafilatura-recall")):
            try:
                markdown = _extract(html, url, recall=recall)
            except Exception as exc:  # noqa: BLE001 — fall through to the next try
                logger.info("reader: extraction of %s failed: %s", url, exc)
                markdown = ""
            if count_words(markdown) >= 60:
                article.extractor = name
                break
    if count_words(markdown) < 60 and fallback_text.strip():
        markdown = clean_text(fallback_text)
        article.extractor = "text"
    if not article.canonical:
        article.canonical = canonical_url(url)
    if not article.site:
        article.site = urlparse(url).hostname or ""
    if article.image:
        article.image = urljoin(url, article.image)
    article.markdown = _absolute_links(_strip_title(markdown, article.title), url)
    article.word_count = count_words(article.markdown)
    article.reading_minutes = (
        max(1, math.ceil(article.word_count / READ_WPM)) if article.word_count else 0
    )
    return article


def article_from_read(view: dict[str, Any]) -> Optional[Article]:
    """Build an :class:`Article` from a ``browse_read`` result with ``html``."""
    url = str(view.get("url") or "")
    if not url:
        return None
    return extract_article(
        str(view.get("html") or ""),
        url,
        title=str(view.get("title") or ""),
        lang=str(view.get("lang") or ""),
        fallback_text=str(view.get("text") or ""),
    )
