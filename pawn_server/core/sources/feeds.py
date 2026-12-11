"""Podcast feeds: fetch, parse and cache RSS/Atom.

feedparser does the parsing (real feeds are messy); a light ElementTree pass
adds the Podcasting 2.0 tags it does not expose (``podcast:transcript``,
``podcast:chapters``, ``psc:chapters``).
"""

from __future__ import annotations

import calendar
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from pawn_server.core import link_preview as lp
from pawn_server.core.sources import fetch
from pawn_server.core.sources.bundle import SourceError

FEED_CACHE = lp.PreviewCache(size=50, ttl_s=900.0)
NS_PODCAST = "https://podcastindex.org/namespace/1.0"
NS_PSC = "http://podlove.org/simple-chapters"


@dataclass
class Episode:
    guid: str
    title: str
    published: Optional[datetime] = None
    duration_s: Optional[float] = None
    enclosure_url: str = ""
    enclosure_type: str = ""
    enclosure_length: Optional[int] = None
    link: str = ""
    description: str = ""  # HTML or text, as the feed has it
    image: str = ""
    episode_no: Optional[int] = None
    transcripts: list[dict[str, str]] = field(default_factory=list)  # {url, type, lang}
    chapters_url: str = ""
    chapters: list[dict[str, Any]] = field(default_factory=list)  # psc inline {start_s, title}


@dataclass
class Feed:
    url: str
    title: str = ""
    author: str = ""
    link: str = ""
    image: str = ""
    episodes: list[Episode] = field(default_factory=list)


def parse_duration(value: Any) -> Optional[float]:
    """``itunes:duration`` → seconds: ``13660``, ``3:47:40``, ``47:40``."""
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts) and len(parts) <= 3:
        secs = 0.0
        for p in parts:
            secs = secs * 60 + float(p)
        return secs
    return None


def parse_timestamp(text: str) -> Optional[float]:
    """``1:00:17`` / ``02:26`` / ``00:00:05.5`` → seconds."""
    return parse_duration(text)


def _when(entry: Any) -> Optional[datetime]:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)


def _extras(xml: bytes) -> dict[str, dict[str, Any]]:
    """Podcasting 2.0 transcript/chapters per item guid (or title when no guid)."""
    out: dict[str, dict[str, Any]] = {}
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    for item in root.iter("item"):
        key = (item.findtext("guid") or item.findtext("title") or "").strip()
        if not key:
            continue
        info: dict[str, Any] = {"transcripts": [], "chapters_url": "", "chapters": []}
        for t in item.findall(f"{{{NS_PODCAST}}}transcript"):
            if t.get("url"):
                info["transcripts"].append(
                    {
                        "url": t.get("url", ""),
                        "type": t.get("type", ""),
                        "lang": t.get("language", ""),
                    }
                )
        ch = item.find(f"{{{NS_PODCAST}}}chapters")
        if ch is not None and ch.get("url"):
            info["chapters_url"] = ch.get("url", "")
        psc = item.find(f"{{{NS_PSC}}}chapters")
        if psc is not None:
            for c in psc.findall(f"{{{NS_PSC}}}chapter"):
                start = parse_timestamp(c.get("start", ""))
                if start is not None and c.get("title"):
                    info["chapters"].append({"start_s": start, "title": c.get("title", "")})
        if info["transcripts"] or info["chapters_url"] or info["chapters"]:
            out[key] = info
    return out


def parse_feed(xml: bytes, url: str) -> Feed:
    import feedparser  # noqa: PLC0415

    parsed = feedparser.parse(xml)
    if not parsed.get("entries") and not parsed.get("feed"):
        raise SourceError(f"{url} is not a podcast feed")
    meta = parsed.get("feed") or {}
    extras = _extras(xml)
    feed = Feed(
        url=url,
        title=str(meta.get("title") or ""),
        author=str(meta.get("author") or meta.get("itunes_author") or ""),
        link=str(meta.get("link") or ""),
        image=str((meta.get("image") or {}).get("href") or ""),
    )
    for e in parsed.get("entries") or []:
        enclosure = next(
            (
                lk
                for lk in e.get("links") or []
                if lk.get("rel") == "enclosure"
                and str(lk.get("type") or "audio").startswith(("audio", "video"))
            ),
            None,
        )
        guid = str(e.get("id") or e.get("guid") or "").strip()
        title = str(e.get("title") or "").strip()
        extra = extras.get(guid) or extras.get(title) or {}
        length = str((enclosure or {}).get("length") or "")
        ep_no = str(e.get("itunes_episode") or "").strip()
        content = e.get("content") or []
        description = (str(content[0].get("value") or "") if content else "") or str(
            e.get("summary") or e.get("description") or ""
        )
        feed.episodes.append(
            Episode(
                guid=guid or str((enclosure or {}).get("href") or title),
                title=title,
                published=_when(e),
                duration_s=parse_duration(e.get("itunes_duration")),
                enclosure_url=str((enclosure or {}).get("href") or ""),
                enclosure_type=str((enclosure or {}).get("type") or ""),
                enclosure_length=int(length) if length.isdigit() and int(length) > 0 else None,
                link=str(e.get("link") or ""),
                description=description,
                image=str((e.get("image") or {}).get("href") or ""),
                episode_no=int(ep_no) if ep_no.isdigit() else None,
                transcripts=list(extra.get("transcripts") or []),
                chapters_url=str(extra.get("chapters_url") or ""),
                chapters=list(extra.get("chapters") or []),
            )
        )
    return feed


def fetch_feed(url: str, cfg: Any, *, fresh: bool = False, session: Any = None) -> Feed:
    """The parsed feed at ``url`` (cached 15 minutes)."""
    key = (url.strip(), "feed")
    hit = None if fresh else FEED_CACHE.get(key)
    if hit is not None:
        return hit["feed"]
    resp = fetch.get(
        url,
        cfg,
        accept="application/rss+xml, application/atom+xml, application/xml, text/xml, */*;q=0.5",
        session=session,
    )
    if resp.status >= 400:
        raise SourceError(f"the feed answered HTTP {resp.status}")
    feed = parse_feed(resp.body, resp.url or url)
    FEED_CACHE.put(key, {"feed": feed})
    return feed
