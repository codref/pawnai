"""The podcast resolver (docs/plans/SOURCES.md#phase-12-in-detail-the-podcast-resolver).

A Spotify, Apple Podcasts, Pocket Casts or Overcast link, or a feed URL,
becomes a :class:`Bundle` whose primary is the episode's RSS enclosure (the
publisher's own MP3). Spotify's stream is never touched: shows that only
exist on Spotify come back ``unavailable``.

Three steps: identify the episode on its platform (:class:`Hint`), find the
show's public feed, match the episode in it.
"""

from __future__ import annotations

import hashlib
import html as htmlmod
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from itertools import islice
from typing import Any, Iterable, Iterator, Optional
from urllib.parse import quote, urlsplit

from pawn_server.core import link_preview as lp
from pawn_server.core.sources import feeds, fetch
from pawn_server.core.sources.bundle import Asset, Bundle, SourceError

logger = logging.getLogger(__name__)

NAME = "podcast"
DATE_WINDOW = timedelta(hours=36)
MAX_FEEDS_TRIED = 4
SHOW_CANDIDATES = 10

_SPOTIFY = re.compile(
    r"^https?://open\.spotify\.com/(?:intl-[a-z-]+/)?(episode|show)/([A-Za-z0-9]+)", re.I
)
_APPLE = re.compile(
    r"^https?://(?:podcasts|itunes)\.apple\.com/.*?/id(\d+)(?:.*?[?&]i=(\d+))?", re.I
)
_POCKETCASTS = re.compile(r"^https?://(?:pca\.st|pocketcasts\.com|play\.pocketcasts\.com)/", re.I)
_OVERCAST = re.compile(r"^https?://overcast\.fm/", re.I)
_FEEDISH = re.compile(
    r"(\.rss|\.xml|/rss/?|/feed/?|/feed/podcast/?|/podcast\.xml)(\?.*)?$|^https?://feeds?\.", re.I
)


@dataclass
class Hint:
    """What the platform says about the episode (or show)."""

    platform: str
    show: str = ""
    title: str = ""
    published: Optional[datetime] = None
    duration_s: Optional[float] = None
    publisher: str = ""
    notes: str = ""  # show notes as text
    feed_hints: list[str] = field(default_factory=list)
    transcript_hints: list[str] = field(default_factory=list)
    image: str = ""
    guid: str = ""  # exact guid (Apple lookups give it)
    feed_url: str = ""  # known feed (Apple lookups, feed links)
    is_show: bool = False  # the link names a show, not an episode
    page_url: str = ""


# ── matching the URL ─────────────────────────────────────────────────────────


def matches(url: str) -> bool:
    u = url.strip()
    return bool(
        _SPOTIFY.match(u)
        or _APPLE.match(u)
        or _POCKETCASTS.match(u)
        or _OVERCAST.match(u)
        or _FEEDISH.search(u)
    )


# ── text helpers ─────────────────────────────────────────────────────────────

_EP_PREFIX = re.compile(r"^\s*(?:#|ep\.?\s*|episode\s+|no\.\s*)?(\d{1,5})\s*(?:[-–—:.|]\s*)?", re.I)


def episode_number(title: str) -> Optional[int]:
    m = re.match(r"^\s*(?:#|ep\.?\s*|episode\s+|no\.\s*)(\d{1,5})\b", title, re.I) or re.match(
        r"^\s*(\d{1,5})\s*[-–—:.|]\s+", title
    )
    return int(m.group(1)) if m else None


def norm_title(title: str) -> str:
    t = htmlmod.unescape(title or "").lower()
    t = _EP_PREFIX.sub("", t, count=1) if episode_number(title or "") is not None else t
    t = re.sub(r"[‘’'`\"“”]", "", t)
    t = re.sub(r"[^\w]+", " ", t)
    return " ".join(t.split())


def title_score(a: str, b: str) -> float:
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def norm_show(name: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", htmlmod.unescape(name or "").lower()).split())


def html_to_markdown(text: str) -> str:
    """Show notes (HTML or text) as plain Markdown: links, paragraphs, lists."""
    if not text:
        return ""
    if "<" not in text:
        return htmlmod.unescape(text).strip()
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", text)
    t = re.sub(
        r'(?is)<a\s[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        lambda m: _md_link(m.group(2), m.group(1)),
        t,
    )
    t = re.sub(r"(?i)<br\s*/?>", "\n", t)
    t = re.sub(r"(?i)<li[^>]*>", "\n- ", t)
    t = re.sub(r"(?i)</(p|div|ul|ol|h\d|blockquote)>", "\n\n", t)
    t = re.sub(r"(?i)<(b|strong)>(.*?)</\1>", r"**\2**", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = htmlmod.unescape(t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _md_link(label: str, href: str) -> str:
    label = re.sub(r"<[^>]+>", "", label).strip()
    href = htmlmod.unescape(href).strip()
    if not label or label == href:
        return href
    return f"[{label}]({href})"


_URL = re.compile(r"https?://[^\s<>\"')\]]+")


def _links(text: str) -> list[tuple[str, str]]:
    """(label, url) pairs of a text or Markdown blob (label = text before it)."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", text):
        out.append((m.group(1), m.group(2)))
    last = 0
    for m in _URL.finditer(text):
        url = m.group(0).rstrip(".,;:-")
        # The label is the text since the previous link (at most 40 chars).
        before = text[max(last, m.start() - 40) : m.start()]
        last = m.end()
        if any(url == u for _, u in out):
            continue
        out.append((before.split("\n")[-1], url))
    return out


def feed_hints(text: str) -> list[str]:
    out: list[str] = []
    for label, url in _links(text):
        if re.search(r"\brss\b|\bfeed\b", label, re.I) or _FEEDISH.search(url):
            if url not in out and "spotify.com" not in url and "apple.com" not in url:
                out.append(url)
    return out


def transcript_hints(text: str) -> list[str]:
    out: list[str] = []
    for label, url in _links(text):
        if re.search(r"transcript", label, re.I) or re.search(r"transcript", url, re.I):
            if url not in out:
                out.append(url)
    return out


_CHAPTER = re.compile(
    r"(?:^|(?<=[\s(\[]))\(?\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\)?\s*[-–—:]?\s+(?=\S)", re.M
)


def chapters_from_notes(text: str) -> list[dict[str, Any]]:
    """Timestamp lines in show notes → ``[{start_s, title}]``.

    Handles ``(1:00:17) - Leaving OpenAI`` on its own line and run together
    (``(00:00) - Intro(02:26) - Sponsors``). Needs three or more increasing
    stamps, else nothing."""
    plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text or "")
    found = list(_CHAPTER.finditer(plain))
    out: list[dict[str, Any]] = []
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(plain)
        title = plain[m.end() : end].split("\n", 1)[0].strip(" -–—(").strip()
        start = feeds.parse_timestamp(m.group(1))
        if start is None or not title:
            continue
        out.append({"start_s": start, "title": title[:200]})
    starts = [c["start_s"] for c in out]
    if len(out) < 3 or starts != sorted(starts) or len(set(starts)) != len(starts):
        return []
    return out


def identity(feed_url: str, guid: str) -> str:
    parts = urlsplit(feed_url.strip())
    base = f"{(parts.hostname or '').lower()}{parts.path.rstrip('/')}"
    if parts.query:
        base += "?" + parts.query
    digest = hashlib.sha1(f"{base}\n{guid.strip()}".encode("utf-8")).hexdigest()
    return f"podcast:{digest[:32]}"


def _iso_dt(value: str) -> Optional[datetime]:
    v = (value or "").strip()
    if not v:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            return datetime.fromisoformat(v).replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(v.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


# ── step 1: identify ─────────────────────────────────────────────────────────


def _page_meta(html: str) -> tuple[dict[str, str], list[str]]:
    """All meta tags of a page (full length) and its RSS ``<link>`` hrefs."""
    parser = lp._Meta()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001
        pass
    alternates = re.findall(
        r'<link[^>]+type=["\']application/(?:rss|atom)\+xml["\'][^>]*href=["\']([^"\']+)',
        html,
        re.I,
    ) + re.findall(
        r'<link[^>]+href=["\']([^"\']+)["\'][^>]*type=["\']application/(?:rss|atom)\+xml',
        html,
        re.I,
    )
    meta = dict(parser.meta)
    if parser.title and "title" not in meta:
        meta["title"] = parser.title.strip()
    return meta, [htmlmod.unescape(a) for a in alternates]


def _spotify_token(cfg: Any, session: Any = None) -> str:
    sp = getattr(getattr(cfg, "sources", None), "spotify", None)
    if not sp or not sp.client_id or not sp.client_secret:
        return ""
    import base64  # noqa: PLC0415

    import requests  # noqa: PLC0415

    auth = base64.b64encode(f"{sp.client_id}:{sp.client_secret}".encode()).decode()
    try:
        resp = (session or requests).post(
            "https://accounts.spotify.com/api/token",
            data={"grant_type": "client_credentials"},
            headers={"Authorization": f"Basic {auth}"},
            timeout=15,
        )
        return str(resp.json().get("access_token") or "") if resp.status_code == 200 else ""
    except Exception as exc:  # noqa: BLE001 — fall back to the page
        logger.info("sources: spotify token failed: %s", exc)
        return ""


def identify_spotify(url: str, cfg: Any, *, session: Any = None) -> Hint:
    m = _SPOTIFY.match(url.strip())
    assert m
    kind, sid = m.group(1).lower(), m.group(2)
    page = f"https://open.spotify.com/{kind}/{sid}"
    token = _spotify_token(cfg, session)
    if token:
        try:
            got = _spotify_api(kind, sid, token, cfg, session)
            if got is not None:
                return got
        except Exception as exc:  # noqa: BLE001 — the page still works
            logger.info("sources: spotify api failed for %s: %s", sid, exc)
    resp = fetch.get(page, cfg, accept="text/html,application/xhtml+xml", session=session)
    if resp.status >= 400:
        raise SourceError(f"Spotify answered HTTP {resp.status} for this link")
    meta, _ = _page_meta(resp.text)
    title = htmlmod.unescape(meta.get("og:title", "")).strip()
    og_desc = htmlmod.unescape(meta.get("og:description", ""))
    desc = htmlmod.unescape(meta.get("description", ""))
    show = ""
    if kind == "episode":
        if " · " in og_desc:
            show = og_desc.rsplit(" · ", 1)[0].strip()
        found = re.match(r"Listen to this episode from (.+?) on Spotify\.", desc)
        if found:
            show = show or found.group(1).strip()
            desc = desc[found.end() :].strip()
    else:
        show = title
        found = re.match(r"Listen to (.+?) on Spotify\.", desc)
        if found:
            desc = desc[found.end() :].strip()
    publisher = ""
    if kind == "show" and " · " in og_desc:
        publisher = og_desc.split(" · ")[-1].strip()
    duration = meta.get("music:duration", "")
    return Hint(
        platform="spotify",
        show=show,
        title="" if kind == "show" else title,
        published=_iso_dt(meta.get("music:release_date", "")),
        duration_s=float(duration) if duration.isdigit() else None,
        publisher=publisher,
        notes=desc,
        feed_hints=feed_hints(desc),
        transcript_hints=transcript_hints(desc),
        image=meta.get("og:image", ""),
        is_show=kind == "show",
        page_url=page,
    )


def _spotify_api(kind: str, sid: str, token: str, cfg: Any, session: Any) -> Optional[Hint]:
    import requests  # noqa: PLC0415

    resp = (session or requests).get(
        f"https://api.spotify.com/v1/{kind}s/{sid}?market=US",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    show = data.get("show") or data
    notes = str(data.get("description") or "")
    return Hint(
        platform="spotify",
        show=str(show.get("name") or ""),
        title="" if kind == "show" else str(data.get("name") or ""),
        published=_iso_dt(str(data.get("release_date") or "")),
        duration_s=(data.get("duration_ms") or 0) / 1000 or None,
        publisher=str(show.get("publisher") or ""),
        notes=notes,
        feed_hints=feed_hints(notes),
        transcript_hints=transcript_hints(notes),
        image=str(((data.get("images") or [{}])[0]).get("url") or ""),
        is_show=kind == "show",
        page_url=f"https://open.spotify.com/{kind}/{sid}",
    )


def _itunes(path: str, cfg: Any, session: Any) -> list[dict[str, Any]]:
    resp = fetch.get(
        f"https://itunes.apple.com/{path}", cfg, accept="application/json", session=session
    )
    if resp.status >= 400:
        return []
    try:
        return list((resp.json() or {}).get("results") or [])
    except ValueError:
        return []


def identify_apple(url: str, cfg: Any, *, session: Any = None) -> Hint:
    m = _APPLE.match(url.strip())
    assert m
    show_id, ep_id = m.group(1), m.group(2)
    results = _itunes(f"lookup?id={show_id}&entity=podcastEpisode&limit=200", cfg, session)
    show = next(
        (r for r in results if r.get("wrapperType") == "track" and r.get("kind") == "podcast"), None
    )
    if show is None:
        show = next((r for r in results if r.get("feedUrl")), None)
    if show is None:
        raise SourceError("Apple Podcasts has no show for this link")
    hint = Hint(
        platform="apple",
        show=str(show.get("collectionName") or ""),
        publisher=str(show.get("artistName") or ""),
        feed_url=str(show.get("feedUrl") or ""),
        image=str(show.get("artworkUrl600") or ""),
        is_show=not ep_id,
        page_url=url.strip(),
    )
    if ep_id:
        ep = next((r for r in results if str(r.get("trackId")) == ep_id), None)
        if ep is None:
            ep = next(
                (
                    r
                    for r in _itunes(f"lookup?id={ep_id}&entity=podcastEpisode", cfg, session)
                    if str(r.get("trackId")) == ep_id
                ),
                None,
            )
        if ep is None:
            _apple_page(hint, url, cfg, session)
        if ep is not None:
            hint.title = str(ep.get("trackName") or "")
            hint.guid = str(ep.get("episodeGuid") or "")
            hint.published = _iso_dt(str(ep.get("releaseDate") or ""))
            ms = ep.get("trackTimeMillis")
            hint.duration_s = float(ms) / 1000 if ms else None
            hint.notes = str(ep.get("description") or "")
            hint.transcript_hints = transcript_hints(hint.notes)
    return hint


def _apple_page(hint: Hint, url: str, cfg: Any, session: Any) -> None:
    """Older episodes are missing from iTunes lookups: read the episode page
    (``og:description`` = "Podcast Episode · {show} · July 24, 2025 · 1h 42m")."""
    try:
        resp = fetch.get(url, cfg, accept="text/html", session=session)
    except SourceError:
        return
    if resp.status >= 400:
        return
    meta, _ = _page_meta(resp.text)
    hint.title = htmlmod.unescape(meta.get("apple:title") or meta.get("og:title") or "").strip()
    bits = [b.strip() for b in htmlmod.unescape(meta.get("og:description", "")).split(" · ")]
    for b in bits[2:]:
        try:
            hint.published = datetime.strptime(b, "%B %d, %Y").replace(tzinfo=timezone.utc)
        except ValueError:
            dur = re.fullmatch(r"(?:(\d+)h)?\s*(?:(\d+)m(?:in)?)?", b)
            if dur and (dur.group(1) or dur.group(2)):
                hint.duration_s = int(dur.group(1) or 0) * 3600 + int(dur.group(2) or 0) * 60


def identify_page(url: str, cfg: Any, platform: str, *, session: Any = None) -> Hint:
    """Pocket Casts / Overcast pages: episode title, show and the feed or
    Apple link they carry."""
    resp = fetch.get(url, cfg, accept="text/html,application/xhtml+xml", session=session)
    if resp.status >= 400:
        raise SourceError(f"{platform} answered HTTP {resp.status} for this link")
    meta, alternates = _page_meta(resp.text)
    apple = re.search(r"https?://(?:podcasts|itunes)\.apple\.com/[^\s\"'<>]+/id\d+", resp.text)
    hint = Hint(
        platform=platform,
        title=htmlmod.unescape(meta.get("og:title") or meta.get("title") or "").strip(),
        show=htmlmod.unescape(meta.get("og:site_name") or "").strip(),
        notes=htmlmod.unescape(meta.get("og:description") or meta.get("description") or ""),
        image=meta.get("og:image", ""),
        page_url=url.strip(),
    )
    hint.feed_hints = list(dict.fromkeys(alternates + feed_hints(resp.text)))
    if apple:
        try:
            ah = identify_apple(apple.group(0), cfg, session=session)
            hint.show = hint.show or ah.show
            hint.publisher = ah.publisher
            hint.feed_url = ah.feed_url
        except SourceError:
            pass
    if platform == "overcast" and " — " in hint.title:
        ep, show = hint.title.rsplit(" — ", 1)
        hint.title, hint.show = ep.strip(), hint.show or show.strip()
    return hint


def identify(url: str, cfg: Any, *, session: Any = None) -> tuple[Hint, Optional[feeds.Feed]]:
    """The hint for ``url`` and, when ``url`` is itself a feed, that feed."""
    u = url.strip()
    if _SPOTIFY.match(u):
        return identify_spotify(u, cfg, session=session), None
    if _APPLE.match(u):
        return identify_apple(u, cfg, session=session), None
    if _POCKETCASTS.match(u):
        return identify_page(u, cfg, "pocketcasts", session=session), None
    if _OVERCAST.match(u):
        return identify_page(u, cfg, "overcast", session=session), None
    feed = feeds.fetch_feed(u, cfg, session=session)
    return (
        Hint(
            platform="rss",
            show=feed.title,
            publisher=feed.author,
            feed_url=feed.url,
            is_show=True,
            page_url=u,
        ),
        feed,
    )


# ── step 2: find the feed ────────────────────────────────────────────────────


def _rank_itunes(results: list[dict[str, Any]], show: str, publisher: str) -> list[dict[str, Any]]:
    want = norm_show(show)
    pub = norm_show(publisher)

    def score(r: dict[str, Any]) -> float:
        name = norm_show(str(r.get("collectionName") or ""))
        artist = norm_show(str(r.get("artistName") or ""))
        s = 0.0
        if name == want:
            s += 3
        elif want and name.startswith(want):
            s += 1  # "<show> | 5 minute podcast summaries"
        else:
            s += SequenceMatcher(None, name, want).ratio()
        if pub and artist == pub:
            s += 2
        elif want and artist and want.startswith(artist):
            s += 1.5  # "Lex Fridman" for "Lex Fridman Podcast"
        elif want and artist and artist in want:
            s += 0.5  # "Fridman Podcast": a copy borrowing the name
        return s

    usable = [r for r in results if r.get("feedUrl")]
    return sorted(usable, key=score, reverse=True)


def _podcast_index(show: str, cfg: Any, session: Any) -> list[str]:
    pi = getattr(getattr(cfg, "sources", None), "podcast_index", None)
    if not pi or not pi.key or not pi.secret or not show:
        return []
    import requests  # noqa: PLC0415

    now = str(int(time.time()))
    auth = hashlib.sha1(f"{pi.key}{pi.secret}{now}".encode()).hexdigest()
    try:
        resp = (session or requests).get(
            f"https://api.podcastindex.org/api/1.0/search/bytitle?q={quote(show)}&max=5",
            headers={
                "User-Agent": fetch.user_agent(cfg),
                "X-Auth-Key": pi.key,
                "X-Auth-Date": now,
                "Authorization": auth,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        want = norm_show(show)
        found = [f for f in resp.json().get("feeds") or [] if f.get("url")]
        found.sort(key=lambda f: norm_show(str(f.get("title") or "")) != want)
        return [str(f["url"]) for f in found]
    except Exception as exc:  # noqa: BLE001
        logger.info("sources: podcast index search failed: %s", exc)
        return []


def feed_candidates(hint: Hint, cfg: Any, *, session: Any = None) -> Iterator[str]:
    """Feeds to try, best first, without repeats. Lazy: the search APIs are
    only asked when the feeds the link itself names did not match."""
    seen: set[str] = set()

    def fresh(urls: Iterable[str]) -> Iterator[str]:
        for u in urls:
            key = u.strip().rstrip("/").lower()
            if key and key not in seen:
                seen.add(key)
                yield u.strip()

    yield from fresh([hint.feed_url] if hint.feed_url else [])
    yield from fresh(hint.feed_hints)
    if not hint.show:
        return
    term = quote(hint.show)
    results = _itunes(f"search?media=podcast&entity=podcast&limit=10&term={term}", cfg, session)
    yield from fresh(
        str(r["feedUrl"]) for r in _rank_itunes(results, hint.show, hint.publisher)[:3]
    )
    yield from fresh(_podcast_index(hint.show, cfg, session))


# ── step 3: match the episode ────────────────────────────────────────────────


def score_episode(hint: Hint, ep: feeds.Episode) -> dict[str, Any]:
    """How well ``ep`` matches ``hint``: ``{score, title, date_ok, duration_ok, accept}``."""
    if hint.guid and ep.guid == hint.guid:
        return {"score": 2.0, "title": 1.0, "date_ok": True, "duration_ok": True, "accept": True}
    ts = title_score(hint.title, ep.title)
    n_hint, n_ep = episode_number(hint.title), episode_number(ep.title) or ep.episode_no
    if n_hint is not None and n_ep is not None and n_hint != n_ep:
        ts = min(ts, 0.5)  # "#506" never matches "#505", whatever the words
    date_ok: Optional[bool] = None
    if hint.published and ep.published:
        date_ok = abs(hint.published - ep.published) <= DATE_WINDOW
    duration_ok: Optional[bool] = None
    if hint.duration_s and ep.duration_s:
        duration_ok = abs(hint.duration_s - ep.duration_s) <= max(60.0, 0.05 * hint.duration_s)
    accept = (ts >= 0.9 and date_ok is not False) or (
        ts >= 0.75 and date_ok is True and duration_ok is True
    )
    score = ts + (0.3 if date_ok else 0) + (0.2 if duration_ok else 0)
    if date_ok is False:
        score -= 0.5
    return {
        "score": round(score, 3),
        "title": round(ts, 3),
        "date_ok": date_ok,
        "duration_ok": duration_ok,
        "accept": accept,
    }


def match_episode(
    hint: Hint, feed: feeds.Feed
) -> tuple[Optional[feeds.Episode], list[tuple[feeds.Episode, dict[str, Any]]]]:
    """The accepted episode (or None) and the ranked near matches."""
    scored = [(ep, score_episode(hint, ep)) for ep in feed.episodes if ep.enclosure_url]
    scored.sort(key=lambda p: p[1]["score"], reverse=True)
    accepted = [p for p in scored if p[1]["accept"]]
    if accepted:
        best = accepted[0]
        # Two accepted episodes with the same score: unsure, ask.
        if len(accepted) > 1 and accepted[1][1]["score"] == best[1]["score"]:
            return None, scored[:3]
        return best[0], scored[:3]
    return None, [p for p in scored[:3] if p[1]["title"] >= 0.4]


# ── the bundle ───────────────────────────────────────────────────────────────


def _candidate(
    ep: feeds.Episode, feed: feeds.Feed, score: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    return {
        "guid": ep.guid,
        "title": ep.title,
        "published": ep.published.isoformat() if ep.published else "",
        "duration_s": ep.duration_s,
        "feed_url": feed.url,
        "show": feed.title,
        **({"match": score} if score else {}),
    }


def episode_bundle(
    feed: feeds.Feed, ep: feeds.Episode, *, source_url: str, hint: Optional[Hint] = None
) -> Bundle:
    notes_md = html_to_markdown(ep.description) or (hint.notes if hint else "")
    companions: list[Asset] = []
    if notes_md:
        companions.append(Asset(role="notes", text=notes_md, format="markdown"))
    chapters = ep.chapters or chapters_from_notes(notes_md)
    if not chapters and ep.chapters_url:
        companions.append(Asset(role="chapters", url=ep.chapters_url, format="podcast-chapters"))
    for t in ep.transcripts:
        companions.append(
            Asset(
                role="transcript",
                url=t["url"],
                mime=t.get("type", ""),
                format=_transcript_format(t),
            )
        )
    # The feed's notes keep their line breaks; Spotify's run together
    # ("…-transcriptCONTACT LEX"), so its links are only a fallback.
    hints = transcript_hints(notes_md) or (hint.transcript_hints if hint else [])
    for url in dict.fromkeys(hints):
        if not any(a.url == url for a in companions):
            companions.append(Asset(role="transcript", url=url, format="page"))
    cover = ep.image or feed.image or (hint.image if hint else "")
    if cover:
        companions.append(Asset(role="cover", url=cover))
    alternatives = [
        u
        for u in (source_url if source_url != feed.url else "", hint.page_url if hint else "")
        if u
    ]
    alternatives = list(dict.fromkeys(alternatives))
    return Bundle(
        resolver=NAME,
        identity=identity(feed.url, ep.guid),
        title=ep.title,
        source_url=source_url,
        canonical_url=_canonical(ep.link),
        primary=Asset(
            role="audio",
            url=ep.enclosure_url,
            mime=ep.enclosure_type or "audio/mpeg",
            size=ep.enclosure_length,
        ),
        companions=companions,
        meta={
            "show": feed.title,
            "publisher": feed.author or (hint.publisher if hint else ""),
            "feed_url": feed.url,
            "show_page": feed.link,
            "guid": ep.guid,
            "published": ep.published.isoformat() if ep.published else "",
            "duration_s": ep.duration_s or (hint.duration_s if hint else None),
            "episode_no": ep.episode_no or episode_number(ep.title),
            "chapters": chapters,
            "platform": hint.platform if hint else "rss",
        },
        alternatives=alternatives,
        destinations=["library_audio"],
    )


def _canonical(url: str) -> str:
    if not url:
        return ""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    return canonical_url(url)


def _transcript_format(t: dict[str, str]) -> str:
    mime = (t.get("type") or "").lower()
    url = (t.get("url") or "").lower()
    for fmt, keys in (
        ("vtt", ("vtt",)),
        ("srt", ("srt", "subrip")),
        ("json", ("json",)),
        ("html", ("html",)),
        ("text", ("text/plain", ".txt")),
    ):
        if any(k in mime or url.endswith(k) for k in keys):
            return fmt
    return "text"


def resolve(
    url: str, cfg: Any, *, session: Any = None, guid: str = "", feed_url: str = ""
) -> Bundle:
    """Resolve a podcast link. ``guid`` (+ ``feed_url``) picks one of the
    candidates a previous resolve returned."""
    url = url.strip()
    if guid and feed_url:
        feed = feeds.fetch_feed(feed_url, cfg, session=session)
        ep = next((e for e in feed.episodes if e.guid == guid), None)
        if ep is None:
            raise SourceError("that episode is no longer in the feed")
        return episode_bundle(feed, ep, source_url=url)
    hint, own_feed = identify(url, cfg, session=session)
    if hint.is_show and not hint.title:
        feed = own_feed
        if feed is None:
            for candidate in islice(feed_candidates(hint, cfg, session=session), MAX_FEEDS_TRIED):
                try:
                    feed = feeds.fetch_feed(candidate, cfg, session=session)
                    break
                except SourceError:
                    continue
        if feed is None:
            return _unavailable(url, hint)
        eps = [e for e in feed.episodes if e.enclosure_url]
        eps.sort(
            key=lambda e: e.published or datetime.min.replace(tzinfo=timezone.utc), reverse=True
        )
        return Bundle(
            resolver=NAME,
            title=feed.title,
            source_url=url,
            canonical_url=feed.link,
            meta={
                "show": feed.title,
                "publisher": feed.author,
                "feed_url": feed.url,
                "is_show": True,
                "platform": hint.platform,
            },
            destinations=["library_audio"],
            candidates=[_candidate(e, feed) for e in eps[:SHOW_CANDIDATES]],
        )
    near: list[dict[str, Any]] = []
    tried: list[str] = []
    for candidate in islice(feed_candidates(hint, cfg, session=session), MAX_FEEDS_TRIED):
        tried.append(candidate)
        try:
            feed = feeds.fetch_feed(candidate, cfg, session=session)
        except SourceError as exc:
            logger.info("sources: feed %s skipped: %s", candidate, exc)
            continue
        ep, ranked = match_episode(hint, feed)
        if ep is not None:
            return episode_bundle(feed, ep, source_url=url, hint=hint)
        near += [_candidate(e, feed, s) for e, s in ranked]
    if near:
        near.sort(key=lambda c: c["match"]["score"], reverse=True)
        return Bundle(
            resolver=NAME,
            title=hint.title,
            source_url=url,
            meta={"show": hint.show, "platform": hint.platform, "feeds_tried": tried},
            destinations=["library_audio"],
            candidates=near[:3],
        )
    return _unavailable(url, hint, tried)


_LATEST = {"", "latest", "last", "newest", "ultimo", "ultima", "l'ultimo", "l'ultima"}
_EPISODE_NO = re.compile(r"(?:#|n[.°]?|no\.?|ep\.?|episode|episodio|puntata)?\s*(\d{1,5})", re.I)


def _same_show(wanted: str, title: str) -> bool:
    """Whether a feed found by search is the show that was named: one name's
    words are all in the other ("Lex Fridman" / "Lex Fridman Podcast")."""
    a, b = set(norm_show(wanted).split()), set(norm_show(title).split())
    return bool(a and b) and (a <= b or b <= a)


def _feeds_named(show: str, cfg: Any, session: Any) -> Iterator[str]:
    """Feeds for a show's spoken name, in Apple's order. A copy can carry the
    exact words ("Lex Fridman") while the real show's title is longer, so the
    closest title is no guide here; popularity is."""
    term = quote(show)
    for r in _itunes(f"search?media=podcast&entity=podcast&limit=10&term={term}", cfg, session):
        if r.get("feedUrl") and _same_show(show, str(r.get("collectionName") or "")):
            yield str(r["feedUrl"])
    yield from _podcast_index(show, cfg, session)


def resolve_name(show: str, episode: str, cfg: Any, *, session: Any = None) -> Bundle:
    """Resolve an episode named in words. Only the first feed that is the
    named show is asked: the next ones may be copies that borrow its name."""
    show, episode = show.strip(), episode.strip()
    if not norm_show(show):
        raise SourceError("which podcast? give the show's name")
    hint = Hint(platform="name", show=show, title=episode)
    feed: Optional[feeds.Feed] = None
    for candidate in islice(_feeds_named(show, cfg, session), MAX_FEEDS_TRIED):
        try:
            found = feeds.fetch_feed(candidate, cfg, session=session)
        except SourceError as exc:
            logger.info("sources: feed %s skipped: %s", candidate, exc)
            continue
        if _same_show(show, found.title):
            feed = found
            break
    if feed is None:
        raise SourceError(f"no podcast called {show!r} was found")
    episodes = [e for e in feed.episodes if e.enclosure_url]
    episodes.sort(
        key=lambda e: e.published or datetime.min.replace(tzinfo=timezone.utc), reverse=True
    )
    if not episodes:
        raise SourceError(f"{feed.title} has no episodes with audio in its feed")

    number = _EPISODE_NO.fullmatch(episode)
    if episode.lower() in _LATEST:
        picks = episodes[:1]
    elif number:
        wanted = int(number.group(1))
        picks = [e for e in episodes if (episode_number(e.title) or e.episode_no) == wanted]
    else:
        best, near = match_episode(hint, feed)
        words = set(norm_title(episode).split())
        picks = [best] if best is not None else []
        if not picks and words:
            # Part of a title: every word that was said is in it.
            picks = [e for e in episodes if words <= set(norm_title(e.title).split())]
        if not picks and near:
            return _pick_one(feed, [e for e, _score in near])
    if len(picks) == 1:
        return episode_bundle(feed, picks[0], source_url=feed.url)
    return _pick_one(feed, picks or episodes[:3])


def _pick_one(feed: feeds.Feed, episodes: list[feeds.Episode]) -> Bundle:
    return Bundle(
        resolver=NAME,
        title=feed.title,
        source_url=feed.url,
        meta={"show": feed.title, "feed_url": feed.url, "platform": "name"},
        destinations=["library_audio"],
        candidates=[_candidate(e, feed) for e in episodes[:3]],
    )


def _unavailable(url: str, hint: Hint, tried: Optional[list[str]] = None) -> Bundle:
    where = {"spotify": "Spotify", "apple": "Apple Podcasts"}.get(hint.platform, "this app")
    reason = (
        f"No public feed carries this episode, so it can't be saved. It may only exist on {where}."
        if hint.show
        else "This link doesn't say which podcast it belongs to."
    )
    return Bundle(
        resolver=NAME,
        title=hint.title or hint.show,
        source_url=url,
        meta={"show": hint.show, "platform": hint.platform, "feeds_tried": tried or []},
        unavailable=reason,
    )
