"""Sources: the podcast resolver and save (docs/plans/SOURCES.md).

Fixtures are trimmed from the worked example (a Spotify episode of the Lex
Fridman Podcast, checked by hand on 2026-12-10): the page's meta tags, an
iTunes search that returns the real feed plus two look-alikes, and a short
feed. No network: a fake HTTP session serves every URL.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils.config import BackupConfig, SourcesConfig
from pawn_server.core import api_server, library, sources
from pawn_server.core.sources import extras, feeds, podcast
from pawn_server.core.sources.bundle import Bundle, SourceError
from pawn_server.core.sources.save import save_bundle
from tests.test_library import AUTH
from tests.test_library import env as library_env  # noqa: F401  (fixture)

EPISODE_URL = "https://open.spotify.com/episode/7Cc2IgwpnRm2OS32OWIPqX"
SHOW_URL = "https://open.spotify.com/show/2MAi0BvDc6GTFvKFPXnkCL"
FEED = "https://lexfridman.com/feed/podcast/"
ACAST = "https://feeds.acast.com/public/shows/copy"
SUMMARY = "https://www.spreaker.com/show/4920847/episodes/feed"
MP3 = "https://media.blubrry.com/takeituneasy/lex_ai_daniel_kokotajlo.mp3"
MP3_FINAL = "https://content.blubrry.com/takeituneasy/lex_ai_daniel_kokotajlo.mp3"
TRANSCRIPT = "https://lexfridman.com/daniel-kokotajlo-transcript"
AUDIO = b"ID3" + bytes(range(256)) * 64  # 16 kB

TITLE = "#506 – Threat of Superintelligent AI and the Future of Human Civilization"

SPOTIFY_NOTES = (
    "Listen to this episode from Lex Fridman Podcast on Spotify. Daniel Kokotajlo is an AI "
    "researcher.Transcript:https://lexfridman.com/daniel-kokotajlo-transcriptCONTACT LEX:"
    "Feedback - https://lexfridman.com/survey"
    "OUTLINE:(00:00) - Introduction(02:26) - Sponsors, Comments, and Reflections"
    "(10:20) - Details of AI swarm attack"
    "PODCAST LINKS:- Podcast Website: https://lexfridman.com/podcast"
    "- RSS: https://lexfridman.com/feed/podcast/- Podcast Playlist: https://www.youtube.com/x"
)


def spotify_page(
    notes: str = SPOTIFY_NOTES, title: str = TITLE, show: str = "Lex Fridman Podcast"
) -> str:
    return (
        "<html><head>"
        f'<meta name="description" content="{notes}"/>'
        '<meta name="music:duration" content="13660"/>'
        '<meta name="music:release_date" content="2026-12-01T23:58:00Z"/>'
        f'<meta property="og:title" content="{title}"/>'
        f'<meta property="og:description" content="{show} · Episode"/>'
        '<meta property="og:image" content="https://i.scdn.co/cover.jpg"/>'
        "</head><body></body></html>"
    )


def item(
    title: str,
    guid: str,
    when: str,
    *,
    mp3: str = MP3,
    duration: str = "3:48:01",
    description: str = "",
    extra: str = "",
) -> str:
    return (
        "<item>"
        f"<title>{title}</title><link>https://lexfridman.com/{guid}/?utm_source=rss</link>"
        f"<guid isPermaLink='false'>https://lexfridman.com/?p={guid}</guid>"
        f"<pubDate>{when}</pubDate>"
        f"<itunes:duration>{duration}</itunes:duration>"
        f'<enclosure url="{mp3}" length="{len(AUDIO)}" type="audio/mpeg"/>'
        f"<description><![CDATA[{description}]]></description>"
        f"{extra}"
        "</item>"
    )


EP_NOTES = (
    "<p>Daniel Kokotajlo is an AI researcher.</p>"
    f'<p>Transcript: <a href="{TRANSCRIPT}">{TRANSCRIPT}</a></p>'
    "<p><b>OUTLINE:</b><br/>(00:00) – Introduction<br/>(02:26) – Sponsors, Comments, and Reflections"
    "<br/>(10:20) – Details of AI swarm attack<br/>(1:00:17) – Leaving OpenAI</p>"
)


def feed_xml(items: str, title: str = "Lex Fridman Podcast", author: str = "Lex Fridman") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" '
        'xmlns:podcast="https://podcastindex.org/namespace/1.0">'
        f"<channel><title>{title}</title><link>https://lexfridman.com/</link>"
        f"<itunes:author>{author}</itunes:author>"
        '<itunes:image href="https://lexfridman.com/cover.jpg"/>'
        f"{items}</channel></rss>"
    )


REAL_FEED = feed_xml(
    item(TITLE, "7841", "Tue, 01 Dec 2026 22:43:29 +0000", description=EP_NOTES)
    + item(
        "#505 – GTA 6, Crime, Jewel Heists",
        "7826",
        "Thu, 19 Nov 2026 04:37:34 +0000",
        mp3="https://media.blubrry.com/x/505.mp3",
    )
    + item(
        "#504 – Russia-Ukraine War",
        "7818",
        "Tue, 10 Nov 2026 23:52:44 +0000",
        mp3="https://media.blubrry.com/x/504.mp3",
    )
)

ITUNES_SEARCH = {
    "results": [
        {
            "collectionName": "Lex Fridman Podcast",
            "artistName": "Fridman Podcast",
            "feedUrl": ACAST,
        },
        {
            "collectionName": "Lex Fridman Podcast | 5 minute podcast summaries",
            "artistName": "5 minute podcast summaries",
            "feedUrl": SUMMARY,
        },
        {"collectionName": "Lex Fridman Podcast", "artistName": "Lex Fridman", "feedUrl": FEED},
    ]
}

TRANSCRIPT_PAGE = (
    "<html><head><title>Transcript for Daniel Kokotajlo</title></head><body><article>"
    + "<h1>Transcript for Daniel Kokotajlo</h1>"
    + "".join(
        f"<p>(00:{i % 60:02d}:00) Lex Fridman: words of paragraph {i} " + "talk " * 40 + "</p>"
        for i in range(80)
    )
    + "</article></body></html>"
)


class FakeResp:
    def __init__(self, url: str, status: int, headers: dict[str, str], body: bytes) -> None:
        self.url = url
        self.status_code = status
        self.headers = headers
        self._body = body

    def iter_content(self, size: int):
        for i in range(0, len(self._body), size):
            yield self._body[i : i + size]

    def close(self) -> None:
        pass


class FakeSession:
    """URL → (status, headers, body); counts GETs per URL."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url: str, headers: Optional[dict] = None, **_kw: Any) -> FakeResp:
        self.calls.append(url)
        hit = self.routes.get(url)
        if hit is None:
            return FakeResp(url, 404, {"content-type": "text/plain"}, b"not found")
        if isinstance(hit, tuple) and hit[0] in (301, 302):
            return FakeResp(url, hit[0], {"location": hit[1]}, b"")
        status, ctype, body = hit if isinstance(hit, tuple) else (200, "text/html", hit)
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        hdrs = {"content-type": ctype, "content-length": str(len(data))}
        return FakeResp(url, status, hdrs, data)


def routes(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "https://open.spotify.com/episode/7Cc2IgwpnRm2OS32OWIPqX": spotify_page(),
        FEED: (200, "application/rss+xml", REAL_FEED),
        ACAST: (200, "application/rss+xml", feed_xml("", author="Fridman Podcast")),
        SUMMARY: (200, "application/rss+xml", feed_xml("", title="Summaries")),
        MP3: (302, MP3_FINAL),
        MP3_FINAL: (200, "audio/mpeg", AUDIO),
        TRANSCRIPT: TRANSCRIPT_PAGE,
    }
    base.update(over)
    return base


def itunes_url(term: str) -> str:
    return f"https://itunes.apple.com/search?media=podcast&entity=podcast&limit=10&term={term}"


def cfg_for(tmp_path: Any = None, **over: Any) -> SimpleNamespace:
    from pawn_agent.utils.config import BrowseConfig, LibraryConfig, PortalConfig

    portal = PortalConfig()
    portal.link_preview.allow_private = True  # no DNS in tests
    browse = BrowseConfig()
    browse.server.enabled = False
    cfg = SimpleNamespace(
        portal=portal,
        sources=SourcesConfig(),
        library=LibraryConfig(auto_enrich=False),
        browse=browse,
        db_dsn="sqlite://",
        agent=SimpleNamespace(sallm=SimpleNamespace(state_dir=str(tmp_path or "/tmp"))),
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture(autouse=True)
def _clear_caches() -> None:
    sources.CACHE._data.clear()
    feeds.FEED_CACHE._data.clear()


# ── helpers ──────────────────────────────────────────────────────────────────


def test_matches_known_podcast_links() -> None:
    assert podcast.matches(EPISODE_URL)
    assert podcast.matches(SHOW_URL)
    assert podcast.matches("https://podcasts.apple.com/us/podcast/x/id1434243584?i=1000123")
    assert podcast.matches(FEED)
    assert podcast.matches("https://feeds.megaphone.fm/abc")
    assert not podcast.matches("https://lexfridman.com/daniel-kokotajlo")
    assert not podcast.matches("https://open.spotify.com/track/abc")


def test_title_normalisation_and_episode_numbers() -> None:
    assert podcast.episode_number(TITLE) == 506
    assert podcast.episode_number("Ep. 12: Hello") == 12
    assert podcast.episode_number("2026 in review") is None
    assert (
        podcast.title_score(
            TITLE, "#506 - Threat of Superintelligent AI and the Future of Human Civilization"
        )
        == 1.0
    )


def test_chapters_from_notes_inline_and_lines() -> None:
    inline = "OUTLINE:(00:00) - Introduction(02:26) - Sponsors, Comments(1:00:17) - Leaving OpenAI"
    got = podcast.chapters_from_notes(inline)
    assert got == [
        {"start_s": 0.0, "title": "Introduction"},
        {"start_s": 146.0, "title": "Sponsors, Comments"},
        {"start_s": 3617.0, "title": "Leaving OpenAI"},
    ]
    lines = "00:00 Intro\n05:10 – The deal\n12:30 Wrap-up\n"
    assert [c["title"] for c in podcast.chapters_from_notes(lines)] == [
        "Intro",
        "The deal",
        "Wrap-up",
    ]
    # Two stamps, or stamps out of order, are not a chapter list.
    assert podcast.chapters_from_notes("at 10:00 and 05:00 and 01:00") == []
    assert podcast.chapters_from_notes("00:00 a\n01:00 b") == []


def test_feed_and_transcript_hints_ignore_run_together_text() -> None:
    assert podcast.feed_hints(SPOTIFY_NOTES) == [FEED]
    assert podcast.feed_hints("RSS: https://lexfridman.com/feed/podcast/- next") == [FEED]


def test_vtt_and_json_transcripts_become_paragraphs() -> None:
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<v Lex>Hello there.\n\n"
        "00:00:04.500 --> 00:00:08.000\n<v Lex>Welcome.\n\n"
        "00:00:09.000 --> 00:00:12.000\n<v Daniel>Thanks for having me.\n"
    )
    md = extras.cues_to_markdown(extras.parse_cues(vtt))
    assert md == "[0:01] **Lex:** Hello there. Welcome.\n\n[0:09] **Daniel:** Thanks for having me."
    js = json.dumps({"segments": [{"startTime": 3700, "speaker": "A", "body": "Late."}]})
    assert extras.cues_to_markdown(extras.parse_json_transcript(js)) == "[1:01:40] **A:** Late."


# ── resolve ──────────────────────────────────────────────────────────────────


def test_spotify_episode_resolves_to_the_feed_enclosure() -> None:
    http = FakeSession(routes())
    bundle = sources.resolve(EPISODE_URL, cfg_for(), session=http)
    assert bundle.ready and not bundle.unavailable
    assert bundle.title == TITLE
    assert bundle.primary is not None and bundle.primary.url == MP3
    assert bundle.meta["feed_url"] == FEED
    assert bundle.meta["guid"] == "https://lexfridman.com/?p=7841"
    assert bundle.meta["episode_no"] == 506
    assert bundle.canonical_url == "https://lexfridman.com/7841"  # utm_* dropped
    assert [c["title"] for c in bundle.meta["chapters"]][:2] == [
        "Introduction",
        "Sponsors, Comments, and Reflections",
    ]
    assert [a.url for a in bundle.companions if a.role == "transcript"] == [TRANSCRIPT]
    assert bundle.alternatives == [EPISODE_URL]
    assert bundle.identity == podcast.identity(FEED, "https://lexfridman.com/?p=7841")
    # The feed named in the show notes was used: no search needed.
    assert not any("itunes.apple.com" in u for u in http.calls)


def test_search_ranks_the_real_feed_above_lookalikes() -> None:
    notes = "Listen to this episode from Lex Fridman Podcast on Spotify. No links here."
    http = FakeSession(
        routes(
            **{
                EPISODE_URL: spotify_page(notes=notes),
                itunes_url("Lex%20Fridman%20Podcast"): (
                    200,
                    "application/json",
                    json.dumps(ITUNES_SEARCH),
                ),
            }
        )
    )
    bundle = sources.resolve(EPISODE_URL, cfg_for(), session=http)
    assert bundle.ready and bundle.meta["feed_url"] == FEED
    assert http.calls.index(FEED) < len(http.calls)
    assert ACAST not in http.calls  # the real feed ranked first and matched


def test_dates_75_minutes_apart_match_but_a_wrong_date_does_not() -> None:
    hint = podcast.Hint(
        platform="spotify",
        title=TITLE,
        published=datetime(2026, 12, 1, 23, 58, tzinfo=timezone.utc),
        duration_s=13660,
    )
    feed = feeds.parse_feed(REAL_FEED.encode(), FEED)
    ep, _ = podcast.match_episode(hint, feed)
    assert ep is not None and ep.guid.endswith("7841")
    hint.published = datetime(2025, 1, 1, tzinfo=timezone.utc)
    hint.duration_s = None
    ep, near = podcast.match_episode(hint, feed)
    assert ep is None and near and near[0][0].guid.endswith("7841")


def test_episode_number_mismatch_never_matches() -> None:
    hint = podcast.Hint(
        platform="spotify",
        title="#505 – Threat of Superintelligent AI and the Future of Human Civilization",
    )
    feed = feeds.parse_feed(REAL_FEED.encode(), FEED)
    assert podcast.score_episode(hint, feed.episodes[0])["accept"] is False


def test_unsure_match_returns_candidates() -> None:
    page = spotify_page(
        title="#506 – Superintelligence and civilization",
        notes="Listen to this episode from Lex Fridman Podcast on Spotify. RSS: https://lexfridman.com/feed/podcast/",
    )
    page = page.replace("2026-12-01T23:58:00Z", "2025-06-01T00:00:00Z")
    http = FakeSession(routes(**{EPISODE_URL: page}))
    bundle = sources.resolve(EPISODE_URL, cfg_for(), session=http)
    assert not bundle.ready and bundle.primary is None
    assert bundle.candidates and bundle.candidates[0]["guid"].endswith("7841")
    # Picking a candidate resolves it exactly.
    picked = sources.resolve(
        EPISODE_URL, cfg_for(), session=http, guid=bundle.candidates[0]["guid"], feed_url=FEED
    )
    assert picked.ready and picked.primary.url == MP3


def test_spotify_only_show_is_unavailable() -> None:
    notes = "Listen to this episode from Exclusive Show on Spotify. Only here."
    http = FakeSession(
        {
            EPISODE_URL: spotify_page(notes=notes, title="Secret episode", show="Exclusive Show"),
            itunes_url("Exclusive%20Show"): (200, "application/json", json.dumps({"results": []})),
        }
    )
    bundle = sources.resolve(EPISODE_URL, cfg_for(), session=http)
    assert bundle.unavailable.startswith("No public feed carries this episode")
    assert "Spotify" in bundle.unavailable
    with pytest.raises(SourceError):
        save_bundle(cfg_for(), bundle)


def _named(show: str, episode: str) -> Bundle:
    # Apple's order: the real show first, then a copy with the exact words.
    results = [
        {"collectionName": "Lex Fridman Podcast", "artistName": "Lex Fridman", "feedUrl": FEED},
        {"collectionName": "Lex Fridman", "artistName": "gUTI", "feedUrl": ACAST},
    ]
    search = (200, "application/json", json.dumps({"results": results}))
    http = FakeSession(routes(**{itunes_url(show.replace(" ", "%20")): search}))
    bundle = sources.resolve_podcast(show, episode, cfg_for(), session=http)
    assert ACAST not in http.calls
    return bundle


@pytest.mark.parametrize("episode", ["505", "#505", "episodio 505"])
def test_podcast_by_name_and_number(episode: str) -> None:
    bundle = _named("Lex Fridman", episode)
    assert bundle.ready and bundle.title.startswith("#505") and bundle.meta["feed_url"] == FEED


@pytest.mark.parametrize("episode", ["", "latest", "ultimo"])
def test_podcast_by_name_latest(episode: str) -> None:
    assert _named("Lex Fridman Podcast", episode).title.startswith("#506")


def test_podcast_by_name_unknown_episode_asks() -> None:
    bundle = _named("Lex Fridman", "9999")
    assert not bundle.ready and bundle.candidates


def test_podcast_by_name_unknown_show() -> None:
    http = FakeSession({})
    with pytest.raises(SourceError, match="no podcast called"):
        sources.resolve_podcast("Nobody", "1", cfg_for(), session=http)


def test_a_pick_resolves_whatever_its_feed_url_looks_like() -> None:
    feed = "https://media.example/shows/12"
    http = FakeSession(routes(**{feed: (200, "application/rss+xml", REAL_FEED)}))
    guid = _named("Lex Fridman", "505").meta["guid"]
    bundle = sources.resolve(feed, cfg_for(), guid=guid, feed_url=feed, session=http)
    assert bundle.ready and bundle.title.startswith("#505")


def test_library_save_by_name_hands_the_job_the_exact_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pawn_agent.tools.cli import library as cli
    from pawn_server.core.sources import job as source_job

    bundle = _named("Lex Fridman", "505")
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(sources, "resolve_podcast", lambda show, ep, cfg: bundle)
    monkeypatch.setattr(source_job, "create_row", lambda cfg, **kw: rows.append(kw) or "src-1")
    monkeypatch.setattr(source_job, "spawn_detached", lambda cfg, jid: 1)
    out = cli.save_source(
        cfg_for(), "", tags=[], collection="", podcast="Lex Fridman", episode="505"
    )
    assert "in the background (job src-1)" in out
    assert rows[0]["guid"] == bundle.meta["guid"] and rows[0]["feed_url"] == FEED
    assert rows[0]["url"] == FEED


def test_show_link_lists_recent_episodes() -> None:
    show_page = (
        '<html><head><meta property="og:title" content="Lex Fridman Podcast"/>'
        '<meta property="og:description" content="Podcast · Lex Fridman"/>'
        f'<meta name="description" content="Listen to Lex Fridman Podcast on Spotify. RSS: {FEED}"/>'
        "</head></html>"
    )
    http = FakeSession(routes(**{SHOW_URL: show_page}))
    bundle = sources.resolve(SHOW_URL, cfg_for(), session=http)
    assert bundle.meta["is_show"] and not bundle.ready
    assert [c["title"][:4] for c in bundle.candidates] == ["#506", "#505", "#504"]


def test_apple_episode_matches_by_guid() -> None:
    url = "https://podcasts.apple.com/us/podcast/x/id1434243584?i=1000700"
    lookup = {
        "results": [
            {
                "wrapperType": "track",
                "kind": "podcast",
                "collectionName": "Lex Fridman Podcast",
                "artistName": "Lex Fridman",
                "feedUrl": FEED,
            },
            {
                "wrapperType": "podcastEpisode",
                "trackId": 1000700,
                "trackName": "Different title in Apple",
                "episodeGuid": "https://lexfridman.com/?p=7826",
            },
        ]
    }
    http = FakeSession(
        routes(
            **{
                "https://itunes.apple.com/lookup?id=1434243584&entity=podcastEpisode&limit=200": (
                    200,
                    "application/json",
                    json.dumps(lookup),
                )
            }
        )
    )
    bundle = sources.resolve(url, cfg_for(), session=http)
    assert bundle.ready and bundle.meta["guid"].endswith("7826")


def test_feed_url_lists_episodes_and_podcasting20_tags_are_read() -> None:
    extra = (
        '<podcast:transcript url="https://lexfridman.com/t.vtt" type="text/vtt"/>'
        '<podcast:chapters url="https://lexfridman.com/c.json" type="application/json+chapters"/>'
    )
    xml = feed_xml(item("Ep. 1: First", "1", "Mon, 01 Jun 2026 10:00:00 +0000", extra=extra))
    feed = feeds.parse_feed(xml.encode(), FEED)
    ep = feed.episodes[0]
    assert ep.transcripts == [
        {"url": "https://lexfridman.com/t.vtt", "type": "text/vtt", "lang": ""}
    ]
    assert ep.chapters_url == "https://lexfridman.com/c.json"
    assert ep.duration_s == 13681.0
    b = podcast.episode_bundle(feed, ep, source_url=FEED)
    assert [(a.role, a.format) for a in b.companions if a.role in ("transcript", "chapters")] == [
        ("chapters", "podcast-chapters"),
        ("transcript", "vtt"),
    ]


# ── transcripts at save time ─────────────────────────────────────────────────


def _bundle(http: FakeSession) -> Bundle:
    return sources.resolve(EPISODE_URL, cfg_for(), session=http)


def _reader(pages: dict[str, int]):
    def read_page(url: str, *, cfg: Any) -> dict[str, Any]:
        words = pages[url]
        return {"markdown": "word " * words, "word_count": words}

    return read_page


def test_transcript_page_on_the_shows_site_is_kept() -> None:
    bundle = _bundle(FakeSession(routes()))
    text, info = extras.transcript(bundle, cfg_for(), read_page=_reader({TRANSCRIPT: 40000}))
    assert info == {"status": "found", "source": TRANSCRIPT, "format": "page"}
    assert len(text.split()) == 40000


def test_short_or_foreign_transcript_pages_are_ignored() -> None:
    bundle = _bundle(FakeSession(routes()))
    _, info = extras.transcript(bundle, cfg_for(), read_page=_reader({TRANSCRIPT: 300}))
    assert info["status"] == "none"
    bundle.companions = [a for a in bundle.companions if a.role != "transcript"]
    bundle.companions.append(
        sources.Asset(role="transcript", url="https://other.example/transcript", format="page")
    )
    _, info = extras.transcript(
        bundle, cfg_for(), read_page=_reader({"https://other.example/transcript": 50000})
    )
    assert info["status"] == "none"


# ── save ─────────────────────────────────────────────────────────────────────


def _probe(path: str, filename: str) -> dict[str, Any]:
    return {"seconds": 13681.0, "title": "tag title is ignored"}


def test_save_streams_the_episode_into_the_library(
    library_env: SimpleNamespace, tmp_path: Any
) -> None:  # noqa: F811
    env = library_env
    env.cfg.sources = SourcesConfig()
    env.cfg.portal.link_preview.allow_private = True
    env.cfg.browse.server.enabled = False
    http = FakeSession(routes())
    bundle = sources.resolve(EPISODE_URL, env.cfg, session=http)
    steps: list[str] = []
    got, created = save_bundle(
        env.cfg,
        bundle,
        collection="AI",
        session=http,
        read_page=_reader({TRANSCRIPT: 40000}),
        probe=_probe,
        progress=lambda step, info: steps.append(step),
    )
    assert created
    assert got["kind"] == "audio" and got["title"] == TITLE
    assert got["audio_path"].startswith("Pawn/Library/podcasts/") and got["audio_path"].endswith(
        ".mp3"
    )
    assert env.store.read_bytes(got["audio_path"]) == AUDIO
    assert got["url"] == bundle.identity and got["source_url"] == EPISODE_URL
    assert got["site"] == "Lex Fridman Podcast" and got["author"] == "Lex Fridman"
    assert got["collection"] == "AI" and got["audio_seconds"] == 13681.0
    assert got["word_count"] == 40000
    assert got["podcast"]["guid"].endswith("7841")
    assert got["podcast"]["transcript"]["status"] == "found"
    assert len(got["podcast"]["chapters"]) == 4
    assert "downloading" in steps and steps[-1] == "done"
    note = env.store.read(got["note_path"])
    assert "- Show: Lex Fridman Podcast" in note
    assert "<!-- pawn:shownotes -->" in note and "## Show notes" in note
    assert "## Chapters" in note and "- [1:00:17] Leaving OpenAI" in note
    assert "<!-- pawn:transcript -->" in note and f"> Source: {TRANSCRIPT}" in note
    meta, _ = __import__("pawn_core.vault", fromlist=["parse_frontmatter"]).parse_frontmatter(note)
    assert meta["podcast"] == "Lex Fridman Podcast" and meta["feed"] == FEED
    # The text is there for Ask, search and enrich.
    read = library.read_note(env.cfg, got["id"])
    assert read["markdown"].startswith("## Show notes") and "## Transcript" in read["markdown"]
    # Shelves: Podcasts, not Music.
    assert library.list_items(env.cfg, shelf="podcasts")["total"] == 1
    assert library.list_items(env.cfg, shelf="music")["total"] == 0
    # The temporary download is gone.
    assert (
        not any((tmp_path / ".sallm" / "sources" / "tmp").glob("dl-*"))
        if (tmp_path / ".sallm").exists()
        else True
    )


def test_saving_again_does_not_download(library_env: SimpleNamespace) -> None:  # noqa: F811
    env = library_env
    env.cfg.sources = SourcesConfig()
    env.cfg.portal.link_preview.allow_private = True
    env.cfg.browse.server.enabled = False
    http = FakeSession(routes())
    bundle = sources.resolve(EPISODE_URL, env.cfg, session=http)
    first, _ = save_bundle(
        env.cfg, bundle, session=http, read_page=_reader({TRANSCRIPT: 10}), probe=_probe
    )
    downloads = http.calls.count(MP3)
    again, created = save_bundle(
        env.cfg, bundle, session=http, read_page=_reader({TRANSCRIPT: 10}), probe=_probe
    )
    assert not created and again["id"] == first["id"]
    assert http.calls.count(MP3) == downloads
    # A fresh resolve marks it as already saved.
    sources.CACHE._data.clear()
    assert sources.resolve(EPISODE_URL, env.cfg, session=http).meta["saved_item_id"] == first["id"]


def test_download_cap_stops_large_files(library_env: SimpleNamespace) -> None:  # noqa: F811
    env = library_env
    env.cfg.sources = SourcesConfig(max_download_mb=0)
    env.cfg.portal.link_preview.allow_private = True
    http = FakeSession(routes())
    bundle = sources.resolve(EPISODE_URL, env.cfg, session=http)
    env.cfg.sources.max_download_mb = 0
    from pawn_server.core.sources import save as save_mod

    with pytest.raises(SourceError, match="limit"):
        save_mod.fetch.download(
            MP3, env.cfg, dest_dir=save_mod.tmp_dir(env.cfg), max_bytes=1000, session=http
        )
    assert bundle.ready


def test_backup_skips_podcast_audio_unless_asked() -> None:
    from pawn_server.core.backup import sources as bsrc

    cfg = SimpleNamespace(
        backup=BackupConfig(),
        vault=SimpleNamespace(agent_root="Pawn", s3=SimpleNamespace(bucket="v", prefix="")),
        library=SimpleNamespace(dir="{agent_root}/Library"),
    )
    orig = bsrc.s3_client
    bsrc.s3_client = lambda _s: object()  # type: ignore[assignment]
    try:
        vault = bsrc.bucket_sources(cfg)[0]
        assert vault.exclude_prefixes == ("Pawn/Library/podcasts/",)
        cfg.backup.include.podcast_audio = True
        assert bsrc.bucket_sources(cfg)[0].exclude_prefixes == ()
    finally:
        bsrc.s3_client = orig  # type: ignore[assignment]


# ── API ──────────────────────────────────────────────────────────────────────


def test_api_claims_resolve_and_save(
    library_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: F811
    env = library_env
    env.cfg.sources = SourcesConfig()
    env.cfg.portal.link_preview.allow_private = True
    http = FakeSession(routes())
    bundle = sources.resolve(EPISODE_URL, env.cfg, session=http)  # cached for the API
    started: list[dict[str, Any]] = []

    async def fake_job(cfg: Any, **kw: Any) -> Any:
        started.append(kw)
        return SimpleNamespace(
            id="src-1",
            kind="source_save",
            status="queued",
            instruction_text="Save",
            conversation_id="c",
            note_path=None,
            key="k",
            result_text=None,
            error_code=None,
            indexed_at=None,
            agent_run_id=None,
            via="http",
            payload={"url": kw["url"]},
            created_at=None,
            updated_at=None,
        )

    monkeypatch.setattr("pawn_server.core.jobs.create_source_save_job", fake_job)
    with TestClient(api_server.create_app(env.cfg)) as client:
        r = client.get("/v1/portal/sources/claims", params={"url": EPISODE_URL}, headers=AUTH)
        assert r.json() == {"resolver": "podcast"}
        r = client.get(
            "/v1/portal/sources/claims", params={"url": "https://blog.example/x"}, headers=AUTH
        )
        assert r.json() == {"resolver": None}
        r = client.post("/v1/portal/sources/resolve", json={"url": EPISODE_URL}, headers=AUTH)
        assert r.status_code == 200 and r.json()["bundle"]["identity"] == bundle.identity
        r = client.post(
            "/v1/portal/sources/save", json={"url": EPISODE_URL, "collection": "AI"}, headers=AUTH
        )
        assert r.status_code == 202 and r.json()["job"]["id"] == "src-1"
        assert started[0]["collection"] == "AI" and started[0]["title"] == TITLE
        r = client.post(
            "/v1/portal/sources/resolve", json={"url": "https://blog.example/x"}, headers=AUTH
        )
        assert r.status_code == 422


# ── job ──────────────────────────────────────────────────────────────────────


def test_source_job_saves_and_reports(
    library_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: F811
    import sqlalchemy as sa

    from pawn_agent.utils.db import VaultTask, get_vault_task
    from pawn_core.database import Base
    from pawn_server.core.sources import job as source_job

    env = library_env
    engine = sa.create_engine(env.cfg.db_dsn)
    Base.metadata.create_all(engine, tables=[VaultTask.__table__])
    engine.dispose()
    env.cfg.sources = SourcesConfig()
    env.cfg.portal.link_preview.allow_private = True
    env.cfg.browse.server.enabled = False
    http = FakeSession(routes())
    sources.resolve(EPISODE_URL, env.cfg, session=http)  # cached: the job reuses it
    from pawn_server.core.sources import save as save_mod

    orig = save_mod.save_bundle
    monkeypatch.setattr(
        save_mod,
        "save_bundle",
        lambda cfg, bundle, **kw: orig(
            cfg, bundle, session=http, read_page=_reader({TRANSCRIPT: 5000}), probe=_probe, **kw
        ),
    )
    jid = source_job.create_row(env.cfg, url=EPISODE_URL, title=TITLE, collection="AI")
    saved = source_job.run(env.cfg, jid)
    assert saved is not None and saved["collection"] == "AI"
    row = get_vault_task(env.cfg.db_dsn, jid)
    assert row.kind == "source_save" and row.status == "done"
    assert row.result_text.startswith("Saved [[") and row.payload["item_id"] == saved["id"]
    assert "progress" not in row.payload

    # A failure is reported on the job, not raised.
    monkeypatch.setattr(
        save_mod, "save_bundle", lambda *a, **k: (_ for _ in ()).throw(SourceError("boom"))
    )
    jid2 = source_job.create_row(env.cfg, url=EPISODE_URL, title=TITLE)
    assert source_job.run(env.cfg, jid2) is None
    row2 = get_vault_task(env.cfg.db_dsn, jid2)
    assert (
        row2.status == "blocked"
        and row2.error_code == "source_failed"
        and row2.result_text == "boom"
    )
