"""Podcast companions fetched at save time: transcripts and chapter files.

Transcripts, first hit wins: a ``<podcast:transcript>`` file (VTT, SRT,
Podcasting 2.0 JSON, HTML, text), then a transcript page linked from the show
notes, read with the reader and kept only when it is on the show's own site
and long enough to be the real thing.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from pawn_server.core.sources import feeds, fetch
from pawn_server.core.sources.bundle import Asset, Bundle, SourceError

logger = logging.getLogger(__name__)

#: A transcript page shorter than this is a teaser or a nav page, not the text.
MIN_WORDS_LONG = 2000  # episodes of an hour or more
MIN_WORDS_SHORT = 400
PARAGRAPH_S = 60.0


def stamp(seconds: float) -> str:
    s = int(seconds)
    return (
        f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"
        if s >= 3600
        else f"{s // 60:d}:{s % 60:02d}"
    )


def _cue_time(text: str) -> Optional[float]:
    return feeds.parse_timestamp(text.strip().replace(",", "."))


def parse_cues(text: str) -> list[dict[str, Any]]:
    """VTT or SRT → ``[{start_s, speaker, text}]``."""
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        timing = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing is None:
            continue
        start = _cue_time(lines[timing].split("-->")[0])
        body = " ".join(lines[timing + 1 :])
        speaker = ""
        voice = re.match(r"<v\s+([^>]+)>", body)
        if voice:
            speaker = voice.group(1).strip()
        body = re.sub(r"<[^>]+>", "", body).strip()
        if not speaker:
            named = re.match(r"^([A-Z][\w .'-]{0,40}):\s+", body)
            if named:
                speaker, body = named.group(1), body[named.end() :]
        if start is not None and body:
            cues.append({"start_s": start, "speaker": speaker, "text": body})
    return cues


def parse_json_transcript(raw: str) -> list[dict[str, Any]]:
    data = json.loads(raw)
    segs = data.get("segments") if isinstance(data, dict) else data
    out = []
    for s in segs or []:
        body = str(s.get("body") or s.get("text") or "").strip()
        start = s.get("startTime", s.get("start"))
        if body:
            out.append(
                {
                    "start_s": float(start or 0),
                    "speaker": str(s.get("speaker") or ""),
                    "text": body,
                }
            )
    return out


def cues_to_markdown(cues: list[dict[str, Any]]) -> str:
    """Cues grouped into paragraphs (a new one per speaker or minute)."""
    paras: list[str] = []
    cur: list[str] = []
    cur_start = 0.0
    cur_speaker = None
    for c in cues:
        new_speaker = c["speaker"] and c["speaker"] != cur_speaker
        if cur and (new_speaker or c["start_s"] - cur_start >= PARAGRAPH_S):
            paras.append(_para(cur_start, cur_speaker, cur))
            cur = []
        if not cur:
            cur_start = c["start_s"]
            if c["speaker"]:
                cur_speaker = c["speaker"]
        cur.append(c["text"])
    if cur:
        paras.append(_para(cur_start, cur_speaker, cur))
    return "\n\n".join(paras)


def _para(start: float, speaker: Optional[str], texts: list[str]) -> str:
    who = f"**{speaker}:** " if speaker else ""
    return f"[{stamp(start)}] {who}" + " ".join(texts)


def _site(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def transcript(
    bundle: Bundle,
    cfg: Any,
    *,
    read_page: Optional[Callable[..., dict[str, Any]]] = None,
    session: Any = None,
) -> tuple[str, dict[str, Any]]:
    """``(markdown, info)`` of the first usable transcript; ``("", {status: none})``."""
    duration = float(bundle.meta.get("duration_s") or 0)
    sites = {
        _site(u)
        for u in (
            bundle.canonical_url,
            bundle.meta.get("show_page") or "",
            bundle.meta.get("feed_url") or "",
        )
        if u
    }
    tried: list[str] = []
    for asset in [a for a in bundle.companions if a.role == "transcript"]:
        tried.append(asset.url)
        try:
            if asset.format == "page":
                text, words = _page(asset, cfg, read_page)
                need = MIN_WORDS_LONG if duration >= 3600 else MIN_WORDS_SHORT
                if _site(asset.url) not in sites:
                    logger.info("sources: transcript %s is on another site", asset.url)
                    continue
                if words < need:
                    logger.info("sources: transcript %s too short (%d words)", asset.url, words)
                    continue
            else:
                text = _file(asset, cfg, read_page, session)
            if text.strip():
                return text.strip(), {
                    "status": "found",
                    "source": asset.url,
                    "format": asset.format,
                }
        except Exception as exc:  # noqa: BLE001 — try the next one
            logger.info("sources: transcript %s failed: %s", asset.url, exc)
    return "", {"status": "none", "tried": tried}


def _page(
    asset: Asset, cfg: Any, read_page: Optional[Callable[..., dict[str, Any]]]
) -> tuple[str, int]:
    from pawn_server.core import link_preview as lp  # noqa: PLC0415

    got = (read_page or lp.read_page)(asset.url, cfg=cfg)
    text = str(got.get("markdown") or got.get("text") or "")
    words = int(got.get("word_count") or len(re.findall(r"\w+", text)))
    return text, words


def _file(
    asset: Asset,
    cfg: Any,
    read_page: Optional[Callable[..., dict[str, Any]]],
    session: Any,
) -> str:
    if asset.format == "html":
        return _page(asset, cfg, read_page)[0]
    resp = fetch.get(asset.url, cfg, session=session)
    if resp.status >= 400:
        raise SourceError(f"transcript answered HTTP {resp.status}")
    raw = resp.text
    if asset.format in ("vtt", "srt") or "-->" in raw[:2000]:
        return cues_to_markdown(parse_cues(raw))
    if asset.format == "json":
        return cues_to_markdown(parse_json_transcript(raw))
    return raw


def chapters(bundle: Bundle, cfg: Any, *, session: Any = None) -> list[dict[str, Any]]:
    """Chapters from the bundle, else from a ``<podcast:chapters>`` JSON file."""
    found = list(bundle.meta.get("chapters") or [])
    if found:
        return found
    asset = bundle.companion("chapters")
    if asset is None or not asset.url:
        return []
    try:
        resp = fetch.get(asset.url, cfg, accept="application/json", session=session)
        data = resp.json() if resp.status < 400 else {}
    except (SourceError, ValueError) as exc:
        logger.info("sources: chapters %s failed: %s", asset.url, exc)
        return []
    out = []
    for c in (data or {}).get("chapters") or []:
        if c.get("title") and c.get("startTime") is not None and c.get("toc", True) is not False:
            out.append({"start_s": float(c["startTime"]), "title": str(c["title"])[:200]})
    return out


def chapters_markdown(items: list[dict[str, Any]]) -> str:
    return "\n".join(f"- [{stamp(c['start_s'])}] {c['title']}" for c in items)
