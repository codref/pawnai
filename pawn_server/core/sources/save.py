"""Store a resolved :class:`Bundle` in its destination (the library for now).

A podcast episode becomes a library ``audio`` item with ``media_meta.podcast``:
the enclosure is streamed to disk (never held in memory), uploaded under
``{library.dir}/podcasts/`` (left out of backups unless
``backup.include.podcast_audio``), and its note gets the show notes, the
chapters and, when one is found, the transcript.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from pawn_server.core.sources import extras, fetch
from pawn_server.core.sources.bundle import Bundle, SourceError

logger = logging.getLogger(__name__)

Progress = Callable[[str, dict[str, Any]], None]

_MIME_EXT = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
}


def tmp_dir(cfg: Any) -> str:
    try:
        root = str(cfg.agent.sallm.state_dir or ".sallm")
    except AttributeError:
        root = ".sallm"
    return str(Path(root) / "sources" / "tmp")


def max_bytes(cfg: Any) -> int:
    mb = int(getattr(getattr(cfg, "sources", None), "max_download_mb", 1024) or 1024)
    return mb * 1024 * 1024


def _filename(dl: fetch.Download, bundle: Bundle) -> str:
    from pawn_server.core.library import AUDIO_TYPES  # noqa: PLC0415

    name = dl.filename
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in AUDIO_TYPES:
        ext = _MIME_EXT.get(dl.mime) or _MIME_EXT.get(
            (bundle.primary.mime if bundle.primary else "") or ""
        )
        if not ext:
            raise SourceError(
                f"the episode file is not audio the library takes ({dl.mime or name})"
            )
        name = f"{name.rsplit('.', 1)[0] if '.' in name else name}.{ext}"
    return name


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text or ""))


def save_bundle(
    cfg: Any,
    bundle: Bundle,
    *,
    collection: str = "",
    tags: Optional[list[str]] = None,
    origin: Optional[dict[str, Any]] = None,
    progress: Optional[Progress] = None,
    store: Any = None,
    session: Any = None,
    read_page: Optional[Callable[..., dict[str, Any]]] = None,
    probe: Optional[Callable[[str, str], dict[str, Any]]] = None,
) -> tuple[dict[str, Any], bool]:
    """Save ``bundle``; returns ``(library item, created)``. An identity the
    library already has is returned without downloading anything."""
    from pawn_server.core import library  # noqa: PLC0415

    def step(name: str, **info: Any) -> None:
        if progress:
            progress(name, info)

    if bundle.unavailable:
        raise SourceError(bundle.unavailable)
    if bundle.candidates and bundle.primary is None:
        raise SourceError("pick an episode first (the link matched more than one)")
    if bundle.primary is None or "library_audio" not in bundle.destinations:
        raise SourceError("nothing to save for this link")
    existing = library.find_exact_url(cfg, bundle.identity)
    if existing is not None:
        return existing, False

    step("downloading", done=0, total=bundle.primary.size)
    dl = fetch.download(
        bundle.primary.url,
        cfg,
        dest_dir=tmp_dir(cfg),
        max_bytes=max_bytes(cfg),
        progress=lambda done, total: step("downloading", done=done, total=total),
        session=session,
    )
    try:
        filename = _filename(dl, bundle)
        step("extras")
        chapters = extras.chapters(bundle, cfg, session=session)
        text, tinfo = extras.transcript(bundle, cfg, read_page=read_page, session=session)
        meta = bundle.meta
        notes = bundle.companion("notes")
        sections: dict[str, str] = {}
        if notes and notes.text.strip():
            sections["shownotes"] = "## Show notes\n\n" + notes.text.strip()
        if chapters:
            sections["chapters"] = "## Chapters\n\n" + extras.chapters_markdown(chapters)
        if text:
            src = tinfo.get("source") or ""
            sections["transcript"] = (
                "## Transcript\n\n" + (f"> Source: {src}\n\n" if src else "") + text
            )[: library.MAX_ARTICLE_CHARS]
        podcast = {
            "show": meta.get("show") or "",
            "publisher": meta.get("publisher") or "",
            "feed_url": meta.get("feed_url") or "",
            "guid": meta.get("guid") or "",
            "page": bundle.canonical_url or "",
            "episode_no": meta.get("episode_no"),
            "chapters": chapters,
            "alternatives": bundle.alternatives,
            "transcript": tinfo,
            "enclosure": bundle.primary.url,
        }
        cover = bundle.companion("cover")
        auto_enrich = bool(getattr(cfg.library, "auto_enrich", True))
        has_text = bool(sections.get("shownotes") or sections.get("transcript"))
        step("storing", bytes=dl.size)
        kwargs: dict[str, Any] = {}
        if probe is not None:
            kwargs["probe"] = probe
        item, created = library.add_audio_file(
            cfg,
            dl.path,
            filename,
            url=bundle.identity,
            digest=dl.sha256,
            title=bundle.title,
            collection=collection,
            tags=tags or [],
            folder="podcasts",
            fields={
                "source_url": bundle.source_url or bundle.canonical_url,
                "site": meta.get("show") or None,
                "author": meta.get("publisher") or None,
                "published": (meta.get("published") or "")[:25] or None,
                "image": cover.url if cover else None,
                "origin": {"source": bundle.resolver, "url": bundle.source_url, **(origin or {})},
                "enrich_status": "pending" if has_text else "done",
                "word_count": _word_count(text),
            },
            media_meta={"podcast": podcast, "seconds": meta.get("duration_s")},
            sections=sections,
            log=f"[source] {meta.get('show') or 'podcast'} · {dl.size >> 20} MB"
            + (" · transcript" if text else ""),
            store=store,
            **kwargs,
        )
    finally:
        try:
            os.unlink(dl.path)
        except OSError:
            pass
    if created and cover and cover.url:
        try:  # the show's artwork; an episode without it is still saved
            jpeg = library.fetch_art(cfg, cover.url)
            if jpeg:
                item = library.set_cover(cfg, item["id"], jpeg, store=store)
        except Exception as exc:  # noqa: BLE001
            logger.info("source: no artwork for %s: %s", item["id"], exc)
    if created and auto_enrich and item.get("enrich_status") == "pending":
        step("enriching")
        try:
            item = library.enrich(cfg, item["id"], store=store)
        except Exception as exc:  # noqa: BLE001 — the episode is saved; tags can wait
            logger.warning("sources: enrich %s failed: %s", item["id"], exc)
    step("done", item_id=item["id"])
    return item, created
