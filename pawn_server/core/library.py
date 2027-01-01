"""The library: saved web articles (docs/LIBRARY.md).

Each saved article is one vault note under ``library.dir`` (default
``Pawn/Library/{YYYY}/{date} {title}.md``) so file search, the knowledge index
and Obsidian all see it. The note body has parts Pawn manages, between
``<!-- pawn:NAME -->`` markers (summary, listen, article), and a ``## Notes``
section that belongs to the user and is never rewritten. ``library_items`` is
the index the Library console queries: URL dedupe, read state, tags,
collections, enrich/narration state and link checks.

Every write here keeps the row and the note's frontmatter in step.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from pawn_agent.utils.db import LibraryCollection, LibraryItem, _get_session
from pawn_core.vault import VaultNotFound, dump_frontmatter, normalize_vault_key, parse_frontmatter

logger = logging.getLogger(__name__)

STATUSES = ("unread", "read", "archived")
SECTIONS = ("summary", "listen", "article", "shownotes", "transcript", "contents", "marks")
SHELVES = (
    "all",
    "intake",
    "untagged",
    "duplicates",
    "dead",
    "stale",
    "listen",
    "music",
    "podcasts",
    "books",
    "archived",
)
KINDS = ("article", "audio", "book")
#: Audio uploads the library takes (file extension → MIME type).
AUDIO_TYPES = {
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "aac": "audio/aac",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "webm": "audio/webm",
}
#: Fields a bulk operation can change, snapshotted for its undo.
_UNDO_FIELDS = ("status", "tags", "collection", "position", "triaged_at", "read_at", "auto_tags")
UNDO_TTL_S = 900.0
MAX_ARTICLE_CHARS = 400_000
_TAG_RE = re.compile(r"[^a-z0-9/_-]+")


class LibraryError(Exception):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── paths and note layout ────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _agent_root(cfg: Any) -> str:
    root = getattr(getattr(cfg, "vault", None), "agent_root", None) or "Pawn"
    return str(root).strip().strip("/") or "Pawn"


def library_dir(cfg: Any) -> str:
    raw = str(getattr(getattr(cfg, "library", None), "dir", "") or "{agent_root}/Library")
    return normalize_vault_key(raw.replace("{agent_root}", _agent_root(cfg))).rstrip("/")


def audio_key(cfg: Any, item_id: str) -> str:
    return f"{library_dir(cfg)}/audio/{item_id}.mp3"


def media_key(cfg: Any, item_id: str, ext: str) -> str:
    """Vault key of an uploaded audio file (``{dir}/media/{id}.{ext}``)."""
    return f"{library_dir(cfg)}/media/{item_id}.{ext.lower().lstrip('.')}"


def audio_mime(key: str) -> str:
    ext = key.rsplit(".", 1)[-1].lower() if "." in key else ""
    return AUDIO_TYPES.get(ext, "audio/mpeg")


def _store(cfg: Any) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def safe_title(title: str, limit: int = 80) -> str:
    text = re.sub(r"[\\/:*?\"<>|#^\[\]]+", " ", title or "")
    text = " ".join(text.split())[:limit].strip(" .")
    return text or "Untitled"


def _note_key(cfg: Any, title: str, when: datetime, store: Any) -> str:
    base = f"{library_dir(cfg)}/{when:%Y}/{when:%Y-%m-%d} {safe_title(title)}"
    key = f"{base}.md"
    n = 2
    while store.exists(key):
        key = f"{base} ({n}).md"
        n += 1
    return key


def normalize_tag(tag: str) -> str:
    text = str(tag or "").strip().lstrip("#").lower().replace(" ", "-")
    return _TAG_RE.sub("", text).strip("-/")[:48]


def normalize_tags(tags: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for t in tags or []:
        n = normalize_tag(str(t))
        if n and n not in out:
            out.append(n)
    return out


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the two texts' word sets (0..1)."""
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def content_hash(markdown: str) -> str:
    words = re.findall(r"\w+", (markdown or "").lower())
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()[:32]


def _marker(name: str) -> tuple[str, str]:
    return f"<!-- pawn:{name} -->", f"<!-- /pawn:{name} -->"


def get_section(body: str, name: str) -> str:
    start, end = _marker(name)
    i = body.find(start)
    j = body.find(end, i + len(start)) if i >= 0 else -1
    if i < 0 or j < 0:
        return ""
    return body[i + len(start) : j].strip("\n")


def set_section(body: str, name: str, content: str) -> str:
    """Replace the managed section ``name`` (or add it in its place)."""
    start, end = _marker(name)
    block = f"{start}\n{content.strip()}\n{end}" if content.strip() else f"{start}\n{end}"
    i = body.find(start)
    j = body.find(end, i + len(start)) if i >= 0 else -1
    if i >= 0 and j >= 0:
        return body[:i] + block + body[j + len(end) :]
    # New section: summary goes before ## Notes, listen and article after it.
    if name == "summary":
        notes = body.find("\n## Notes")
        if notes >= 0:
            return body[:notes].rstrip() + "\n\n" + block + "\n" + body[notes:]
    return body.rstrip() + "\n\n" + block + "\n"


def _source_line(item: LibraryItem) -> str:
    bits = [f"[{item.site or 'source'}]({item.url})"]
    if item.author:
        bits.append(item.author)
    if item.published:
        bits.append(item.published[:10])
    return "> Source: " + " · ".join(bits)


def _audio_header(item: LibraryItem) -> str:
    """Heading and track facts at the top of an audio item's note."""
    meta = item.media_meta or {}
    lines = [f"# {item.title}", ""]
    pod = meta.get("podcast") or {}
    if pod:
        if pod.get("show"):
            lines.append(f"- Show: {pod['show']}")
        if item.published:
            lines.append(f"- Published: {item.published[:10]}")
        if pod.get("page"):
            lines.append(f"- Episode page: {pod['page']}")
        if pod.get("feed_url"):
            lines.append(f"- Feed: {pod['feed_url']}")
        for alt in pod.get("alternatives") or []:
            lines.append(f"- Also on: {alt}")
    else:
        for label, key in (("Artist", "artist"), ("Album", "album"), ("Track", "track")):
            if meta.get(key):
                lines.append(f"- {label}: {meta[key]}")
    if item.audio_path:
        lines.append(f"- File: `{item.audio_path}`")
    return "\n".join(lines)


def render_new_note(item: LibraryItem, article_md: str) -> str:
    if item.kind == "audio":
        body = _audio_header(item) + "\n\n## Notes\n\n\n"
        return dump_frontmatter(_frontmatter(item), body)
    if item.kind == "book":
        from pawn_server.core import books  # noqa: PLC0415

        # A card, never the text (docs/LIBRARY.md#books). The user's marks come
        # before the contents: they are what the note is for.
        managed = "\n\n".join("\n".join(_marker(s)) for s in ("summary", "marks", "contents"))
        body = f"{books.header(item)}\n\n{managed}\n\n## Notes\n\n\n"
        return dump_frontmatter(_frontmatter(item), body)
    body = (
        f"# {item.title or item.url}\n\n"
        + f"{_marker('summary')[0]}\n{_marker('summary')[1]}\n\n"
        + "## Notes\n\n\n"
        + f"{_marker('listen')[0]}\n{_marker('listen')[1]}\n\n"
        + f"{_marker('article')[0]}\n## Article\n\n{_source_line(item)}\n\n"
        + f"{article_md.strip()}\n{_marker('article')[1]}\n"
    )
    return dump_frontmatter(_frontmatter(item), body)


def _frontmatter(item: LibraryItem, base: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    meta = dict(base or {})
    meta.update(
        {
            "pawn": "library",
            "library_id": item.id,
            "url": item.url,
            "title": item.title,
            "site": item.site or "",
            "author": item.author or "",
            "published": item.published or "",
            "saved": (item.saved_at or _now()).strftime("%Y-%m-%d"),
            "status": item.status,
            "tags": list(item.tags or []),
        }
    )
    if item.kind == "book":
        meta["kind"] = "book"
        meta["format"] = ((item.media_meta or {}).get("book") or {}).get("format") or ""
    if item.kind == "audio":
        meta["kind"] = "audio"
        pod = (item.media_meta or {}).get("podcast") or {}
        if pod:
            meta["podcast"] = pod.get("show") or ""
            meta["feed"] = pod.get("feed_url") or ""
            meta["guid"] = pod.get("guid") or ""
        for key in ("artist", "album"):
            value = (item.media_meta or {}).get(key)
            if value:
                meta[key] = value
    for key, value in (
        ("collection", item.collection),
        ("summary", item.summary),
        ("audio", item.audio_path),
        ("lang", item.lang),
    ):
        if value:
            meta[key] = value
        else:
            meta.pop(key, None)
    return meta


def _summary_block(item: LibraryItem) -> str:
    if not item.summary and not item.key_points:
        return ""
    lines = ["## Summary", "", item.summary or ""]
    if item.why:
        lines += ["", f"**Why it matters:** {item.why}"]
    if item.key_points:
        lines += ["", "### Key points", ""] + [f"- {p}" for p in item.key_points]
    return "\n".join(lines)


def write_note(
    cfg: Any,
    item: LibraryItem,
    *,
    store: Any = None,
    article_md: Optional[str] = None,
    listen: Optional[str] = None,
    sections: Optional[dict[str, str]] = None,
) -> None:
    """Bring the note in line with the row (frontmatter + managed sections;
    ``sections`` sets others by name, e.g. a podcast's ``shownotes`` and
    ``transcript``, placed after ``## Notes``)."""
    store = store or _store(cfg)
    try:
        text = store.read(item.note_path)
    except VaultNotFound:
        text = render_new_note(item, article_md or "")
        article_md = None
    meta, body = parse_frontmatter(text)
    body = set_section(body, "summary", _summary_block(item))
    if article_md is not None:
        body = set_section(
            body, "article", f"## Article\n\n{_source_line(item)}\n\n{article_md.strip()}"
        )
    if listen is not None:
        body = set_section(
            body, "listen", f"## Listen\n\n{listen.strip()}" if listen.strip() else ""
        )
    for name, content in (sections or {}).items():
        body = set_section(body, name, content)
    store.write(item.note_path, dump_frontmatter(_frontmatter(item, meta), body))
    _after_write(cfg, [item.note_path])


def _after_write(cfg: Any, keys: list[str]) -> None:
    try:
        from pawn_server.core import file_index  # noqa: PLC0415

        file_index.schedule_index(cfg, keys)
    except Exception as exc:  # noqa: BLE001 — search catches up on reconcile
        logger.debug("library: index of %s skipped: %s", keys, exc)
    try:
        from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

        publish_vault_event(keys, source="library")
    except Exception as exc:  # noqa: BLE001
        logger.debug("library: vault event skipped: %s", exc)


# ── views ────────────────────────────────────────────────────────────────────


def item_view(row: LibraryItem) -> dict[str, Any]:
    def iso(v: Optional[datetime]) -> Optional[str]:
        return v.isoformat() + "Z" if v else None

    minutes = max(1, round(row.word_count / 230)) if row.word_count else 0
    return {
        "id": row.id,
        "url": row.url,
        "source_url": row.source_url or row.url,
        "title": row.title,
        "site": row.site or "",
        "author": row.author or "",
        "published": row.published or "",
        "lang": row.lang or "",
        "image": row.image or "",
        "note_path": row.note_path,
        "status": row.status,
        "collection": row.collection or "",
        "position": row.position,
        "tags": list(row.tags or []),
        "auto_tags": list(row.auto_tags or []),
        "summary": row.summary or "",
        "key_points": list(row.key_points or []),
        "entities": list(row.entities or []),
        "why": row.why or "",
        "relevance": row.relevance,
        "word_count": row.word_count,
        "reading_minutes": minutes,
        "enrich_status": row.enrich_status,
        "enrich_log": list(row.enrich_log or [])[-20:],
        "narration_status": row.narration_status,
        "audio_path": row.audio_path or "",
        "audio_seconds": row.audio_seconds,
        "kind": row.kind or "article",
        "artist": str((row.media_meta or {}).get("artist") or ""),
        "album": str((row.media_meta or {}).get("album") or ""),
        "track": (row.media_meta or {}).get("track"),
        "podcast": (row.media_meta or {}).get("podcast") or None,
        "book": {
            k: v
            for k, v in ((row.media_meta or {}).get("book") or {}).items()
            if k in ("format", "pages", "parts", "held", "file", "bytes")
        }
        or None,
        "cover": bool((row.media_meta or {}).get("cover")),
        "play_position_s": row.play_position_s,
        "played_at": iso(row.played_at),
        "check_status": row.check_status or "",
        "checked_at": iso(row.checked_at),
        "origin": row.origin or {},
        "saved_at": iso(row.saved_at),
        "updated_at": iso(row.updated_at),
        "read_at": iso(row.read_at),
        "triaged_at": iso(row.triaged_at),
    }


def _log(row: LibraryItem, line: str) -> None:
    log = list(row.enrich_log or [])
    log.append(f"{_now():%H:%M} {line}")
    row.enrich_log = log[-40:]


def _get(db: Any, item_id: str) -> LibraryItem:
    row = db.get(LibraryItem, item_id)
    if row is None:
        raise LibraryError(f"no library item {item_id}", status_code=404)
    return row


def find_by_url(dsn: str, url: str) -> Optional[dict[str, Any]]:
    """The saved item for ``url`` (canonical, or an alias left by a merge)."""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    canon = canonical_url(url)
    with _get_session(dsn) as db:
        row = db.query(LibraryItem).filter(LibraryItem.url == canon).one_or_none()
        if row is None:
            row = db.query(LibraryItem).filter(LibraryItem.source_url == url).first()
        if row is None:
            for cand in db.query(LibraryItem).all():
                if canon in ((cand.origin or {}).get("aliases") or []):
                    row = cand
                    break
        return item_view(row) if row else None


def get_item(dsn: str, item_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        return item_view(_get(db, item_id))


def read_note(cfg: Any, item_id: str, *, store: Any = None) -> dict[str, Any]:
    """The item plus its note: article Markdown, user notes, narration text."""
    view = get_item(cfg.db_dsn, item_id)
    store = store or _store(cfg)
    try:
        text = store.read(view["note_path"])
    except VaultNotFound:
        text = ""
    _, body = parse_frontmatter(text)
    article = get_section(body, "article")
    article = re.sub(r"^## Article\s*\n+(> Source:[^\n]*\n+)?", "", article.lstrip())
    notes = ""
    m = re.search(r"^## Notes\s*\n(.*?)(?=^<!-- pawn:|\Z)", body, re.S | re.M)
    if m:
        notes = m.group(1).strip()
    listen = re.sub(r"^## Listen\s*\n+", "", get_section(body, "listen").lstrip())
    if not article.strip() and view.get("kind") == "audio":
        # A podcast's text: show notes, then the transcript.
        article = "\n\n".join(
            t for t in (get_section(body, "shownotes"), get_section(body, "transcript")) if t
        )
    return {**view, "markdown": article.strip(), "notes": notes, "narration": listen.strip()}


# ── save ─────────────────────────────────────────────────────────────────────


def save(
    cfg: Any,
    read: dict[str, Any],
    *,
    origin: Optional[dict[str, Any]] = None,
    selection: str = "",
    store: Any = None,
) -> tuple[dict[str, Any], bool]:
    """Save (or refresh) the article from a reader result. Returns
    ``(item, created)``. A re-save refreshes the article and page metadata
    and keeps tags, status, collection and the user's notes."""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    url = str(read.get("url") or "").strip()
    if not url:
        raise LibraryError("nothing to save: the page has no URL")
    canon = str(read.get("canonical") or "") or canonical_url(url)
    markdown = str(read.get("markdown") or read.get("text") or "")[:MAX_ARTICLE_CHARS]
    store = store or _store(cfg)
    now = _now()
    with _get_session(cfg.db_dsn) as db:
        row = db.query(LibraryItem).filter(LibraryItem.url == canon).one_or_none()
        created = row is None
        if row is None:
            title = str(read.get("title") or "") or canon
            row = LibraryItem(
                id=uuid.uuid4().hex[:12],
                url=canon,
                title=title,
                note_path=_note_key(cfg, title, now, store),
                status="unread",
                tags=[],
                saved_at=now,
                origin=dict(origin or {}),
                enrich_status="pending",
                narration_status="none",
                position=0.0,
                word_count=0,
            )
            db.add(row)
        row.source_url = url
        row.title = str(read.get("title") or row.title or canon)
        for attr, key in (
            ("site", "site"),
            ("author", "byline"),
            ("published", "published"),
            ("lang", "lang"),
            ("image", "image"),
        ):
            value = str(read.get(key) or "")
            if value:
                setattr(row, attr, value[:500])
        row.word_count = int(read.get("word_count") or len(re.findall(r"\w+", markdown)))
        new_hash = content_hash(markdown)
        changed = row.content_hash != new_hash
        row.content_hash = new_hash
        row.updated_at = now
        if not created and changed:
            _log(row, "[read] article refreshed")
        elif created:
            _log(row, f"[save] {row.word_count} words from {row.site or 'the page'}")
        db.flush()
        item = row
        write_note(cfg, item, store=store, article_md=markdown)
        if selection.strip():
            _append_notes(store, item.note_path, selection)
        view = item_view(item)
    return view, created


def _append_notes(store: Any, key: str, selection: str) -> None:
    text = store.read(key)
    quote = "\n".join(f"> {line}" for line in selection.strip().splitlines())
    stamp = f"*{_now():%Y-%m-%d} highlight*"
    m = re.search(r"^## Notes\s*\n", text, re.M)
    if not m:
        text = text.rstrip() + f"\n\n## Notes\n\n{quote}\n{stamp}\n"
    else:
        nxt = text.find("<!-- pawn:", m.end())
        insert_at = nxt if nxt >= 0 else len(text)
        head = text[:insert_at].rstrip()
        text = f"{head}\n\n{quote}\n{stamp}\n\n" + text[insert_at:]
    store.write(key, text)


# ── listing, shelves, counts ─────────────────────────────────────────────────


def _duplicate_ids(rows: list[LibraryItem]) -> dict[str, str]:
    """``{item_id: group_key}`` for items that look like the same article."""
    groups: dict[str, list[str]] = {}
    for r in rows:
        if r.kind == "book":
            continue  # the same file is the same book already
        keys = []
        if r.content_hash:
            keys.append("h:" + r.content_hash)
        title = re.sub(r"\W+", " ", (r.title or "").lower()).strip()
        if len(title) >= 12:
            keys.append("t:" + title)
        base = re.sub(r"\?.*$", "", r.url)
        keys.append("u:" + base)
        for k in keys:
            groups.setdefault(k, []).append(r.id)
    out: dict[str, str] = {}
    for k, ids in groups.items():
        if len(set(ids)) > 1:
            for i in ids:
                out.setdefault(i, k)
    return out


def _is_podcast(r: LibraryItem) -> bool:
    return r.kind == "audio" and bool((r.media_meta or {}).get("podcast"))


def _in_shelf(r: LibraryItem, shelf: str, dupes: dict[str, str], stale_before: datetime) -> bool:
    if shelf in ("", "all"):
        return r.status != "archived"
    if shelf == "intake":
        return r.status == "unread" and r.triaged_at is None
    if shelf == "untagged":
        return r.status != "archived" and (not r.tags or r.enrich_status == "failed")
    if shelf == "duplicates":
        return r.id in dupes
    if shelf == "dead":
        return r.check_status in ("dead", "moved", "changed")
    if shelf == "stale":
        return r.status == "unread" and bool(r.saved_at and r.saved_at < stale_before)
    if shelf == "listen":
        return r.status != "archived" and bool(r.audio_path) and r.kind != "audio"
    if shelf == "music":
        return r.status != "archived" and r.kind == "audio" and not _is_podcast(r)
    if shelf == "podcasts":
        return r.status != "archived" and _is_podcast(r)
    if shelf == "books":
        return r.status != "archived" and r.kind == "book"
    if shelf == "archived":
        return r.status == "archived"
    return True


def parse_query(q: str) -> dict[str, Any]:
    """The console's command bar: ``tag:x site:y status:unread before:2026-11
    after:… col:… lang:…`` plus free words (title/summary/site match)."""
    out: dict[str, Any] = {"words": [], "tags": []}
    for tok in re.findall(r'\S+:"[^"]*"|\S+', q or ""):
        key, sep, val = tok.partition(":")
        val = val.strip('"')
        if sep and key in (
            "tag",
            "site",
            "status",
            "before",
            "after",
            "col",
            "lang",
            "is",
            "kind",
        ):
            if key == "tag":
                out["tags"].append(normalize_tag(val))
            else:
                out[key] = val
        else:
            out["words"].append(tok.lower())
    return out


def _matches(r: LibraryItem, f: dict[str, Any]) -> bool:
    tags = set(r.tags or [])
    if any(t not in tags for t in f["tags"]):
        return False
    if f.get("site") and f["site"].lower() not in (r.site or "").lower() + " " + r.url.lower():
        return False
    if f.get("status") and r.status != f["status"]:
        return False
    if f.get("col") and (r.collection or "") != f["col"]:
        return False
    if f.get("lang") and (r.lang or "") != f["lang"]:
        return False
    if f.get("is") == "audio" and not r.audio_path:
        return False
    if f.get("kind") and (r.kind or "article") != f["kind"]:
        return False
    saved = (r.saved_at or _now()).strftime("%Y-%m-%d")
    if f.get("before") and saved >= f["before"]:
        return False
    if f.get("after") and saved < f["after"]:
        return False
    if f["words"]:
        hay = " ".join(
            [
                r.title or "",
                r.site or "",
                r.summary or "",
                r.author or "",
                r.collection or "",
                str((r.media_meta or {}).get("artist") or ""),
                str((r.media_meta or {}).get("album") or ""),
                str((r.media_meta or {}).get("filename") or ""),
                " ".join(tags),
            ]
        ).lower()
        if any(w not in hay for w in f["words"]):
            return False
    return True


_SORTS: dict[str, Callable[[LibraryItem], Any]] = {
    "saved": lambda r: r.saved_at or datetime.min,
    "title": lambda r: (r.title or "").lower(),
    "site": lambda r: (r.site or "").lower(),
    "read": lambda r: r.read_at or datetime.min,
    "words": lambda r: r.word_count,
    "relevance": lambda r: r.relevance if r.relevance is not None else -1.0,
    "position": lambda r: r.position,
    "status": lambda r: STATUSES.index(r.status) if r.status in STATUSES else 9,
}


def list_items(
    cfg: Any,
    *,
    q: str = "",
    shelf: str = "all",
    tag: str = "",
    collection: str = "",
    sort: str = "saved",
    desc: bool = True,
    limit: int = 500,
    offset: int = 0,
) -> dict[str, Any]:
    stale_before = _now() - timedelta(days=int(getattr(cfg.library, "stale_days", 30) or 30))
    f = parse_query(q)
    if tag:
        f["tags"].append(normalize_tag(tag))
    if collection:
        f["col"] = collection
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).all()
        dupes = _duplicate_ids(rows)
        hits = [
            r
            for r in rows
            if _in_shelf(r, shelf if not collection else "all", dupes, stale_before)
            and _matches(r, f)
        ]
        key = _SORTS.get(sort, _SORTS["saved"])
        if collection and sort in ("saved", "position"):
            hits.sort(key=lambda r: (r.position, r.saved_at or datetime.min))
        else:
            hits.sort(key=key, reverse=desc)
        page = hits[offset : offset + limit]
        items = [item_view(r) for r in page]
        for it in items:
            it["duplicate_of"] = dupes.get(it["id"], "")
        return {"items": items, "total": len(hits)}


def counts(cfg: Any) -> dict[str, Any]:
    stale_before = _now() - timedelta(days=int(getattr(cfg.library, "stale_days", 30) or 30))
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).all()
        dupes = _duplicate_ids(rows)
        shelves = {s: sum(1 for r in rows if _in_shelf(r, s, dupes, stale_before)) for s in SHELVES}
        tags: Counter[str] = Counter()
        cols: Counter[str] = Counter()
        for r in rows:
            if r.status == "archived":
                continue
            tags.update(r.tags or [])
            if r.collection:
                cols[r.collection] += 1
        listen_seconds = sum(
            float(r.audio_seconds or 0) for r in rows if r.audio_path and r.status == "unread"
        )
        collections = [
            {
                "name": c.name,
                "position": c.position,
                "color": c.color or "",
                "count": cols.get(c.name, 0),
            }
            for c in db.query(LibraryCollection).order_by(LibraryCollection.position).all()
        ]
        known = {c["name"] for c in collections}
        for name, n in cols.items():
            if name not in known:
                collections.append({"name": name, "position": 1e9, "color": "", "count": n})
        return {
            "shelves": shelves,
            "unread": sum(1 for r in rows if r.status == "unread"),
            "tags": [{"tag": t, "count": n} for t, n in tags.most_common()],
            "collections": collections,
            "listen_minutes": round(listen_seconds / 60),
        }


# ── edits ────────────────────────────────────────────────────────────────────


def _apply(row: LibraryItem, op: str, args: dict[str, Any]) -> None:
    now = _now()
    if op == "status":
        status = str(args.get("status") or "")
        if status not in STATUSES:
            raise LibraryError(f"status must be one of {', '.join(STATUSES)}")
        row.status = status
        if status == "read" and row.read_at is None:
            row.read_at = now
        if status == "unread":
            row.read_at = None
    elif op == "tag_add":
        row.tags = normalize_tags(list(row.tags or []) + list(args.get("tags") or []))
    elif op == "tag_remove":
        drop = set(normalize_tags(args.get("tags") or []))
        row.tags = [t for t in (row.tags or []) if t not in drop]
        if drop & set(row.auto_tags or []):
            row.auto_tags = [t for t in (row.auto_tags or []) if t not in drop]
    elif op == "tags":
        row.tags = normalize_tags(args.get("tags") or [])
    elif op == "collection":
        name = str(args.get("collection") or "").strip()[:80]
        row.collection = name or None
        if "position" in args:
            row.position = float(args["position"])
    elif op == "position":
        row.position = float(args.get("position") or 0)
    elif op == "title":
        title = " ".join(str(args.get("title") or "").split())[:300]
        if title:
            row.title = title
    elif op == "accept_tags":
        row.auto_tags = []
    else:
        raise LibraryError(f"unknown operation {op!r}")
    if op != "position":
        row.triaged_at = row.triaged_at or now
    row.updated_at = now


_UNDO: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_UNDO_LOCK = threading.Lock()


def _snapshot(row: LibraryItem) -> dict[str, Any]:
    snap = {"id": row.id}
    for f in _UNDO_FIELDS:
        value = getattr(row, f)
        snap[f] = list(value) if isinstance(value, list) else value
    return snap


def _keep_undo(snaps: list[dict[str, Any]]) -> str:
    token = uuid.uuid4().hex[:16]
    with _UNDO_LOCK:
        now = time.monotonic()
        for k in [k for k, (t, _) in _UNDO.items() if now - t > UNDO_TTL_S]:
            _UNDO.pop(k, None)
        _UNDO[token] = (now, snaps)
    return token


def _rejected(row: LibraryItem, removed: Iterable[str]) -> list[str]:
    auto = set(row.auto_tags or [])
    return [t for t in removed if t in auto]


def bulk(
    cfg: Any, ids: list[str], op: str, args: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Apply ``op`` to every item in ``ids``; returns the count and an undo token."""
    args = dict(args or {})
    if not ids:
        raise LibraryError("no items selected")
    if op == "delete":
        return {"deleted": delete(cfg, ids, confirm=bool(args.get("confirm")))}
    if op in ("enrich", "narrate"):
        return {"queued": len(ids), "op": op}
    changed: list[LibraryItem] = []
    snaps: list[dict[str, Any]] = []
    rejected: list[str] = []
    with _get_session(cfg.db_dsn) as db:
        for item_id in ids:
            row = _get(db, item_id)
            snaps.append(_snapshot(row))
            if op == "tag_remove":
                rejected += _rejected(row, normalize_tags(args.get("tags") or []))
            _apply(row, op, args)
            changed.append(row)
        if op == "collection" and args.get("collection"):
            _ensure_collection(db, str(args["collection"]))
        db.flush()
        store = _store(cfg)
        for row in changed:
            _sync_frontmatter(cfg, row, store)
    if rejected:
        _remember_rejections(cfg, rejected)
    return {"updated": len(changed), "undo": _keep_undo(snaps)}


def undo(cfg: Any, token: str) -> dict[str, Any]:
    with _UNDO_LOCK:
        entry = _UNDO.pop(token, None)
    if entry is None:
        raise LibraryError("nothing to undo (it expired or was already undone)", status_code=410)
    _, snaps = entry
    with _get_session(cfg.db_dsn) as db:
        rows = []
        for snap in snaps:
            row = db.get(LibraryItem, snap["id"])
            if row is None:
                continue
            for f in _UNDO_FIELDS:
                setattr(row, f, snap[f])
            row.updated_at = _now()
            rows.append(row)
        db.flush()
        store = _store(cfg)
        for row in rows:
            _sync_frontmatter(cfg, row, store)
    return {"restored": len(rows)}


def patch(cfg: Any, item_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Change one item: ``title``, ``status``, ``tags``, ``collection``, ``position``,
    and for audio items ``artist`` / ``album`` / ``filename``.

    A new title (or artist/album) also renames the vault note and, for an
    uploaded track, its media file, so both stay findable by name. ``filename``
    picks the track's file name (extension kept); ``rename_files: false``
    leaves the files where they are."""
    ops = {
        "title": ("title", {"title": fields.get("title")}),
        "status": ("status", {"status": fields.get("status")}),
        "tags": ("tags", {"tags": fields.get("tags")}),
        "collection": ("collection", {"collection": fields.get("collection")}),
        "position": ("position", {"position": fields.get("position")}),
    }
    store = _store(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        before = (row.title, row.author, row.site)
        removed: list[str] = []
        _apply_media_meta(row, fields)
        for key, (op, args) in ops.items():
            if key in fields and fields[key] is not None:
                if key == "tags":
                    removed = [
                        t for t in (row.tags or []) if t not in normalize_tags(fields["tags"])
                    ]
                _apply(row, op, args)
        if fields.get("accept_tags"):
            _apply(row, "accept_tags", {})
        if fields.get("collection"):
            _ensure_collection(db, str(fields["collection"]))
        rejected = _rejected(row, removed)
        if rejected:
            row.auto_tags = [t for t in (row.auto_tags or []) if t not in rejected]
        filename = str(fields.get("filename") or "").strip()
        named = (row.title, row.author, row.site) != before
        if fields.get("rename_files", True) and (named or filename):
            rename_files(cfg, row, store, filename=filename)
        db.flush()
        _sync_frontmatter(cfg, row, store)
        view = item_view(row)
    if rejected:
        _remember_rejections(cfg, rejected)
    return view


def _apply_media_meta(row: LibraryItem, fields: dict[str, Any]) -> None:
    """``artist`` / ``album`` of an audio item (mirrored on author / site)."""
    if row.kind != "audio":
        return
    meta = dict(row.media_meta or {})
    for key, col in (("artist", "author"), ("album", "site")):
        if fields.get(key) is None:
            continue
        value = " ".join(str(fields[key]).split())[:200]
        if value == str(meta.get(key) or ""):
            continue
        meta[key] = value
        setattr(row, col, value or None)
        row.updated_at = _now()
    row.media_meta = meta


def _free_key(store: Any, base: str, ext: str, current: str) -> str:
    """``{base}.{ext}``, or ``{base} (n).{ext}`` when another file has it."""
    key = f"{base}.{ext}"
    n = 2
    while key != current and store.exists(key):
        key = f"{base} ({n}).{ext}"
        n += 1
    return key


def _same_name(key: str, current: str) -> bool:
    """True when ``current`` is ``key`` or its ``(n)``-suffixed twin."""
    if key == current:
        return True
    stem, _, ext = key.rpartition(".")
    return bool(re.fullmatch(re.escape(stem) + r" \(\d+\)\." + re.escape(ext), current))


def _media_stem(row: LibraryItem, filename: str) -> str:
    if filename:
        stem = filename.rsplit("/", 1)[-1]
        ext = (row.audio_path or "").rsplit(".", 1)[-1].lower()
        if stem.lower().endswith(f".{ext}"):
            stem = stem[: -len(ext) - 1]
        return safe_title(stem, 120)
    artist = str((row.media_meta or {}).get("artist") or "").strip()
    return safe_title(f"{artist} - {row.title}" if artist else row.title, 120)


def rename_files(cfg: Any, row: LibraryItem, store: Any, *, filename: str = "") -> None:
    """Move the note (and an uploaded track's media file) to names that follow
    the item's title. Failures are logged on the item; the new title stays."""
    old_note = row.note_path
    folder = old_note.rsplit("/", 1)[0] if "/" in old_note else library_dir(cfg)
    when = row.saved_at or _now()
    base = f"{folder}/{when:%Y-%m-%d} {safe_title(row.title)}"
    if not _same_name(f"{base}.md", old_note):
        new_note = _free_key(store, base, "md", old_note)
        try:
            store.move(old_note, new_note)
            row.note_path = new_note
            _drop_index(cfg, old_note)
            _after_write(cfg, [old_note, new_note])
            _log(row, f"[rename] note → {new_note.rsplit('/', 1)[-1]}")
        except VaultNotFound:
            row.note_path = new_note
        except Exception as exc:  # noqa: BLE001 — keep the title, report the file
            logger.warning("library: rename note %s: %s", old_note, exc)
            _log(row, f"[rename] note not moved: {exc}")
    old_media = row.audio_path or ""
    if row.kind == "audio" and old_media and "." in old_media:
        ext = old_media.rsplit(".", 1)[-1].lower()
        mdir = old_media.rsplit("/", 1)[0] if "/" in old_media else f"{library_dir(cfg)}/media"
        mbase = f"{mdir}/{_media_stem(row, filename)}"
        if not _same_name(f"{mbase}.{ext}", old_media):
            new_media = _free_key(store, mbase, ext, old_media)
            try:
                store.move(old_media, new_media)
                row.audio_path = new_media
                meta = dict(row.media_meta or {})
                meta["filename"] = new_media.rsplit("/", 1)[-1]
                row.media_meta = meta
                _log(row, f"[rename] file → {meta['filename']}")
            except Exception as exc:  # noqa: BLE001
                logger.warning("library: rename media %s: %s", old_media, exc)
                _log(row, f"[rename] file not moved: {exc}")
    _retitle_note(cfg, row, store)


def _retitle_note(cfg: Any, row: LibraryItem, store: Any) -> None:
    """Put the new title in the note's heading (audio: the whole track header)."""
    try:
        text = store.read(row.note_path)
    except VaultNotFound:
        return
    meta, body = parse_frontmatter(text)
    if row.kind == "audio":
        head, sep, rest = body.partition("\n## Notes")
        body = _audio_header(row) + "\n" + sep + rest if sep else body
    else:
        body = re.sub(r"\A(\s*)# [^\n]*", lambda m: f"{m.group(1)}# {row.title}", body, count=1)
    new = dump_frontmatter(_frontmatter(row, meta), body)
    if new != text:
        store.write(row.note_path, new)
        _after_write(cfg, [row.note_path])


def _sync_frontmatter(cfg: Any, row: LibraryItem, store: Any) -> None:
    try:
        text = store.read(row.note_path)
    except VaultNotFound:
        return
    meta, body = parse_frontmatter(text)
    new = dump_frontmatter(_frontmatter(row, meta), body)
    if new != text:
        store.write(row.note_path, new)
        _after_write(cfg, [row.note_path])


def delete(cfg: Any, ids: list[str], *, confirm: bool) -> int:
    """Delete items with their note and audio (the user confirms first)."""
    if not confirm:
        raise LibraryError("deleting needs confirm: true", status_code=409)
    from pawn_server.core import shares  # noqa: PLC0415

    store = _store(cfg)
    n = 0
    with _get_session(cfg.db_dsn) as db:
        for item_id in ids:
            row = db.get(LibraryItem, item_id)
            if row is None:
                continue
            meta = row.media_meta or {}
            held = (meta.get("book") or {}).get("file")
            for key in (row.note_path, row.audio_path, meta.get("cover"), held):
                if key:
                    try:
                        store.delete(key)
                    except Exception as exc:  # noqa: BLE001 — already gone is fine
                        logger.debug("library: delete %s: %s", key, exc)
            if row.kind == "book":
                from pawn_server.core import books  # noqa: PLC0415

                books.forget(cfg, db, row)
            _drop_index(cfg, row.note_path)
            _forget_in_playlists(db, row.id)
            db.delete(row)
            n += 1
    for item_id in ids:
        shares.revoke_source(cfg, "library", item_id)
    return n


def _forget_in_playlists(db: Any, item_id: str) -> None:
    from pawn_server.core import playlists  # noqa: PLC0415

    playlists.forget(db, item_id)


def _drop_index(cfg: Any, key: str) -> None:
    try:
        from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

        delete_source(cfg.db_dsn, key)
    except Exception as exc:  # noqa: BLE001
        logger.debug("library: unindex %s skipped: %s", key, exc)


# ── tags: vocabulary, rejections, rename/merge ───────────────────────────────

_REJECTIONS_KEY = "library_tag_rejections"


def _rejections_path(cfg: Any) -> str:
    from pathlib import Path  # noqa: PLC0415

    state = getattr(getattr(getattr(cfg, "agent", None), "sallm", None), "state_dir", ".sallm")
    return str(Path(str(state)) / "library_tag_rejections.json")


def rejected_tags(cfg: Any) -> list[str]:
    import json  # noqa: PLC0415

    try:
        with open(_rejections_path(cfg), encoding="utf-8") as fh:
            data = json.load(fh)
        return [str(t) for t in data][-200:] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _remember_rejections(cfg: Any, tags: list[str]) -> None:
    """Tags the operator removed from enrich's choice; enrich avoids them."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    current = rejected_tags(cfg)
    for t in tags:
        if t in current:
            current.remove(t)
        current.append(t)
    path = _rejections_path(cfg)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(current[-200:], fh)
    except OSError as exc:
        logger.debug("library: could not keep tag rejections: %s", exc)


def tag_vocabulary(cfg: Any, limit: int = 80) -> list[str]:
    """Tags already in use: the library's first, then the vault's."""
    counts_: Counter[str] = Counter()
    with _get_session(cfg.db_dsn) as db:
        for r in db.query(LibraryItem).all():
            counts_.update(r.tags or [])
        try:
            from pawn_server.core.portal_models import PortalFileIndex  # noqa: PLC0415

            for (tags,) in db.query(PortalFileIndex.tags).limit(5000).all():
                for t in tags or []:
                    counts_[normalize_tag(t)] += 0.25  # type: ignore[assignment]
        except Exception:  # noqa: BLE001 — no portal tables in this database
            pass
    return [t for t, _ in counts_.most_common(limit) if t]


def rename_tag(cfg: Any, old: str, new: str) -> dict[str, Any]:
    """Rename ``old`` to ``new`` on every item (a merge when ``new`` exists);
    ``new`` empty deletes the tag. Notes get the new frontmatter."""
    old_n, new_n = normalize_tag(old), normalize_tag(new)
    if not old_n:
        raise LibraryError("which tag?")
    snaps: list[dict[str, Any]] = []
    with _get_session(cfg.db_dsn) as db:
        rows = [r for r in db.query(LibraryItem).all() if old_n in (r.tags or [])]
        for r in rows:
            snaps.append(_snapshot(r))
            tags = [new_n if t == old_n else t for t in (r.tags or [])]
            r.tags = normalize_tags([t for t in tags if t])
            r.updated_at = _now()
        db.flush()
        store = _store(cfg)
        for r in rows:
            _sync_frontmatter(cfg, r, store)
    return {"updated": len(snaps), "undo": _keep_undo(snaps) if snaps else ""}


def suggest_tag_merges(
    cfg: Any, *, complete: Optional[Callable[..., str]] = None
) -> list[dict[str, Any]]:
    """Synonym pairs worth merging (``pqc`` ⇄ ``post-quantum``), from the
    background model over the tag list; plus cheap plural/spelling pairs."""
    info = counts(cfg)
    tags = [t["tag"] for t in info["tags"]]
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    have = set(tags)
    for t in tags:
        for other in (t + "s", t.rstrip("s"), t.replace("-", ""), t.replace("_", "-")):
            if other != t and other in have and (other, t) not in seen:
                seen.add((t, other))
                out.append({"from": other, "to": t, "reason": "spelling"})
    if len(tags) < 4:
        return out
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    prompt = (
        "These are tags in a personal reading library. Find groups that mean the same "
        "thing (synonyms, abbreviations, translations). Return JSON only: "
        '{"merges": [{"from": "tag", "to": "tag", "reason": "short"}]} — '
        "'to' must be one of the listed tags (the clearer one). Return an empty list "
        "when nothing should merge.\n\nTags: " + ", ".join(tags[:300])
    )
    try:
        raw = (complete or complete_text)(
            cfg, [{"role": "user", "content": prompt}], session="library-tags"
        )
    except Exception as exc:  # noqa: BLE001 — suggestions are optional
        logger.info("library: tag merge suggestions failed: %s", exc)
        return out
    for m in parse_json_object(raw).get("merges") or []:
        if not isinstance(m, dict):
            continue
        a, b = normalize_tag(m.get("from") or ""), normalize_tag(m.get("to") or "")
        if a in have and b in have and a != b and (a, b) not in seen:
            seen.add((a, b))
            out.append({"from": a, "to": b, "reason": str(m.get("reason") or "")[:120]})
    return out


# ── duplicates and merge ─────────────────────────────────────────────────────


def duplicates(cfg: Any) -> list[list[dict[str, Any]]]:
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).all()
        dupes = _duplicate_ids(rows)
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r.id in dupes:
                groups.setdefault(dupes[r.id], []).append(item_view(r))
        return [sorted(g, key=lambda v: v["saved_at"] or "") for g in groups.values()]


def merge(cfg: Any, keep_id: str, ids: list[str]) -> dict[str, Any]:
    """Keep ``keep_id``; fold the others' tags and notes into it and delete
    them. Their URLs become aliases, so saving them again finds ``keep_id``."""
    others = [i for i in ids if i != keep_id]
    if not others:
        raise LibraryError("pick at least one item to merge into the one you keep")
    store = _store(cfg)
    with _get_session(cfg.db_dsn) as db:
        keep = _get(db, keep_id)
        if any(_get(db, i).kind == "book" for i in ids):
            raise LibraryError("books cannot be merged")
        aliases = list((keep.origin or {}).get("aliases") or [])
        notes: list[str] = []
        tags = list(keep.tags or [])
        for oid in others:
            other = _get(db, oid)
            tags += list(other.tags or [])
            for u in (other.url, other.source_url):
                if u and u not in aliases and u != keep.url:
                    aliases.append(u)
            try:
                body = parse_frontmatter(store.read(other.note_path))[1]
                m = re.search(r"^## Notes\s*\n(.*?)(?=^<!-- pawn:|\Z)", body, re.S | re.M)
                if m and m.group(1).strip():
                    notes.append(f"*From {other.title} ({other.url}):*\n\n{m.group(1).strip()}")
            except VaultNotFound:
                pass
            if keep.status == "unread" and other.status == "read":
                keep.status, keep.read_at = "read", other.read_at
            keep.collection = keep.collection or other.collection
        from pawn_server.core import playlists  # noqa: PLC0415

        playlists.repoint(db, keep.id, others)
        keep.tags = normalize_tags(tags)
        keep.origin = {**(keep.origin or {}), "aliases": aliases[-50:]}
        keep.triaged_at = keep.triaged_at or _now()
        _log(keep, f"[merge] folded {len(others)} duplicate(s)")
        db.flush()
        for note in notes:
            _append_raw_notes(store, keep.note_path, note)
        _sync_frontmatter(cfg, keep, store)
        view = item_view(keep)
    delete(cfg, others, confirm=True)
    return view


def _append_raw_notes(store: Any, key: str, text: str) -> None:
    body = store.read(key)
    m = re.search(r"^## Notes\s*\n", body, re.M)
    if not m:
        store.write(key, body.rstrip() + f"\n\n## Notes\n\n{text}\n")
        return
    nxt = body.find("<!-- pawn:", m.end())
    at = nxt if nxt >= 0 else len(body)
    store.write(key, body[:at].rstrip() + f"\n\n{text}\n\n" + body[at:])


# ── collections ──────────────────────────────────────────────────────────────


def _ensure_collection(db: Any, name: str) -> None:
    name = name.strip()[:80]
    if name and db.get(LibraryCollection, name) is None:
        top = max([c.position for c in db.query(LibraryCollection).all()] or [0.0])
        db.add(LibraryCollection(name=name, position=top + 1, created_at=_now()))


def upsert_collection(
    cfg: Any,
    name: str,
    *,
    new_name: str = "",
    position: Optional[float] = None,
    color: Optional[str] = None,
) -> dict[str, Any]:
    name = name.strip()[:80]
    if not name:
        raise LibraryError("a collection needs a name")
    with _get_session(cfg.db_dsn) as db:
        _ensure_collection(db, name)
        db.flush()
        col = db.get(LibraryCollection, name)
        assert col is not None
        if position is not None:
            col.position = float(position)
        if color is not None:
            col.color = color[:20] or None
        target = new_name.strip()[:80]
        if target and target != name:
            rows = db.query(LibraryItem).filter(LibraryItem.collection == name).all()
            for r in rows:
                r.collection = target
            if db.get(LibraryCollection, target) is None:
                db.add(
                    LibraryCollection(
                        name=target,
                        position=col.position,
                        color=col.color,
                        created_at=col.created_at,
                    )
                )
            db.delete(col)
            db.flush()
            store = _store(cfg)
            for r in rows:
                _sync_frontmatter(cfg, r, store)
            name = target
        return {"name": name}


def delete_collection(cfg: Any, name: str) -> dict[str, Any]:
    """Remove the shelf; its items stay in the library without a collection."""
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).filter(LibraryItem.collection == name).all()
        for r in rows:
            r.collection = None
        col = db.get(LibraryCollection, name)
        if col is not None:
            db.delete(col)
        db.flush()
        store = _store(cfg)
        for r in rows:
            _sync_frontmatter(cfg, r, store)
        return {"released": len(rows)}


# ── enrich: tags, summary, key points ────────────────────────────────────────


def _goals_excerpt(cfg: Any, store: Any) -> str:
    key = str(getattr(getattr(cfg, "coworker", None), "goals_path", "") or "")
    if not key:
        return ""
    try:
        return store.read(key)[:1500]
    except Exception:  # noqa: BLE001 — no goals file yet
        return ""


def summary_language(cfg: Any) -> str:
    """``library.summary_language`` as a language name ("" = the article's own)."""
    code = str(getattr(getattr(cfg, "library", None), "summary_language", "") or "").strip()
    if not code or code.lower() == "auto":
        return ""
    from pawn_server.core.narration import LANG_NAMES  # noqa: PLC0415

    return LANG_NAMES.get(code.split("-")[0].lower(), code)


def build_enrich_prompt(
    item: dict[str, Any],
    article: str,
    *,
    vocabulary: list[str],
    rejected: list[str],
    goals: str,
    language: str = "",
) -> str:
    lines = [
        "You file web articles into the owner's personal library. Read the article "
        "and return JSON only, no prose:",
        '{"tags": ["3 to 7 lowercase-kebab tags"], "summary": "2-3 sentences", '
        '"key_points": ["3 to 6 short points"], "entities": ["people, orgs, products named"], '
        '"why": "one line on why it matters to the owner, or empty", "relevance": 0.0}',
        "",
        "Rules:",
        "- Tags: reuse the owner's existing tags whenever one fits; add a new tag only "
        "for a topic none of them covers. Topics, not the site name or 'article'.",
        (
            f"- Summary, key points and why in {language}, whatever the article's language."
            if language
            else "- Summary and key points in the article's own language."
        ),
        "- relevance: 0 to 1, how much it bears on the owner's goals below (0 when unrelated).",
    ]
    if vocabulary:
        lines += ["", "Existing tags (most used first): " + ", ".join(vocabulary)]
    if rejected:
        lines += [
            "Never use these tags (the owner removed them before): " + ", ".join(rejected[-60:])
        ]
    if goals.strip():
        lines += ["", "Owner's goals:", goals.strip()]
    lines += [
        "",
        f"Title: {item.get('title') or ''}",
        f"Site: {item.get('site') or ''}",
        f"Author: {item.get('author') or ''}",
        f"Published: {item.get('published') or ''}",
        "",
        "Article:",
        article[:12000],
    ]
    return "\n".join(lines)


def enrich(
    cfg: Any,
    item_id: str,
    *,
    complete: Optional[Callable[..., str]] = None,
    store: Any = None,
) -> dict[str, Any]:
    """Tag and summarise one item with the background model (one call)."""
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    store = store or _store(cfg)
    note = read_note(cfg, item_id, store=store)
    if note.get("kind") == "audio" and not note.get("markdown"):
        with _get_session(cfg.db_dsn) as db:
            row = _get(db, item_id)
            row.enrich_status = "done"
            return item_view(row)
    article = note["markdown"]
    if note.get("kind") == "book":
        from pawn_server.core import books  # noqa: PLC0415

        article = books.digest_for_enrich(cfg, item_id)
    prompt = build_enrich_prompt(
        note,
        article,
        vocabulary=tag_vocabulary(cfg),
        rejected=rejected_tags(cfg),
        goals=_goals_excerpt(cfg, store),
        language=summary_language(cfg),
    )
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        row.enrich_status = "running"
        _log(row, "[enrich] reading the article")
    try:
        raw = (complete or _library_complete(cfg, complete_text))(
            cfg, [{"role": "user", "content": prompt}], session=f"library:{item_id}"
        )
        data = parse_json_object(raw)
        if not data:
            raise LibraryError("the model gave no JSON")
    except Exception as exc:  # noqa: BLE001 — recorded on the row, shown on the Untagged shelf
        with _get_session(cfg.db_dsn) as db:
            row = _get(db, item_id)
            row.enrich_status = "failed"
            _log(row, f"[enrich] failed: {str(exc)[:160]}")
            return item_view(row)
    rejected = set(rejected_tags(cfg))
    tags = [t for t in normalize_tags(data.get("tags") or []) if t not in rejected][:7]
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        manual = [t for t in (row.tags or []) if t not in (row.auto_tags or [])]
        row.tags = normalize_tags(manual + tags)
        row.auto_tags = [t for t in tags if t not in manual]
        row.summary = str(data.get("summary") or "").strip()[:1200] or row.summary
        row.key_points = [
            str(p).strip()[:300] for p in (data.get("key_points") or []) if str(p).strip()
        ][:6]
        row.entities = [
            str(e).strip()[:80] for e in (data.get("entities") or []) if str(e).strip()
        ][:20]
        row.why = str(data.get("why") or "").strip()[:300]
        try:
            row.relevance = max(0.0, min(1.0, float(data.get("relevance") or 0)))
        except (TypeError, ValueError):
            row.relevance = None
        row.enrich_status = "done"
        row.updated_at = _now()
        _log(row, "[enrich] tags ← " + (", ".join(tags) or "none"))
        db.flush()
        write_note(cfg, row, store=store)
        view = item_view(row)
    if view["kind"] == "book":
        # Marks have their own index entries; the card is found by what it is about.
        about = [view["title"], view["author"], view["summary"], *view["key_points"]]
        _index(cfg, view["note_path"], store, text="\n".join(t for t in about if t))
    else:
        _index(cfg, view["note_path"], store)
    return view


def _library_complete(cfg: Any, default: Callable[..., str]) -> Callable[..., str]:
    """``library.model`` when set, else the background model."""
    model = str(getattr(getattr(cfg, "library", None), "model", "") or "")
    if not model:
        return default

    def run(
        cfg_: Any,
        messages: list[dict],
        *,
        session: str,
        think: Optional[bool] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        import copy  # noqa: PLC0415

        from sallm.llm import complete  # noqa: PLC0415

        from pawn_agent.utils.model_catalog import apply_model_selection  # noqa: PLC0415
        from pawn_server.core.background_llm import reply_text  # noqa: PLC0415

        selection = apply_model_selection(copy.copy(cfg_), model)
        extra: dict[str, Any] = {"api_key": selection.api_key} if selection.api_key else {}
        if think is not None:
            extra["think"] = think
        if max_tokens:
            extra["max_tokens"] = max_tokens
        result = complete(
            model=selection.litellm_model, messages=messages, api_base=selection.api_base, **extra
        )
        return reply_text(result, max_tokens)

    return run


def _index(cfg: Any, key: str, store: Any, *, text: Optional[str] = None) -> None:
    """Embed the note for retrieval (knowledge index)."""
    try:
        from pawn_core.knowledge_index import index_text  # noqa: PLC0415

        index_text(
            cfg,
            source_kind="library",
            source_ref=key,
            text=store.read(key) if text is None else text,
        )
    except Exception as exc:  # noqa: BLE001 — Ollama down: the reconcile retries
        logger.debug("library: knowledge index of %s skipped: %s", key, exc)


# ── morning brief ────────────────────────────────────────────────────────────


def brief_section(cfg: Any, *, limit: int = 3) -> list[str]:
    """ "From your library" lines for the morning note: unread articles that
    bear on the owner's goals or open subjects, and the listen queue."""
    if not getattr(getattr(cfg, "library", None), "enabled", True):
        return []
    try:
        with _get_session(cfg.db_dsn) as db:
            rows = db.query(LibraryItem).filter(LibraryItem.status == "unread").all()
            picks = sorted(
                [r for r in rows if (r.relevance or 0) >= 0.4 or (r.origin or {}).get("subjects")],
                key=lambda r: (len((r.origin or {}).get("subjects") or []), r.relevance or 0),
                reverse=True,
            )[:limit]
            listen = [r for r in rows if r.audio_path]
            lines = [
                (
                    f"- [[{r.note_path[:-3] if r.note_path.endswith('.md') else r.note_path}|{r.title}]]"
                    + (f" — {r.why}" if r.why else "")
                    + "".join(
                        f" _({s['relation']} {s['title']})_"
                        for s in ((r.origin or {}).get("subjects") or [])[:2]
                    )
                )
                for r in picks
            ]
            minutes = round(sum(float(r.audio_seconds or 0) for r in listen) / 60)
    except Exception as exc:  # noqa: BLE001 — no library table yet
        logger.debug("library brief skipped: %s", exc)
        return []
    if not lines and not listen:
        return []
    out = ["## From your library"] + lines
    if listen:
        out.append(
            f"- 🎧 {len(listen)} narration{'s' if len(listen) != 1 else ''} to listen to · {minutes} min"
        )
    return out + [""]


# ── narration state ──────────────────────────────────────────────────────────


def set_narration_status(
    cfg: Any,
    item_id: str,
    status: str,
    *,
    log: str = "",
    audio_path: Optional[str] = None,
    audio_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Record narration progress (queued | writing | speaking n/m | done | failed)."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        row.narration_status = status[:40]
        if log:
            _log(row, log)
        if audio_path is not None:
            row.audio_path = audio_path or None
            row.audio_seconds = audio_seconds
        row.updated_at = _now()
        db.flush()
        return item_view(row)


# ── link checks ──────────────────────────────────────────────────────────────


def check_links(
    cfg: Any,
    ids: Optional[list[str]] = None,
    *,
    fetch: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, int]:
    """Re-fetch saved URLs: ``dead`` (4xx/5xx or unreachable), ``moved``
    (redirects to another page), ``changed`` (the article text changed a
    lot), else ``ok``."""
    from pawn_core.onion import is_onion_url  # noqa: PLC0415
    from pawn_server.core import link_preview as lp  # noqa: PLC0415
    from pawn_server.core.reader import canonical_url, extract_article  # noqa: PLC0415

    fetch = fetch or lp.fetch_preview
    with _get_session(cfg.db_dsn) as db:
        q = db.query(LibraryItem)
        rows = [
            r
            for r in q.all()
            if (ids is None or r.id in ids) and r.kind not in ("audio", "book")
            # Onion sites are only reachable over Tor, and come and go.
            and not is_onion_url(r.source_url or r.url)
            # Read over Tor: asking the site from here would give the user away.
            and (r.origin or {}).get("via") != "tor"
        ]
        targets = [(r.id, r.source_url or r.url, r.content_hash, r.url) for r in rows]
    tally: Counter[str] = Counter()
    for item_id, url, old_hash, canon in targets:
        status = "ok"
        try:
            got = fetch(
                url,
                portal_origin="",
                timeout_s=float(cfg.portal.link_preview.timeout_s),
                allow_private=bool(cfg.portal.link_preview.allow_private),
                max_bytes=lp.READER_FETCH_BYTES,
                keep_html=True,
            )
            if int(got.get("status") or 0) >= 400:
                status = "dead"
            elif canonical_url(str(got.get("url") or url)) != canon and canonical_url(
                str(got.get("url") or url)
            ) != canonical_url(url):
                status = "moved"
            elif got.get("html") and old_hash:
                art = extract_article(str(got["html"]), str(got.get("url") or url))
                if art.word_count >= 60 and content_hash(art.markdown) != old_hash:
                    # A plain fetch and the rendered read differ in details;
                    # only a big change in wording counts.
                    try:
                        before = read_note(cfg, item_id)["markdown"]
                    except Exception:  # noqa: BLE001
                        before = ""
                    if before and similarity(before, art.markdown) < 0.6:
                        status = "changed"
        except Exception as exc:  # noqa: BLE001 — unreachable counts as dead
            logger.debug("library: check %s: %s", url, exc)
            status = "dead"
        tally[status] += 1
        with _get_session(cfg.db_dsn) as db:
            row = db.get(LibraryItem, item_id)
            if row is not None:
                row.check_status = status
                row.checked_at = _now()
    return dict(tally)


# ── audio items and playback ─────────────────────────────────────────────────


def probe_audio(data: bytes, filename: str = "") -> dict[str, Any]:
    """Title/artist/album/track/duration of an audio file held in memory."""
    import io  # noqa: PLC0415

    return _probe(io.BytesIO(data), filename, data=data)


def probe_audio_file(path: str, filename: str = "") -> dict[str, Any]:
    """:func:`probe_audio` for a file on disk (large downloads)."""
    return _probe(path, filename or path, path=path)


def _probe(
    source: Any, filename: str, *, data: Optional[bytes] = None, path: str = ""
) -> dict[str, Any]:
    """Uses mutagen when installed, else ``ffprobe``; missing fields stay empty."""
    import os  # noqa: PLC0415

    out: dict[str, Any] = {}
    try:
        import mutagen  # type: ignore[import-not-found]  # noqa: PLC0415

        tagged = mutagen.File(source, easy=True)
        if tagged is not None:
            info = getattr(tagged, "info", None)
            if info is not None and getattr(info, "length", None):
                out["seconds"] = float(info.length)
            tags = getattr(tagged, "tags", None) or {}
            for key in ("title", "artist", "album", "tracknumber"):
                try:
                    value = tags.get(key)
                except Exception:  # noqa: BLE001
                    value = None
                if value:
                    out[key] = str(value[0] if isinstance(value, list) else value)
    except Exception as exc:  # noqa: BLE001 — fall back to ffprobe
        logger.debug("library: mutagen probe of %s failed: %s", filename, exc)
    if "seconds" not in out:
        import json  # noqa: PLC0415
        import shutil  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        if shutil.which("ffprobe"):
            suffix = os.path.splitext(filename)[1] or ".bin"
            with tempfile.NamedTemporaryFile(suffix=suffix) as fh:
                if path:
                    target = path
                else:
                    fh.write(data or b"")
                    fh.flush()
                    target = fh.name
                try:
                    proc = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "quiet",
                            "-print_format",
                            "json",
                            "-show_format",
                            target,
                        ],
                        capture_output=True,
                        timeout=30,
                        check=False,
                    )
                    fmt = json.loads(proc.stdout or b"{}").get("format") or {}
                    if fmt.get("duration"):
                        out["seconds"] = float(fmt["duration"])
                    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
                    for key, src in (
                        ("title", "title"),
                        ("artist", "artist"),
                        ("album", "album"),
                        ("tracknumber", "track"),
                    ):
                        if key not in out and tags.get(src):
                            out[key] = str(tags[src])
                except Exception as exc:  # noqa: BLE001
                    logger.debug("library: ffprobe of %s failed: %s", filename, exc)
    track = str(out.pop("tracknumber", "") or "").split("/")[0].strip()
    if track.isdigit():
        out["track"] = int(track)
    return out


# ── cover art ────────────────────────────────────────────────────────────────


def cover_key(cfg: Any, item_id: str) -> str:
    return f"{library_dir(cfg)}/media/covers/{item_id}.jpg"


def art_from_file(path: str) -> Optional[bytes]:
    """The picture in ``path`` (embedded art, or an image file) as a JPEG of at
    most 512 px, or ``None``. Needs ``ffmpeg``; without it there is no art."""
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    if not shutil.which("ffmpeg"):
        return None
    cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-an", "-frames:v", "1"]
    cmd += ["-vf", "scale='min(512,iw)':-2", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    except Exception as exc:  # noqa: BLE001
        logger.debug("library: cover of %s failed: %s", path, exc)
        return None
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def art_from_bytes(data: bytes, suffix: str = ".bin") -> Optional[bytes]:
    import tempfile  # noqa: PLC0415

    with tempfile.NamedTemporaryFile(suffix=suffix) as fh:
        fh.write(data)
        fh.flush()
        return art_from_file(fh.name)


def set_cover(cfg: Any, item_id: str, jpeg: bytes, *, store: Any = None) -> dict[str, Any]:
    store = store or _store(cfg)
    key = cover_key(cfg, item_id)
    store.write_bytes(key, jpeg, content_type="image/jpeg")
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        row.media_meta = {**(row.media_meta or {}), "cover": key}
        row.updated_at = _now()
        db.flush()
        return item_view(row)


def backfill_covers(cfg: Any, *, store: Any = None) -> dict[str, int]:
    """Art for audio items that have none: embedded in uploads, the feed's
    picture for podcasts (``pawn-server library covers``)."""
    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    store = store or _store(cfg)
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).filter(LibraryItem.kind == "audio").all()
        todo = [
            (r.id, r.audio_path or "", r.image or "", bool((r.media_meta or {}).get("podcast")))
            for r in rows
            if not (r.media_meta or {}).get("cover")
        ]
    done = missing = 0
    for item_id, key, image, podcast in todo:
        jpeg = None
        try:
            if podcast and image:
                jpeg = fetch_art(cfg, image)
            elif key:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "track." + key.rsplit(".", 1)[-1])
                    with open(path, "wb") as fh:
                        fh.write(store.read_bytes(key))
                    jpeg = art_from_file(path)
        except Exception as exc:  # noqa: BLE001 — one bad file must not stop the run
            logger.info("library: no cover for %s: %s", item_id, exc)
        if jpeg:
            set_cover(cfg, item_id, jpeg, store=store)
            done += 1
        else:
            missing += 1
    return {"added": done, "without": missing}


def fetch_art(cfg: Any, url: str) -> Optional[bytes]:
    """A feed's artwork, through the guarded source fetcher."""
    from pawn_server.core.sources import fetch  # noqa: PLC0415

    got = fetch.get(url, cfg, max_bytes=10 * 1024 * 1024)
    return art_from_bytes(got.body)


def add_audio_item(
    cfg: Any,
    data: bytes,
    filename: str,
    *,
    title: str = "",
    collection: str = "",
    tags: Optional[Iterable[str]] = None,
    store: Any = None,
    probe: Callable[[bytes, str], dict[str, Any]] = probe_audio,
) -> tuple[dict[str, Any], bool]:
    """Store an uploaded track in the vault and index it as an ``audio`` item.

    The same bytes uploaded twice give the same item (``created`` False)."""
    ext = _audio_ext(filename)
    if not data:
        raise LibraryError("empty upload")
    digest = hashlib.sha256(data).hexdigest()
    url = f"pawn-media:{digest[:32]}"
    store = store or _store(cfg)
    found = find_exact_url(cfg, url)
    if found is not None:
        return found, False
    info = probe(data, filename)
    item, created = _insert_audio(
        cfg,
        store,
        lambda key: store.write_bytes(key, data, content_type=AUDIO_TYPES[ext]),
        filename=filename,
        ext=ext,
        size=len(data),
        digest=digest,
        url=url,
        info=info,
        title=title,
        collection=collection,
        tags=tags,
    )
    return _with_art(cfg, store, item, lambda: art_from_bytes(data, f".{ext}")), created


def add_audio_file(
    cfg: Any,
    path: str,
    filename: str,
    *,
    url: str,
    digest: str,
    title: str = "",
    collection: str = "",
    tags: Optional[Iterable[str]] = None,
    folder: str = "media",
    fields: Optional[dict[str, Any]] = None,
    media_meta: Optional[dict[str, Any]] = None,
    sections: Optional[dict[str, str]] = None,
    log: str = "",
    store: Any = None,
    probe: Callable[[str, str], dict[str, Any]] = probe_audio_file,
) -> tuple[dict[str, Any], bool]:
    """Index an audio file already on disk (a download) as an ``audio`` item,
    uploading it without reading it into memory. ``url`` is the item's
    identity (a re-save of the same ``url`` returns the existing item);
    ``folder`` is the media folder under the library dir (``podcasts`` for
    feed episodes, which backups skip by default); ``fields`` set item
    columns (``source_url``, ``site``, ``author``, ``published``, ``image``,
    ``origin``, ``enrich_status``); ``sections`` are managed note sections."""
    import os  # noqa: PLC0415

    ext = _audio_ext(filename)
    size = os.path.getsize(path)
    if not size:
        raise LibraryError("empty download")
    store = store or _store(cfg)
    found = find_exact_url(cfg, url)
    if found is not None:
        return found, False
    info = probe(path, filename)
    item, created = _insert_audio(
        cfg,
        store,
        lambda key: store.write_file(key, path, content_type=AUDIO_TYPES[ext]),
        filename=filename,
        ext=ext,
        size=size,
        digest=digest,
        url=url,
        info=info,
        title=title,
        collection=collection,
        tags=tags,
        folder=folder,
        fields=fields,
        media_meta=media_meta,
        sections=sections,
        log=log,
    )
    return _with_art(cfg, store, item, lambda: art_from_file(path)), created


def _with_art(
    cfg: Any, store: Any, item: dict[str, Any], art: Callable[[], Optional[bytes]]
) -> dict[str, Any]:
    """Attach cover art to a new item; a track without art is still saved."""
    try:
        jpeg = art()
        return set_cover(cfg, item["id"], jpeg, store=store) if jpeg else item
    except Exception as exc:  # noqa: BLE001
        logger.info("library: cover of %s not stored: %s", item["id"], exc)
        return item


def _audio_ext(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in AUDIO_TYPES:
        raise LibraryError(
            f"unsupported audio file {filename!r} (use {', '.join(sorted(AUDIO_TYPES))})"
        )
    return ext


def find_exact_url(cfg: Any, url: str) -> Optional[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        row = db.query(LibraryItem).filter(LibraryItem.url == url).one_or_none()
        return item_view(row) if row is not None else None


def _insert_audio(
    cfg: Any,
    store: Any,
    upload: Callable[[str], Any],
    *,
    filename: str,
    ext: str,
    size: int,
    digest: str,
    url: str,
    info: dict[str, Any],
    title: str = "",
    collection: str = "",
    tags: Optional[Iterable[str]] = None,
    folder: str = "media",
    fields: Optional[dict[str, Any]] = None,
    media_meta: Optional[dict[str, Any]] = None,
    sections: Optional[dict[str, str]] = None,
    log: str = "",
) -> tuple[dict[str, Any], bool]:
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("_", " ").strip()
    name = (title or str(info.get("title") or "") or stem or "Untitled").strip()[:300]
    now = _now()
    item_id = uuid.uuid4().hex[:12]
    key = f"{library_dir(cfg)}/{folder}/{item_id}.{ext}"
    upload(key)
    track = info.get("track")
    extra = dict(fields or {})
    with _get_session(cfg.db_dsn) as db:
        row = LibraryItem(
            id=item_id,
            url=url,
            source_url=extra.pop("source_url", None) or url,
            title=name,
            site=extra.pop("site", None) or str(info.get("album") or "") or None,
            author=extra.pop("author", None) or str(info.get("artist") or "") or None,
            note_path=_note_key(cfg, name, now, store),
            status="unread",
            kind="audio",
            tags=normalize_tags(tags or []),
            collection=(collection or "").strip() or None,
            position=float(track) if isinstance(track, int) else 0.0,
            saved_at=now,
            updated_at=now,
            origin=extra.pop("origin", None) or {"upload": filename},
            enrich_status=extra.pop("enrich_status", None) or "done",
            narration_status="done",
            audio_path=key,
            audio_seconds=round(float(info["seconds"]), 1) if info.get("seconds") else None,
            media_meta={
                "artist": str(info.get("artist") or ""),
                "album": str(info.get("album") or ""),
                "track": track,
                "mime": AUDIO_TYPES[ext],
                "filename": filename,
                "bytes": size,
                **(media_meta or {}),
            },
            content_hash=digest[:32],
            word_count=0,
        )
        for col, value in extra.items():
            setattr(row, col, value)
        if row.audio_seconds is None and (media_meta or {}).get("seconds"):
            row.audio_seconds = float(media_meta["seconds"])  # type: ignore[index]
        db.add(row)
        if row.collection:
            _ensure_collection(db, row.collection)
        _log(row, log or f"[upload] {filename} · {size // 1024} kB")
        db.flush()
        write_note(cfg, row, store=store, sections=sections)
        return item_view(row), True


def record_play(cfg: Any, item_id: str, *, position_s: float, state: str) -> dict[str, Any]:
    """Remember where playback of ``item_id`` is. ``finished`` clears the
    position (and marks an article read); playing/paused/stopped keep it."""
    if state not in ("playing", "paused", "stopped", "finished"):
        raise LibraryError(f"unknown play state {state!r}")
    now = _now()
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        row.played_at = now
        if state == "finished":
            row.play_position_s = None
            if row.kind != "audio" and row.status == "unread":
                row.status = "read"
                row.read_at = now
                row.triaged_at = row.triaged_at or now
        else:
            row.play_position_s = max(0.0, float(position_s or 0.0))
        db.flush()
        return item_view(row)


def set_pending_play(cfg: Any, item_id: str, pending: Optional[dict[str, Any]]) -> None:
    """Mark (or clear) that a device wants ``item_id`` played once narrated."""
    with _get_session(cfg.db_dsn) as db:
        row = _get(db, item_id)
        meta = dict(row.media_meta or {})
        if pending:
            meta["pending_play"] = dict(pending)
        else:
            meta.pop("pending_play", None)
        row.media_meta = meta or None
        db.flush()


def take_pending_play(cfg: Any, item_id: str) -> Optional[dict[str, Any]]:
    """Pop the ``pending_play`` marker of ``item_id`` (None when unset)."""
    with _get_session(cfg.db_dsn) as db:
        row = db.get(LibraryItem, item_id)
        if row is None:
            return None
        meta = dict(row.media_meta or {})
        pending = meta.pop("pending_play", None)
        if pending is not None:
            row.media_meta = meta or None
            db.flush()
        return pending
