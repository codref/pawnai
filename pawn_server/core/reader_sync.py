"""Sync for Pawn Reader, the e-reader app (docs/READER.md).

The reader keeps an encrypted copy of the Library and sends annotations back.
Everything is a reconcile: the device compares full ``{id: rev}`` maps with
what it holds, fetches what changed, drops what is gone, and posts the edits
it made offline as a batch that is safe to repeat. The server keeps no
per-device sync state.

An annotation from the reader is an ordinary portal annotation with
``target_kind: web`` on the article's URL, so the portal's reader shows it.
Its pen strokes live in ``annotation_ink``.
"""

from __future__ import annotations

import hashlib
import io
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import select

from pawn_agent.utils.db import LibraryItem, _get_session
from pawn_server.core import books, library
from pawn_server.core.portal_models import AnnotationInk, PortalAnnotation

MAX_OPS = 200
#: What a reader may send beyond articles and their marks.
CAPABILITIES = ["books", "discuss"]
MAX_POINTS = 60_000
MAX_BODY = 20_000
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
_ID = re.compile(r"^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$")
_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^)]*)?\)")


class ReaderError(Exception):
    """``status_code`` is never 404: the IP guard counts those as path scans."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def _digest(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:16]


# ── pairing ──────────────────────────────────────────────────────────────────

CODE_TTL_S = 600
#: No 0/O, 1/I/L: the code is read off one screen and typed on another.
_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
_MAX_MISSES = 10


class PairingCodes:
    """Single-use codes held in memory; too many misses void every open code."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._codes: dict[str, float] = {}
        self._misses = 0

    def issue(self) -> str:
        code = "".join(secrets.choice(_ALPHABET) for _ in range(8))
        with self._lock:
            now = time.monotonic()
            self._codes = {c: t for c, t in self._codes.items() if t > now}
            self._codes[code] = now + CODE_TTL_S
            self._misses = 0
        return code

    def redeem(self, raw: str) -> bool:
        code = re.sub(r"[^0-9A-Z]", "", (raw or "").upper())
        with self._lock:
            until = self._codes.pop(code, None)
            if until is not None and until > time.monotonic():
                return True
            self._misses += 1
            if self._misses >= _MAX_MISSES:
                self._codes.clear()
            return False


pairing = PairingCodes()


def certificate_fingerprint(cfg: Any) -> str:
    """SHA-256 of the server's own TLS certificate, '' without direct TLS."""
    path = getattr(getattr(cfg, "api", None), "ssl_certfile", None)
    if not path:
        return ""
    import ssl  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    try:
        pem = Path(str(path)).expanduser().read_text()
        end = "-----END CERTIFICATE-----"
        first = pem[pem.index("-----BEGIN CERTIFICATE-----") : pem.index(end) + len(end)]
        return hashlib.sha256(ssl.PEM_cert_to_DER_cert(first)).hexdigest().upper()
    except (OSError, ValueError):
        return ""


# ── what the device compares ─────────────────────────────────────────────────


def item_rev(row: LibraryItem) -> str:
    meta = row.media_meta or {}
    return _digest(
        row.title, row.status, row.collection, row.position, row.tags, row.summary, row.key_points,
        row.why, row.content_hash, row.word_count, row.narration_status, row.audio_path,
        row.audio_seconds, row.play_position_s, row.note_path, meta.get("cover"),
        (row.origin or {}).get("read_pos"),
    )  # fmt: skip


def item_out(row: LibraryItem) -> dict[str, Any]:
    """What the vault list needs; internals (logs, origin, paths) stay here."""
    view = library.item_view(row)
    keep = (
        "id", "url", "title", "site", "author", "published", "lang", "image", "status",
        "collection", "position", "tags", "summary", "key_points", "why", "relevance",
        "word_count", "reading_minutes", "narration_status", "audio_seconds",
        "play_position_s", "saved_at", "read_at",
    )  # fmt: skip
    out = {k: view[k] for k in keep}
    out["has_audio"] = bool(view["audio_path"])
    # A new narration replaces the file under the same name: this tells them apart.
    out["audio_rev"] = (
        _digest(view["audio_path"], view["audio_seconds"]) if view["audio_path"] else ""
    )
    out["text_rev"] = _digest(row.content_hash, row.word_count)
    out["read_pos"] = (row.origin or {}).get("read_pos")
    out["rev"] = item_rev(row)
    return out


def _refs(rows: Iterable[LibraryItem]) -> dict[str, str]:
    """Annotation ``target_ref`` → item id, with the URLs merges left behind."""
    out: dict[str, str] = {}
    for r in rows:
        for alias in (r.origin or {}).get("aliases") or []:
            out.setdefault(str(alias), r.id)
    for r in rows:
        out[r.url] = r.id
    return out


def _articles(db: Any) -> list[LibraryItem]:
    return db.query(LibraryItem).filter(LibraryItem.kind == "article").all()


def _readables(db: Any) -> list[LibraryItem]:
    """What can be marked: articles, and books from the reader's own files."""
    return db.query(LibraryItem).filter(LibraryItem.kind.in_(("article", "book"))).all()


def _reader_refs(rows: list[LibraryItem]) -> dict[str, str]:
    """``target_ref`` → the reader's own id: a book has one before Pawn knows it."""
    books_ = {r.url: r.url for r in rows if r.kind == "book"}
    return {**_refs(rows), **books_}


def _resolve(db: Any, item_id: str) -> str:
    """The library id behind the reader's id of an article or a book."""
    if not books.is_ref(item_id):
        return item_id
    row = db.query(LibraryItem).filter(LibraryItem.url == item_id).one_or_none()
    return row.id if row is not None else ""


def ann_rev(ann: PortalAnnotation, ink: Optional[AnnotationInk]) -> str:
    return _digest(
        ann.anchor, ann.body_md, ann.tags, ann.color, ann.side_chat_id,
        *((ink.state, ink.answer_state, ink.answer_md, ink.updated_at) if ink else ()),
    )  # fmt: skip


def _inks(db: Any, ids: Iterable[str]) -> dict[str, AnnotationInk]:
    wanted = list(ids)
    if not wanted:
        return {}
    rows = db.scalars(select(AnnotationInk).where(AnnotationInk.annotation_id.in_(wanted)))
    return {r.annotation_id: r for r in rows}


def _annotations(db: Any, refs: Iterable[str]) -> list[PortalAnnotation]:
    wanted = list(refs)
    if not wanted:
        return []
    return list(
        db.scalars(
            select(PortalAnnotation).where(
                PortalAnnotation.target_kind == "web", PortalAnnotation.target_ref.in_(wanted)
            )
        )
    )


def manifest(cfg: Any) -> dict[str, Any]:
    with _get_session(cfg.db_dsn) as db:
        rows = _readables(db)
        anns = _annotations(db, _reader_refs(rows))
        inks = _inks(db, (a.id for a in anns))
        items = {r.id: item_rev(r) for r in rows if r.kind == "article"}
        shelf = {
            r.url: _digest(r.status, (r.origin or {}).get("read_pos"))
            for r in rows
            if r.kind == "book"
        }
        notes = {a.id: ann_rev(a, inks.get(a.id)) for a in anns}
    return {
        "items": items,
        "annotations": notes,
        "books": shelf,
        "capabilities": CAPABILITIES,
        "collections": library.counts(cfg)["collections"],
        "server_time": _iso(_now()),
    }


def items(cfg: Any, ids: list[str]) -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        rows = db.query(LibraryItem).filter(LibraryItem.id.in_(ids[:500])).all()
        return [item_out(r) for r in rows if (r.kind or "article") == "article"]


def ann_out(ann: PortalAnnotation, ink: Optional[AnnotationInk], item_id: str) -> dict[str, Any]:
    anchor = dict(ann.anchor or {})
    anchor.pop("page", None)
    return {
        "id": ann.id,
        "item_id": item_id,
        "anchor": anchor if anchor.get("exact") or "pdf_page" in anchor else None,
        "body_md": ann.body_md or "",
        "tags": list(ann.tags or []),
        "color": ann.color or "",
        "side_chat_id": ann.side_chat_id or "",
        "strokes": ink.strokes if ink else None,
        "ink_state": ink.state if ink else "none",
        "answer_state": ink.answer_state if ink else "none",
        "answer_md": (ink.answer_md or "") if ink else "",
        "created_at": _iso(ann.created_at),
        "updated_at": _iso(ann.updated_at),
        "rev": ann_rev(ann, ink),
    }


def annotations(cfg: Any, ids: list[str]) -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        refs = _reader_refs(_readables(db))
        rows = db.scalars(select(PortalAnnotation).where(PortalAnnotation.id.in_(ids[:500]))).all()
        inks = _inks(db, (a.id for a in rows))
        return [
            ann_out(a, inks.get(a.id), refs[a.target_ref])
            for a in rows
            if a.target_kind == "web" and a.target_ref in refs
        ]


# ── article content ──────────────────────────────────────────────────────────


def _item(cfg: Any, item_id: str) -> dict[str, Any]:
    try:
        return library.get_item(cfg.db_dsn, item_id)
    except library.LibraryError as exc:
        raise ReaderError(str(exc), 410) from exc


def image_urls(markdown: str) -> list[str]:
    """Absolute image links of an article, in order, unique."""
    out: list[str] = []
    for m in _IMAGE.finditer(markdown or ""):
        url = m.group(1)
        if url.startswith(("https://", "http://")) and url not in out:
            out.append(url)
    return out


def article(cfg: Any, item_id: str) -> dict[str, Any]:
    _item(cfg, item_id)
    note = library.read_note(cfg, item_id)
    with _get_session(cfg.db_dsn) as db:
        row = db.get(LibraryItem, item_id)
        meta = item_out(row)
    return {
        "item": meta,
        "markdown": note["markdown"],
        "notes": note["notes"],
        "narration": note["narration"],
        "images": image_urls(note["markdown"]),
    }


def article_image(cfg: Any, item_id: str, src: str, *, width: int, gray: bool) -> bytes:
    """One picture of the article as JPEG, sized for the panel.

    Only links that are in the article are fetched, through the guarded
    fetcher, so the route cannot be used to reach anything else.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: PLC0415

    from pawn_server.core.sources import fetch  # noqa: PLC0415
    from pawn_server.core.sources.bundle import SourceError  # noqa: PLC0415

    _item(cfg, item_id)
    if src not in image_urls(library.read_note(cfg, item_id)["markdown"]):
        raise ReaderError("that picture is not in the article")
    try:
        got = fetch.get(src, cfg, accept="image/*", max_bytes=MAX_IMAGE_BYTES)
    except SourceError as exc:
        raise ReaderError(f"picture not available: {exc}", 410) from exc
    if got.status >= 400:
        raise ReaderError(f"picture not available: HTTP {got.status}", 410)
    try:
        with Image.open(io.BytesIO(got.body)) as raw:
            if raw.width * raw.height > MAX_IMAGE_PIXELS:
                raise ReaderError("picture is too large", 415)
            img = ImageOps.exif_transpose(raw)
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                paper = Image.new("RGBA", img.size, "white")
                img = Image.alpha_composite(paper, img)
            img = img.convert("L" if gray else "RGB")
            img.thumbnail((width, width * 2))
            out = io.BytesIO()
            img.save(out, "JPEG", quality=82, optimize=True)
            return out.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ReaderError(f"picture cannot be read: {exc}", 415) from exc


# ── ink ──────────────────────────────────────────────────────────────────────


def clean_strokes(raw: Any) -> Optional[dict[str, Any]]:
    """``{w, h, strokes: [[x, y, p, …], …]}`` with finite numbers, or None."""
    if not isinstance(raw, dict) or not raw.get("strokes"):
        return None
    try:
        w, h = float(raw["w"]), float(raw["h"])
        strokes = [[round(float(v), 2) for v in s] for s in raw["strokes"] if s]
    except (KeyError, TypeError, ValueError) as exc:
        raise ReaderError("strokes must be {w, h, strokes: [[x, y, p, …]]}") from exc
    if not (0 < w <= 10_000 and 0 < h <= 10_000):
        raise ReaderError("ink size is out of range")
    if any(len(s) % 3 for s in strokes) or sum(map(len, strokes)) > MAX_POINTS * 3:
        raise ReaderError("ink is malformed or too long")
    if any(not abs(v) <= 20_000 for s in strokes for v in s):  # also refuses NaN
        raise ReaderError("ink is out of range")
    return {"w": w, "h": h, "strokes": strokes} if strokes else None


def render_ink(ink: dict[str, Any], *, height: int = 0, pad: int = 24) -> bytes:
    """The strokes as a black-on-white PNG, cropped to what was written."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    strokes = ink["strokes"]
    xs = [v for s in strokes for v in s[0::3]]
    ys = [v for s in strokes for v in s[1::3]]
    x0, y0 = min(xs), min(ys)
    w, h = max(max(xs) - x0, 1.0), max(max(ys) - y0, 1.0)
    scale = height / h if height else 2.0
    scale = min(scale, 2400 / max(w, h), 4.0)
    size = (int(w * scale) + 2 * pad, int(h * scale) + 2 * pad)
    img = Image.new("L", size, 255)
    draw = ImageDraw.Draw(img)
    for s in strokes:
        pts = [
            ((s[i] - x0) * scale + pad, (s[i + 1] - y0) * scale + pad, s[i + 2])
            for i in range(0, len(s), 3)
        ]
        for a, b in zip(pts, pts[1:] or pts):
            width = max(2, round((1.2 + 2.2 * max(0.0, min(1.0, (a[2] + b[2]) / 2))) * scale))
            draw.line((a[0], a[1], b[0], b[1]), fill=0, width=width)
            r = width / 2
            draw.ellipse((b[0] - r, b[1] - r, b[0] + r, b[1] + r), fill=0)
    out = io.BytesIO()
    img.save(out, "PNG", optimize=True)
    return out.getvalue()


def ink_png(cfg: Any, annotation_id: str) -> bytes:
    with _get_session(cfg.db_dsn) as db:
        ink = db.get(AnnotationInk, annotation_id)
        strokes = ink.strokes if ink else None
    if not strokes:
        raise ReaderError("this annotation has no ink", 410)
    return render_ink(strokes)


def drop_ink(db: Any, annotation_id: str) -> None:
    """Forget the ink with its annotation (called wherever one is deleted)."""
    ink = db.get(AnnotationInk, annotation_id)
    if ink is not None:
        db.delete(ink)


# ── offline edits ────────────────────────────────────────────────────────────


def is_question(body: str) -> bool:
    return (body or "").lstrip().startswith("?") and len((body or "").strip()) > 2


def merge_body(current: str, base: str, new: str) -> str:
    """The note after an offline edit: both texts when both sides changed it."""
    current, base, new = current or "", base or "", new or ""
    if new == base or new == current or (new and new in current):
        return current
    if current == base or not current:
        return new
    return f"{current}\n\n---\n\n{new}"


def _put(db: Any, device_id: str, op: dict[str, Any]) -> tuple[PortalAnnotation, AnnotationInk]:
    from pawn_server.core import web_notes  # noqa: PLC0415

    ann_id = str(op.get("id") or "").lower()
    if not _ID.match(ann_id):
        raise ReaderError("id must be a UUID")
    item = db.get(LibraryItem, _resolve(db, str(op.get("item_id") or "")))
    if item is None:
        raise ReaderError("the article is no longer in the library", 410)
    try:
        anchor = web_notes.clean_anchor(op.get("anchor"), url=item.url, title=item.title)
    except (TypeError, ValueError) as exc:
        raise ReaderError("anchor is malformed") from exc
    strokes = clean_strokes(op.get("strokes"))
    body = str(op.get("body_md") or "")[:MAX_BODY]
    color = str(op.get("color") or "") or None
    if color and color not in web_notes.COLORS:
        raise ReaderError(f"color must be one of {', '.join(web_notes.COLORS)}")
    now = _now()
    ann = db.get(PortalAnnotation, ann_id)
    if ann is None:
        ann = PortalAnnotation(
            id=ann_id,
            target_kind="web",
            target_ref=item.url,
            anchor=anchor,
            body_md=body,
            tags=[],
            created_at=now,
            updated_at=now,
        )
        db.add(ann)
    elif ann.target_kind != "web" or item.id != _refs([item]).get(ann.target_ref):
        raise ReaderError("that id belongs to another annotation", 409)
    else:
        ann.anchor = anchor
        ann.body_md = merge_body(ann.body_md, str(op.get("base_body") or ""), body)
        ann.updated_at = now
    ann.color = color
    ann.tags = web_notes._merge_tags(ann.tags or [], web_notes.tags_in(ann.body_md))
    ink = db.get(AnnotationInk, ann_id)
    if ink is None:
        ink = AnnotationInk(
            annotation_id=ann_id, state="none", tries=0, answer_state="none", created_at=now
        )
        db.add(ink)
    ink.device_id = device_id
    if strokes != ink.strokes:
        # New ink replaces what Pawn read in the old one, never the user's words.
        if ann.body_md and ann.body_md == ink.transcript:
            ann.body_md = ""
        ink.strokes = strokes
        ink.transcript = None
        ink.tries = 0
        ink.state = "pending" if strokes and not ann.body_md else ("done" if strokes else "none")
    elif ann.body_md and ink.state in ("pending", "unclear", "failed"):
        ink.state = "done"  # the user typed what it says
    ask_if_question(ann, ink)
    ink.updated_at = now
    if item.kind == "book":
        books.want_summary(db, item.id, anchor.get("part"))
    db.flush()
    return ann, ink


def ask_if_question(ann: PortalAnnotation, ink: AnnotationInk) -> None:
    """Queue an answer for a "?" note, once per wording."""
    question = (ann.body_md or "").strip()
    if is_question(question) and question != (ink.asked or ""):
        ink.asked = question
        ink.answer_state = "queued"
        ink.answer_md = None


def _delete(db: Any, op: dict[str, Any]) -> bool:
    """False when the note was edited elsewhere meanwhile: it is kept."""
    ann = db.get(PortalAnnotation, str(op.get("id") or "").lower())
    if ann is None:
        return True
    if ann.target_kind != "web":
        raise ReaderError("that id belongs to another annotation", 409)
    if (ann.body_md or "") != str(op.get("base_body") or ""):
        return False
    drop_ink(db, ann.id)
    db.delete(ann)
    return True


def _read_pos(db: Any, op: dict[str, Any]) -> None:
    row = db.get(LibraryItem, _resolve(db, str(op.get("item_id") or "")))
    if row is None:
        raise ReaderError("the article is no longer in the library", 410)
    try:
        offset, total = max(0, int(op.get("offset") or 0)), max(1, int(op.get("total") or 1))
        at = str(op.get("at") or "")[:40]
    except (TypeError, ValueError) as exc:
        raise ReaderError("offset and total must be numbers") from exc
    known = (row.origin or {}).get("read_pos") or {}
    if str(known.get("at") or "") <= at:
        row.origin = {
            **(row.origin or {}),
            "read_pos": {"offset": offset, "total": total, "at": at},
        }


def _discuss(cfg: Any, op: dict[str, Any]) -> dict[str, Any]:
    """The chat about an article, a book or a mark, ready in the portal. The
    one there is comes back, so sending this twice opens nothing new."""
    from pawn_server.core.portal_api import new_chat  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalChat  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        item = db.get(LibraryItem, _resolve(db, str(op.get("item_id") or "")))
        if item is None:
            raise ReaderError("that is no longer in the library", 410)
        ann = db.get(PortalAnnotation, str(op.get("annotation_id") or "").lower())
        if ann is not None and ann.target_ref not in _refs([item]):
            raise ReaderError("that id belongs to another annotation", 409)
        part = op.get("part") if isinstance(op.get("part"), int) else None
        origin: dict[str, Any] = {"kind": "web", "ref": item.url, "library_id": item.id}
        chat = None
        if ann is not None:
            anchor = ann.anchor or {}
            part = anchor.get("part", part)
            origin.update(
                quote=str(anchor.get("exact") or ""),
                annotation_id=ann.id,
                start=anchor.get("start") or 0,
            )
            chat = db.get(PortalChat, ann.side_chat_id) if ann.side_chat_id else None
        else:
            for row in db.scalars(select(PortalChat).order_by(PortalChat.updated_at.desc())):
                o = row.origin or {}
                if o.get("ref") == item.url and not o.get("annotation_id") and not o.get("quote"):
                    chat = row
                    break
        if part is not None:
            origin["part"] = part
        if item.kind == "book":
            books.want_summary(db, item.id, part)
        if chat is None:
            title = item.title if ann is None else (ann.body_md or origin["quote"] or item.title)
            chat = new_chat(db, title=" ".join(title.split())[:80], origin=origin)
            if ann is not None:
                ann.side_chat_id = chat.id
        else:
            chat.updated_at = _now()  # on top of the list again
        return {"chat_id": chat.id}


def apply_changes(cfg: Any, device_id: str, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the device's offline edits one by one; a bad one fails alone."""
    if len(ops) > MAX_OPS:
        raise ReaderError(f"send at most {MAX_OPS} changes at once", 413)
    out: list[dict[str, Any]] = []
    for op in ops:
        kind = str(op.get("op") or "")
        key = str(op.get("id") or op.get("item_id") or "")
        res: dict[str, Any] = {"op": kind, "id": key, "ok": True}
        try:
            if kind == "annotation.put":
                with _get_session(cfg.db_dsn) as db:
                    ann, ink = _put(db, device_id, op)
                    res["annotation"] = ann_out(ann, ink, str(op["item_id"]))
            elif kind == "annotation.delete":
                with _get_session(cfg.db_dsn) as db:
                    res["deleted"] = _delete(db, op)
            elif kind == "book.put":
                card = op.get("card") if isinstance(op.get("card"), dict) else {}
                books.put_card(cfg, str(op.get("item_id") or ""), card, device_id=device_id)
            elif kind == "chat.open":
                res.update(_discuss(cfg, op))
            elif kind == "item.status":
                with _get_session(cfg.db_dsn) as db:
                    item_id = _resolve(db, str(op.get("item_id") or ""))
                library.patch(cfg, item_id, {"status": op.get("status")})
            elif kind == "item.read_pos":
                with _get_session(cfg.db_dsn) as db:
                    _read_pos(db, op)
            elif kind == "item.play":
                library.record_play(
                    cfg,
                    str(op.get("item_id") or ""),
                    position_s=float(op.get("position_s") or 0.0),
                    state=str(op.get("state") or "paused"),
                )
            else:
                raise ReaderError(f"unknown change {kind!r}")
        except (ReaderError, library.LibraryError) as exc:
            code = 410 if exc.status_code == 404 else exc.status_code
            res.update(ok=False, error=str(exc), code=code)
        except (TypeError, ValueError) as exc:
            res.update(ok=False, error=f"malformed change: {exc}", code=422)
        out.append(res)
    return out
