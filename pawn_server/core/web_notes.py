"""Notes on web pages, dropped from the browser companion.

A web note is a portal annotation (``portal_annotations``) with
``target_kind: web`` and ``target_ref`` = the page's canonical URL. Its
``anchor`` is the portal's text-quote selector (``{exact, prefix, suffix,
start, end}``, measured on ``document.body.textContent``) plus a ``page``
block ``{url, title}`` so a note found later still says where it came from.
An image clip is stored next to capture images (``Pawn/Captures/assets/``)
and embedded in the note body.

See docs/BROWSER_COMPANION.md.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

from sqlalchemy import select

from pawn_core.database import _get_session
from pawn_server.core.portal_models import PortalAnnotation

TARGET_KIND = "web"
COLORS = ("yellow", "green", "blue", "pink", "purple")
MAX_EXACT = 4000
MAX_CONTEXT = 64
MAX_BODY = 20_000
_TAG = re.compile(r"(?<![\w/#])#([\w][\w/-]{0,60})")


class WebNoteError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.replace(tzinfo=timezone.utc).isoformat() if value else None


def page_ref(url: str) -> str:
    """The annotation ``target_ref`` for a page: its canonical URL."""
    from pawn_server.core.reader import canonical_url  # noqa: PLC0415

    raw = (url or "").strip()
    parts = urlparse(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise WebNoteError("a web note needs an http(s) page URL")
    return canonical_url(raw)


def tags_in(text: str) -> list[str]:
    """``#tags`` typed in a note body, lower-cased, in order, unique."""
    seen: list[str] = []
    for m in _TAG.finditer(text or ""):
        tag = m.group(1).strip("/").lower()
        if tag and tag not in seen:
            seen.append(tag)
    return seen


def _merge_tags(*groups: Iterable[str]) -> list[str]:
    from pawn_server.core.portal_api import clean_tags  # noqa: PLC0415

    out: list[str] = []
    for group in groups:
        for tag in group or []:
            if tag not in out:
                out.append(tag)
    return clean_tags(out)


def clean_anchor(raw: Optional[dict[str, Any]], *, url: str, title: str) -> dict[str, Any]:
    """The stored anchor: the text quote (when any) plus ``page``."""
    anchor: dict[str, Any] = {}
    if isinstance(raw, dict) and str(raw.get("exact") or "").strip():
        anchor = {
            "exact": str(raw["exact"])[:MAX_EXACT],
            "prefix": str(raw.get("prefix") or "")[-MAX_CONTEXT:],
            "suffix": str(raw.get("suffix") or "")[:MAX_CONTEXT],
            "start": max(0, int(raw.get("start") or 0)),
            "end": max(0, int(raw.get("end") or 0)),
        }
    anchor.update(_place(raw))
    anchor["page"] = {"url": url, "title": (title or "").strip()[:300]}
    return anchor


def _place(raw: Any) -> dict[str, Any]:
    """Where in a book: the part the offsets count from, its name, and for ink
    on a printed page that page and the spot it is measured from."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if raw.get("part") is not None:
        out["part"] = max(0, int(raw["part"]))
    if raw.get("label"):
        out["label"] = " ".join(str(raw["label"]).split())[:200]
    if raw.get("pdf_page") is not None:
        out["pdf_page"] = max(0, int(raw["pdf_page"]))
        at = [round(float(v), 2) for v in raw.get("pdf_at") or []]
        if len(at) == 2 and all(abs(v) <= 100_000 for v in at):  # also refuses NaN
            out["pdf_at"] = at
    return out


def note_view(ann: PortalAnnotation) -> dict[str, Any]:
    anchor = dict(ann.anchor or {})
    page = dict(anchor.pop("page", None) or {})
    return {
        "id": ann.id,
        "url": ann.target_ref,
        "page_url": page.get("url") or ann.target_ref,
        "page_title": page.get("title") or "",
        "anchor": anchor if anchor.get("exact") else None,
        "quote": anchor.get("exact") or "",
        "body_md": ann.body_md,
        "tags": list(ann.tags or []),
        "color": ann.color,
        "side_chat_id": ann.side_chat_id,
        "created_at": _iso(ann.created_at),
        "updated_at": _iso(ann.updated_at),
    }


def _image_markdown(cfg: Any, image: dict[str, Any], store: Any) -> str:
    """Store a clip image beside capture images; return its Markdown embed."""
    from pawn_server.core import captures  # noqa: PLC0415
    from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

    try:
        data = captures._decode_image(str(image.get("data_base64") or ""))
    except captures.CaptureError as exc:
        raise WebNoteError(str(exc), exc.status_code) from exc
    suffix = captures._image_suffix(str(image.get("media_type") or "image/png"))
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    key = f"{captures.assets_dir(cfg)}/web-{uuid.uuid4().hex[:12]}{suffix}"
    store.write_bytes(key, data, content_type=captures._content_type(suffix))
    publish_vault_event([key], source="capture")
    return f"![[{key}]]"


def create_note(
    cfg: Any,
    *,
    url: str,
    title: str = "",
    anchor: Optional[dict[str, Any]] = None,
    body_md: str = "",
    tags: Optional[list[str]] = None,
    color: Optional[str] = None,
    image: Optional[dict[str, Any]] = None,
    store: Any = None,
) -> dict[str, Any]:
    ref = page_ref(url)
    body = (body_md or "").strip()[:MAX_BODY]
    if image:
        embed = _image_markdown(cfg, image, store)
        body = f"{embed}\n\n{body}".strip()
    stored_anchor = clean_anchor(anchor, url=url.strip(), title=title)
    if not body and not stored_anchor.get("exact"):
        raise WebNoteError("a note needs a highlighted passage, an image or some text")
    now = _now()
    with _get_session(cfg.db_dsn) as db:
        ann = PortalAnnotation(
            id=uuid.uuid4().hex[:16],
            target_kind=TARGET_KIND,
            target_ref=ref,
            anchor=stored_anchor,
            body_md=body,
            tags=_merge_tags(tags or [], tags_in(body)),
            color=color if color in COLORS else "yellow",
            created_at=now,
            updated_at=now,
        )
        db.add(ann)
        db.flush()
        return note_view(ann)


def _get(db: Any, note_id: str) -> PortalAnnotation:
    ann = db.get(PortalAnnotation, note_id)
    if ann is None or ann.target_kind != TARGET_KIND:
        raise WebNoteError("web note not found", 404)
    return ann


def update_note(
    cfg: Any,
    note_id: str,
    *,
    body_md: Optional[str] = None,
    tags: Optional[list[str]] = None,
    color: Optional[str] = None,
) -> dict[str, Any]:
    with _get_session(cfg.db_dsn) as db:
        ann = _get(db, note_id)
        if body_md is not None:
            ann.body_md = body_md.strip()[:MAX_BODY]
        if tags is not None or body_md is not None:
            base = tags if tags is not None else [t for t in (ann.tags or [])]
            ann.tags = _merge_tags(base, tags_in(ann.body_md))
        if color is not None:
            ann.color = color if color in COLORS else ann.color
        ann.updated_at = _now()
        db.flush()
        return note_view(ann)


def delete_note(cfg: Any, note_id: str) -> None:
    from pawn_server.core.reader_sync import drop_ink  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        row = _get(db, note_id)
        drop_ink(db, note_id)
        db.delete(row)


def notes_for_page(cfg: Any, url: str) -> list[dict[str, Any]]:
    ref = page_ref(url)
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(PortalAnnotation)
            .where(PortalAnnotation.target_kind == TARGET_KIND)
            .where(PortalAnnotation.target_ref == ref)
            .order_by(PortalAnnotation.created_at)
        )
        return [note_view(a) for a in rows]


def recent_notes(cfg: Any, *, limit: int = 50, q: str = "") -> list[dict[str, Any]]:
    needle = (q or "").strip().lower()
    with _get_session(cfg.db_dsn) as db:
        stmt = (
            select(PortalAnnotation)
            .where(PortalAnnotation.target_kind == TARGET_KIND)
            .order_by(PortalAnnotation.created_at.desc())
        )
        if not needle:
            stmt = stmt.limit(limit)
        out: list[dict[str, Any]] = []
        for ann in db.scalars(stmt):
            view = note_view(ann)
            if needle:
                hay = " ".join(
                    [view["body_md"], view["quote"], view["page_title"], view["url"], *view["tags"]]
                ).lower()
                if needle not in hay:
                    continue
            out.append(view)
            if len(out) >= limit:
                break
        return out


def page_summary(cfg: Any, url: str) -> dict[str, Any]:
    """Everything the browser rail shows for the open page."""
    ref = page_ref(url)
    library_item = None
    try:
        from pawn_server.core import library  # noqa: PLC0415

        if getattr(getattr(cfg, "library", None), "enabled", True):
            library_item = library.find_by_url(cfg.db_dsn, url)
    except Exception:  # noqa: BLE001 — no library table: the rail still works
        library_item = None
    from pawn_server.core import web_trail  # noqa: PLC0415

    return {
        "url": ref,
        "notes": notes_for_page(cfg, url),
        "library": library_item,
        "trail": web_trail.page_trail(cfg, url),
    }
