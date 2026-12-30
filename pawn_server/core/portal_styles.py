"""Portal appearance: custom icons, header banners and tag colours.

Sidebar entries (chats, boards, folders, vault files) can carry a Material
icon name, an icon tint and a header (solid swatch or gradient preset). Tags
carry one swatch each; the portal paints them as dots and lets ``a/b`` inherit
the colour of ``a``. Every colour is a key from the fixed cyberpunk palette
below, never raw CSS, so the light/dark variants live in ``portal/src``.

Routes are mounted on the portal router (``/v1/portal/styles``) by
``register_routes``; upkeep helpers are called from the delete/move/rename
paths in ``portal_api.py`` and ``boards.py``. See docs/PORTAL.md#appearance.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from pawn_core.database import _get_session
from pawn_server.core.portal_models import PortalEntryStyle, PortalTagStyle

# Keep in sync with portal/src/lib/palette.ts.
STYLE_SWATCHES = ("red", "neon", "volt", "toxic", "violet", "ember", "hot", "ice", "steel")
STYLE_GRADIENTS = ("synthwave", "glacier", "acid", "sunset", "nightcity", "blackwall")
ENTRY_KINDS = ("chat", "board", "folder", "file")
_ICON_RE = re.compile(r"^[a-z0-9_]{1,48}$")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── validation ────────────────────────────────────────────────────────────────


def clean_header(header: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Validate a header spec; ``None`` / ``{type: none}`` clears it."""
    if not header:
        return None
    kind = header.get("type")
    if kind in (None, "none"):
        return None
    if kind == "solid":
        swatch = header.get("swatch")
        if swatch not in STYLE_SWATCHES:
            raise ValueError(f"Unknown swatch: {swatch!r}")
        return {"type": "solid", "swatch": swatch}
    if kind == "gradient":
        grad = header.get("gradient")
        if grad not in STYLE_GRADIENTS:
            raise ValueError(f"Unknown gradient: {grad!r}")
        return {"type": "gradient", "gradient": grad}
    raise ValueError(f"Unknown header type: {kind!r}")


def clean_icon(icon: Optional[str]) -> Optional[str]:
    if not icon:
        return None
    icon = icon.strip()
    if not _ICON_RE.match(icon):
        raise ValueError(f"Not a Material icon name: {icon!r}")
    return icon


def clean_swatch(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if value not in STYLE_SWATCHES:
        raise ValueError(f"Unknown swatch: {value!r}")
    return value


def _entry_out(row: PortalEntryStyle) -> dict[str, Any]:
    return {"icon": row.icon, "icon_tint": row.icon_tint, "header": row.header}


# ── DB helpers ────────────────────────────────────────────────────────────────


def all_styles(db: Session) -> dict[str, Any]:
    entries = {
        f"{r.target_kind}:{r.target_ref}": _entry_out(r)
        for r in db.scalars(select(PortalEntryStyle))
    }
    tags = {r.tag: r.color for r in db.scalars(select(PortalTagStyle))}
    return {"entries": entries, "tags": tags}


def set_entry_style(
    db: Session,
    kind: str,
    ref: str,
    *,
    icon: Optional[str],
    icon_tint: Optional[str],
    header: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Replace one entry's style; all-empty deletes the row and returns None."""
    if kind not in ENTRY_KINDS:
        raise ValueError(f"Unknown entry kind: {kind!r}")
    if not ref:
        raise ValueError("ref is required")
    icon = clean_icon(icon)
    icon_tint = clean_swatch(icon_tint)
    header = clean_header(header)
    row = db.get(PortalEntryStyle, (kind, ref))
    if icon is None and icon_tint is None and header is None:
        if row is not None:
            db.delete(row)
        return None
    if row is None:
        row = PortalEntryStyle(target_kind=kind, target_ref=ref)
        db.add(row)
    row.icon, row.icon_tint, row.header, row.updated_at = icon, icon_tint, header, _now()
    return _entry_out(row)


def set_tag_style(db: Session, tag: str, color: Optional[str]) -> Optional[str]:
    tag = tag.strip().strip("/").lstrip("#")
    if not tag:
        raise ValueError("tag is required")
    color = clean_swatch(color)
    row = db.get(PortalTagStyle, tag)
    if color is None:
        if row is not None:
            db.delete(row)
        return None
    if row is None:
        row = PortalTagStyle(tag=tag, color=color)
        db.add(row)
    row.color, row.updated_at = color, _now()
    return color


def styled_refs(db: Session, kind: str, refs: list[str]) -> list[str]:
    """The *refs* that have a custom look."""
    return list(
        db.scalars(
            select(PortalEntryStyle.target_ref).where(
                PortalEntryStyle.target_kind == kind, PortalEntryStyle.target_ref.in_(refs)
            )
        )
    )


def drop_entry_style(db: Session, kind: str, ref: str) -> None:
    db.execute(
        delete(PortalEntryStyle).where(
            PortalEntryStyle.target_kind == kind, PortalEntryStyle.target_ref == ref
        )
    )


def move_entry_style(db: Session, kind: str, src: str, dst: str) -> None:
    """Carry a style to a new ref (file move); an existing target is replaced."""
    if src == dst:
        return
    row = db.get(PortalEntryStyle, (kind, src))
    if row is None:
        return
    data = (row.icon, row.icon_tint, row.header)
    db.delete(row)
    db.flush()
    target = db.get(PortalEntryStyle, (kind, dst)) or PortalEntryStyle(
        target_kind=kind, target_ref=dst
    )
    target.icon, target.icon_tint, target.header = data
    target.updated_at = _now()
    db.merge(target)


def rename_tag_styles(db: Session, src: str, dst: str) -> int:
    """Move colours of ``src`` and ``src/…`` under ``dst``; a colour already
    set on the destination tag wins."""
    moved = 0
    rows = [
        r for r in db.scalars(select(PortalTagStyle)) if r.tag == src or r.tag.startswith(src + "/")
    ]
    for row in rows:
        new = dst + row.tag[len(src) :]
        color = row.color
        db.delete(row)
        db.flush()
        if db.get(PortalTagStyle, new) is None:
            db.add(PortalTagStyle(tag=new, color=color, updated_at=_now()))
            moved += 1
    return moved


# ── routes ────────────────────────────────────────────────────────────────────


class EntryStyleIn(BaseModel):
    kind: str
    ref: str
    icon: Optional[str] = None
    icon_tint: Optional[str] = None
    header: Optional[dict[str, Any]] = None


class TagStyleIn(BaseModel):
    tag: str
    color: Optional[str] = None


def register_routes(router: APIRouter, get_cfg: Callable[[], Any]) -> None:
    """Add ``/styles*`` to the portal router (prefix ``/v1/portal``)."""

    @router.get("/styles")
    def styles_get(cfg: Any = Depends(get_cfg)) -> dict:
        with _get_session(cfg.db_dsn) as db:
            out = all_styles(db)
        out["palette"] = {"swatches": list(STYLE_SWATCHES), "gradients": list(STYLE_GRADIENTS)}
        return out

    @router.put("/styles/entry")
    def styles_entry(body: EntryStyleIn, cfg: Any = Depends(get_cfg)) -> dict:
        try:
            with _get_session(cfg.db_dsn) as db:
                style = set_entry_style(
                    db,
                    body.kind,
                    body.ref,
                    icon=body.icon,
                    icon_tint=body.icon_tint,
                    header=body.header,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"key": f"{body.kind}:{body.ref}", "style": style}

    @router.put("/styles/tag")
    def styles_tag(body: TagStyleIn, cfg: Any = Depends(get_cfg)) -> dict:
        try:
            with _get_session(cfg.db_dsn) as db:
                color = set_tag_style(db, body.tag, body.color)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"tag": body.tag.strip().strip("/").lstrip("#"), "color": color}
