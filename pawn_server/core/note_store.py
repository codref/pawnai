"""Database side of portal notes: what the user edited last, and the public
parameters of the encrypted-notes passphrase. See docs/PORTAL.md#notes.

Nothing here can open an encrypted note: the server stores the salt and a
check value that only the right passphrase can decrypt in the browser.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import delete, select

from pawn_core.database import _get_session
from pawn_core.vault import is_encrypted_key
from pawn_server.core.portal_models import PortalAnnotation, PortalDocEdit, PortalNoteCrypto

_KEEP = 200
_CRYPTO_ID = "default"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def last_auto_title(cfg: Any, key: str) -> Optional[str]:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalDocEdit, key)
        return row.auto_title if row else None


def record_edit(cfg: Any, key: str, title: str, auto_title: Optional[str]) -> None:
    """Remember that the user edited *key* just now."""
    encrypted = is_encrypted_key(key)
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalDocEdit, key)
        if row is None:
            row = PortalDocEdit(key=key)
            db.add(row)
        # An encrypted note only ever exposes its file name.
        row.title = key.rsplit("/", 1)[-1][: -len(".md.enc")] if encrypted else title
        row.auto_title = None if encrypted else auto_title
        row.encrypted = encrypted
        row.edited_at = _now()
        db.flush()
        old = db.scalars(
            select(PortalDocEdit.key).order_by(PortalDocEdit.edited_at.desc()).offset(_KEEP)
        ).all()
        if old:
            db.execute(delete(PortalDocEdit).where(PortalDocEdit.key.in_(old)))


def recent_edits(cfg: Any, limit: int = 8) -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(
            select(PortalDocEdit).order_by(PortalDocEdit.edited_at.desc()).limit(limit)
        ).all()
        return [
            {
                "key": r.key,
                "title": r.title or r.key.rsplit("/", 1)[-1],
                "encrypted": bool(r.encrypted),
                "edited_at": r.edited_at.isoformat() + "Z" if r.edited_at else None,
            }
            for r in rows
        ]


def move_edit(cfg: Any, src: str, dst: str) -> None:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalDocEdit, src)
        if row is None:
            return
        old_name = src.rsplit("/", 1)[-1].removesuffix(".md.enc").removesuffix(".md")
        new_name = dst.rsplit("/", 1)[-1].removesuffix(".md.enc").removesuffix(".md")
        db.execute(delete(PortalDocEdit).where(PortalDocEdit.key == dst))
        db.add(
            PortalDocEdit(
                key=dst,
                title=new_name if row.title == old_name else row.title,
                auto_title=row.auto_title,
                encrypted=row.encrypted,
                edited_at=row.edited_at,
            )
        )
        db.delete(row)


def move_edits(cfg: Any, pairs: Iterable[tuple[str, str]]) -> None:
    """:func:`move_edit` for many files; those never edited cost nothing."""
    new = dict(pairs)
    with _get_session(cfg.db_dsn) as db:
        edited = list(db.scalars(select(PortalDocEdit.key).where(PortalDocEdit.key.in_(new))))
    for src in edited:
        move_edit(cfg, src, new[src])


def drop_edits(cfg: Any, keys: Iterable[str]) -> None:
    gone = list(keys)
    if gone:
        with _get_session(cfg.db_dsn) as db:
            db.execute(delete(PortalDocEdit).where(PortalDocEdit.key.in_(gone)))


def purge_text(cfg: Any, key: str) -> None:
    """Forget text copied out of *key*: search chunks and annotation quotes.

    Used when a plain note is replaced by its encrypted copy.
    """
    from pawn_core.knowledge_index import delete_source  # noqa: PLC0415

    delete_source(cfg.db_dsn, key)
    with _get_session(cfg.db_dsn) as db:
        db.execute(
            delete(PortalAnnotation).where(
                PortalAnnotation.target_kind == "file", PortalAnnotation.target_ref == key
            )
        )


def get_crypto(cfg: Any) -> Optional[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        row = db.get(PortalNoteCrypto, _CRYPTO_ID)
        if row is None:
            return None
        return {"kdf": row.kdf, "iter": row.iterations, "salt": row.salt, "check": row.check}


def set_crypto(cfg: Any, *, kdf: str, iterations: int, salt: str, check: str) -> bool:
    """Store the parameters once. False when a passphrase is already set up."""
    with _get_session(cfg.db_dsn) as db:
        if db.get(PortalNoteCrypto, _CRYPTO_ID) is not None:
            return False
        db.add(
            PortalNoteCrypto(
                id=_CRYPTO_ID,
                kdf=kdf,
                iterations=iterations,
                salt=salt,
                check=check,
                created_at=_now(),
            )
        )
    return True
