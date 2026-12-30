"""Share links ("dead drops"): create, open, revoke, purge (docs/SHARING.md).

The link token is 256 random bits and only its sha256 is stored; a password is
an scrypt hash. A successful open returns a short-lived grant signed with the
share's own ``grant_key``, so revoking, reissuing or changing the password
cuts off pages that are already open.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import hmac
import logging
import re
import secrets
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import delete, func, select, update

from pawn_agent.utils.config import state_dir_of
from pawn_agent.utils.db import _get_session
from pawn_server.core import share_docs
from pawn_server.core.portal_models import PortalShare, PortalShareAccess

logger = logging.getLogger(__name__)

GRANT_TTL_S = 3600
MIN_PASSWORD = 8
IP_FAILS = 5
IP_WINDOW = timedelta(minutes=15)
LOCK_AFTER = 20
MODES = ("frozen", "live")
PURGE_INTERVAL_S = 300
#: No 0/o/1/l/i: generated passwords are read out and typed on phones.
_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
_TTL = re.compile(r"^(\d{1,4})\s*([mhd])$")

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class ShareError(Exception):
    def __init__(self, message: str, *, status_code: int = 422, reason: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def enabled(cfg: Any) -> bool:
    return bool(getattr(getattr(cfg, "sharing", None), "enabled", False))


def _require_enabled(cfg: Any) -> None:
    if not enabled(cfg):
        raise ShareError("Sharing is off", status_code=404, reason="disabled")


# ── secrets ──────────────────────────────────────────────────────────────────


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def generate_password() -> str:
    return "-".join("".join(secrets.choice(_ALPHABET) for _ in range(4)) for _ in range(3))


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return "scrypt$" + "$".join(
        base64.b64encode(part).decode() for part in (salt, _scrypt(password, salt))
    )


def password_ok(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        return hmac.compare_digest(_scrypt(password, base64.b64decode(salt)), expected)
    except (ValueError, TypeError):
        return False


def _sign(key: str, *parts: Any) -> str:
    message = "|".join(str(p) for p in parts).encode()
    return hmac.new(key.encode(), message, hashlib.sha256).hexdigest()


def make_grant(row: PortalShare, now: Optional[float] = None) -> tuple[str, int]:
    exp = int(time.time() if now is None else now) + GRANT_TTL_S
    if row.expires_at is not None:
        exp = min(exp, int(row.expires_at.replace(tzinfo=timezone.utc).timestamp()))
    return f"{row.id}.{exp}.{_sign(row.grant_key, 'grant', row.id, exp)}", exp


# ── lifetime ─────────────────────────────────────────────────────────────────


def parse_ttl(value: str) -> timedelta:
    match = _TTL.match((value or "").strip().lower())
    if not match or int(match.group(1)) <= 0:
        raise ShareError(f"Not a lifetime: {value!r} (use 1h, 24h, 7d …)")
    unit = {"m": "minutes", "h": "hours", "d": "days"}[match.group(2)]
    return timedelta(**{unit: int(match.group(1))})


def expiry_for(cfg: Any, ttl: Optional[str], now: Optional[datetime] = None) -> Optional[datetime]:
    text = (ttl or cfg.sharing.default_ttl or "7d").strip().lower()
    if text == "never":
        if not cfg.sharing.allow_no_expiry:
            raise ShareError("Links must expire (sharing.allow_no_expiry is off)")
        return None
    delta = parse_ttl(text)
    longest = parse_ttl(cfg.sharing.max_ttl or "90d")
    if delta > longest:
        raise ShareError(f"The longest lifetime allowed is {cfg.sharing.max_ttl}")
    return (now or _now()) + delta


def state_of(row: PortalShare, now: Optional[datetime] = None) -> str:
    """active | locked | revoked | expired | burnt"""
    now = now or _now()
    if row.revoked_at is not None:
        return "revoked"
    if row.expires_at is not None and row.expires_at <= now:
        return "expired"
    if row.max_opens is not None and row.opens >= row.max_opens:
        return "burnt"
    if row.failed_total >= LOCK_AFTER:
        return "locked"
    return "active"


def view(row: PortalShare) -> dict[str, Any]:
    """What the owner sees; no secrets."""
    return {
        "id": row.id,
        "kind": row.kind,
        "ref": row.ref,
        "title": row.title,
        "mode": row.mode,
        "options": row.options or {},
        "has_password": bool(row.password_hash),
        "state": state_of(row),
        "created_at": _iso(row.created_at),
        "expires_at": _iso(row.expires_at),
        "max_opens": row.max_opens,
        "opens": row.opens,
        "failed_total": row.failed_total,
        "revoked_reason": row.revoked_reason,
        "last_opened_at": _iso(row.last_opened_at),
    }


# ── frozen assets ────────────────────────────────────────────────────────────


def shares_dir(cfg: Any) -> Path:
    return state_dir_of(cfg) / "shares"


def _freeze(cfg: Any, share_id: str, doc: dict[str, Any]) -> dict[str, Any]:
    """Copy the document's assets next to the database, out of the synced vault."""
    frozen = copy.deepcopy(doc)
    if not frozen["assets"]:
        return frozen
    folder = shares_dir(cfg) / share_id
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    store = share_docs._store(cfg)
    for asset in frozen["assets"]:
        key = asset["src"].get("vault")
        if key:
            data = store.read_bytes(key)
            (folder / asset["id"]).write_bytes(data)
            asset["size"] = len(data)
            asset["src"] = {"file": asset["id"]}
    return frozen


def _drop_assets(cfg: Any, share_id: str) -> None:
    shutil.rmtree(shares_dir(cfg) / share_id, ignore_errors=True)


# ── owner ────────────────────────────────────────────────────────────────────


def _build(cfg: Any, kind: str, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    try:
        return share_docs.build(cfg, kind, ref, options)
    except share_docs.SourceGone as exc:
        raise ShareError("Nothing to share: it no longer exists", status_code=404) from exc
    except share_docs.NotShareable as exc:
        raise ShareError(str(exc)) from exc


def preview(cfg: Any, kind: str, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    _require_enabled(cfg)
    doc = _build(cfg, kind, ref, options)
    return {"doc": share_docs.public_doc(doc), "warnings": share_docs.warnings_for(doc)}


def _password_for(cfg: Any, mode: Optional[str], password: Optional[str]) -> Optional[str]:
    mode = mode or ("generate" if cfg.sharing.default_password else "none")
    if mode == "none":
        return None
    if mode == "generate":
        return generate_password()
    if mode == "custom":
        if len(password or "") < MIN_PASSWORD:
            raise ShareError(f"A password needs at least {MIN_PASSWORD} characters")
        return password
    raise ShareError(f"Unknown password mode: {mode!r}")


def public_base(cfg: Any) -> str:
    """Pawn's public address, whether or not it was entered with ``/portal``."""
    url = getattr(getattr(cfg, "sharing", None), "public_url", "") or ""
    return url.strip().rstrip("/").removesuffix("/portal").rstrip("/")


def link_of(cfg: Any, token: str) -> dict[str, str]:
    path = f"/s#{token}"
    base = public_base(cfg)
    return {"path": path, "link": base + path if base else ""}


def create(
    cfg: Any,
    *,
    kind: str,
    ref: str,
    ttl: Optional[str] = None,
    mode: str = "frozen",
    password_mode: Optional[str] = None,
    password: Optional[str] = None,
    max_opens: Optional[int] = None,
    options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    _require_enabled(cfg)
    if mode not in MODES:
        raise ShareError(f"Unknown mode: {mode!r}")
    if max_opens is not None and max_opens < 1:
        raise ShareError("Burn after needs at least one open")
    now = _now()
    expires = expiry_for(cfg, ttl, now)
    secret = _password_for(cfg, password_mode, password)
    options = dict(options or {})
    doc = _build(cfg, kind, ref, options)
    token = secrets.token_urlsafe(32)
    share_id = uuid.uuid4().hex
    row = PortalShare(
        id=share_id,
        kind=kind,
        ref=ref,
        title=doc["title"][:300],
        token_hash=token_hash(token),
        mode=mode,
        options=options,
        password_hash=hash_password(secret) if secret else None,
        grant_key=secrets.token_hex(32),
        snapshot=_freeze(cfg, share_id, doc) if mode == "frozen" else None,
        created_at=now,
        expires_at=expires,
        max_opens=max_opens,
        opens=0,
        failed_total=0,
    )
    try:
        with _get_session(cfg.db_dsn) as db:
            db.add(row)
            db.flush()
            out = view(row)
    except Exception:
        _drop_assets(cfg, share_id)
        raise
    return {"share": out, "password": secret, **link_of(cfg, token)}


def list_shares(cfg: Any, *, kind: str = "", ref: str = "") -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        stmt = select(PortalShare).order_by(PortalShare.created_at.desc())
        if kind:
            stmt = stmt.where(PortalShare.kind == kind)
        if ref:
            stmt = stmt.where(PortalShare.ref == ref)
        return [view(r) for r in db.scalars(stmt)]


def _row(db: Any, share_id: str) -> PortalShare:
    row = db.get(PortalShare, share_id)
    if row is None:
        raise ShareError("No such share", status_code=404)
    return row


def _live_row(db: Any, share_id: str) -> PortalShare:
    row = _row(db, share_id)
    if state_of(row) in ("revoked", "expired"):
        raise ShareError("This share is over; create a new one", status_code=409)
    return row


def patch(
    cfg: Any,
    share_id: str,
    *,
    ttl: Optional[str] = None,
    mode: Optional[str] = None,
    password_mode: Optional[str] = None,
    password: Optional[str] = None,
    unlock: bool = False,
) -> dict[str, Any]:
    _require_enabled(cfg)
    secret: Optional[str] = None
    with _get_session(cfg.db_dsn) as db:
        row = _live_row(db, share_id)
        if ttl:
            row.expires_at = expiry_for(cfg, ttl)
        if password_mode:
            secret = _password_for(cfg, password_mode, password)
            row.password_hash = hash_password(secret) if secret else None
            row.grant_key = secrets.token_hex(32)
            row.failed_total = 0
        if unlock:
            row.failed_total = 0
        if mode and mode != row.mode:
            if mode not in MODES:
                raise ShareError(f"Unknown mode: {mode!r}")
            if mode == "frozen":
                doc = _build(cfg, row.kind, row.ref, row.options or {})
                row.snapshot = _freeze(cfg, row.id, doc)
            else:
                row.snapshot = None
                _drop_assets(cfg, row.id)
            row.mode = mode
        db.flush()
        return {"share": view(row), "password": secret}


def reissue(cfg: Any, share_id: str) -> dict[str, Any]:
    """A new link for the same share; the old one stops working."""
    _require_enabled(cfg)
    token = secrets.token_urlsafe(32)
    with _get_session(cfg.db_dsn) as db:
        row = _live_row(db, share_id)
        row.token_hash = token_hash(token)
        row.grant_key = secrets.token_hex(32)
        db.flush()
        out = view(row)
    return {"share": out, "password": None, **link_of(cfg, token)}


def _end(row: PortalShare, reason: str, now: datetime) -> None:
    row.revoked_at = row.revoked_at or now
    row.revoked_reason = row.revoked_reason or reason
    row.grant_key = secrets.token_hex(32)
    row.snapshot = None


def revoke(cfg: Any, share_id: str, *, reason: str = "revoked") -> dict[str, Any]:
    with _get_session(cfg.db_dsn) as db:
        row = _row(db, share_id)
        _end(row, reason, _now())
        db.flush()
        out = view(row)
    _drop_assets(cfg, share_id)
    return out


def _revoke_where(cfg: Any, reason: str, *where: Any) -> int:
    ids: list[str] = []
    now = _now()
    with _get_session(cfg.db_dsn) as db:
        for row in db.scalars(select(PortalShare).where(PortalShare.revoked_at.is_(None), *where)):
            _end(row, reason, now)
            ids.append(row.id)
    for share_id in ids:
        _drop_assets(cfg, share_id)
    return len(ids)


def revoke_all(cfg: Any) -> int:
    return _revoke_where(cfg, "burn all")


def revoke_source(cfg: Any, kind: str, ref: str, *, reason: str = "source removed") -> int:
    """Called when the shared thing is deleted, moved or trashed. Never raises:
    the delete must go through, and every open re-checks the source anyway."""
    try:
        return _revoke_where(cfg, reason, PortalShare.kind == kind, PortalShare.ref == ref)
    except Exception:  # noqa: BLE001
        logger.warning("could not revoke shares of %s %s", kind, ref, exc_info=True)
        return 0


def revoke_sources(cfg: Any, kind: str, refs: list[str]) -> int:
    """:func:`revoke_source` for many things at once (a folder)."""
    try:
        return _revoke_where(
            cfg, "source removed", PortalShare.kind == kind, PortalShare.ref.in_(refs)
        )
    except Exception:  # noqa: BLE001
        logger.warning("could not revoke shares of %d %ss", len(refs), kind, exc_info=True)
        return 0


def access_log(cfg: Any, share_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with _get_session(cfg.db_dsn) as db:
        _row(db, share_id)
        rows = db.scalars(
            select(PortalShareAccess)
            .where(PortalShareAccess.share_id == share_id)
            .order_by(PortalShareAccess.at.desc())
            .limit(limit)
        )
        return [
            {"at": _iso(r.at), "ip": r.ip, "user_agent": r.user_agent, "outcome": r.outcome}
            for r in rows
        ]


# ── public ───────────────────────────────────────────────────────────────────


def _log(db: Any, share_id: str, ip: str, user_agent: str, outcome: str) -> None:
    db.add(
        PortalShareAccess(
            id=uuid.uuid4().hex,
            share_id=share_id,
            at=_now(),
            ip=ip[:64],
            user_agent=user_agent[:300],
            outcome=outcome,
        )
    )


def _refuse(state: str) -> ShareError:
    if state == "locked":
        return ShareError("Locked after too many wrong passwords", status_code=423, reason=state)
    return ShareError("This link is no longer available", status_code=410, reason=state)


def _check_source(cfg: Any, share_id: str, kind: str, ref: str) -> None:
    try:
        there = share_docs.source_exists(cfg, kind, ref)
    except Exception as exc:  # noqa: BLE001 - storage trouble must not revoke
        logger.warning("share %s: source check failed", share_id, exc_info=True)
        raise ShareError("Try again later", status_code=503, reason="unavailable") from exc
    if not there:
        revoke(cfg, share_id, reason="source removed")
        raise _refuse("revoked")


def _asset_urls(row_id: str, grant_key: str, assets: list[dict], exp: int) -> list[dict]:
    out = []
    for asset in assets:
        sig = _sign(grant_key, "asset", row_id, asset["id"], exp)
        url = f"/v1/share/asset/{row_id}/{asset['id']}?exp={exp}&sig={sig}"
        out.append({**{k: v for k, v in asset.items() if k != "src"}, "url": url})
    return out


def _document(cfg: Any, row: PortalShare) -> dict[str, Any]:
    if row.mode == "frozen":
        if row.snapshot is None:
            raise _refuse("revoked")
        return row.snapshot
    try:
        return share_docs.build(cfg, row.kind, row.ref, row.options or {})
    except (share_docs.SourceGone, share_docs.NotShareable) as exc:
        raise _refuse("revoked") from exc


def _payload(cfg: Any, row: PortalShare) -> dict[str, Any]:
    grant, exp = make_grant(row)
    doc = _document(cfg, row)
    return {
        "doc": {**doc, "assets": _asset_urls(row.id, row.grant_key, doc["assets"], exp)},
        "grant": grant,
        "grant_expires": exp,
        "mode": row.mode,
        "expires_at": _iso(row.expires_at),
        "opens_left": None if row.max_opens is None else max(0, row.max_opens - row.opens),
    }


def open_share(
    cfg: Any, token: str, password: Optional[str], *, ip: str = "", user_agent: str = ""
) -> dict[str, Any]:
    _require_enabled(cfg)
    digest = token_hash(token)
    with _get_session(cfg.db_dsn) as db:
        found = db.scalar(select(PortalShare.id).where(PortalShare.token_hash == digest))
    if found is None:
        raise ShareError("Unknown link", status_code=404, reason="unknown")

    with _locks_guard:
        lock = _locks.setdefault(found, threading.Lock())
    # One attempt at a time per share, so parallel guesses cannot outrun the limits.
    with lock:
        refusal: Optional[ShareError] = None
        with _get_session(cfg.db_dsn) as db:
            row = _row(db, found)
            state = state_of(row)
            if state != "active":
                _log(db, row.id, ip, user_agent, state)
                refusal = _refuse(state)
            elif row.password_hash:
                recent = db.scalar(
                    select(func.count())
                    .select_from(PortalShareAccess)
                    .where(
                        PortalShareAccess.share_id == row.id,
                        PortalShareAccess.ip == ip[:64],
                        PortalShareAccess.outcome == "bad_password",
                        PortalShareAccess.at > _now() - IP_WINDOW,
                    )
                )
                if not password:
                    refusal = ShareError(
                        "Password required", status_code=403, reason="password_required"
                    )
                elif int(recent or 0) >= IP_FAILS:
                    refusal = ShareError(
                        "Too many tries; wait 15 minutes", status_code=429, reason="slow_down"
                    )
                elif not password_ok(password, row.password_hash):
                    row.failed_total += 1
                    _log(db, row.id, ip, user_agent, "bad_password")
                    refusal = ShareError("Wrong password", status_code=403, reason="bad_password")
            kind, ref = row.kind, row.ref
        # Raised outside the session so the log and counter are committed.
        if refusal is not None:
            raise refusal

        _check_source(cfg, found, kind, ref)
        with _get_session(cfg.db_dsn) as db:
            row = _row(db, found)
            payload = _payload(cfg, row)
            counted = db.execute(
                update(PortalShare)
                .where(
                    PortalShare.id == found,
                    PortalShare.revoked_at.is_(None),
                    (PortalShare.max_opens.is_(None)) | (PortalShare.opens < PortalShare.max_opens),
                )
                .values(opens=PortalShare.opens + 1, last_opened_at=_now())
            )
            if not counted.rowcount:
                raise _refuse("burnt")
            _log(db, found, ip, user_agent, "opened")
            if payload["opens_left"] is not None:
                payload["opens_left"] = max(0, payload["opens_left"] - 1)
        return payload


def _granted(db: Any, share_id: str, exp: Any, check: str, signature: str) -> PortalShare:
    """The share behind a grant or asset URL, if it is still good."""
    row = db.get(PortalShare, share_id)
    try:
        expires = int(exp)
    except (TypeError, ValueError):
        expires = 0
    if (
        row is None
        or expires < int(time.time())
        or not hmac.compare_digest(_sign(row.grant_key, *check.split("|"), expires), signature)
    ):
        raise ShareError("Open the link again", status_code=403, reason="grant")
    # A burnt share still serves the pages that opened it, until the grant ends.
    if state_of(row) in ("revoked", "expired"):
        raise _refuse(state_of(row))
    return row


def refresh(cfg: Any, grant: str) -> dict[str, Any]:
    """The current document for a page that is already open (live shares)."""
    _require_enabled(cfg)
    try:
        share_id, exp, signature = grant.split(".")
    except ValueError as exc:
        raise ShareError("Open the link again", status_code=403, reason="grant") from exc
    with _get_session(cfg.db_dsn) as db:
        row = _granted(db, share_id, exp, f"grant|{share_id}", signature)
        kind, ref = row.kind, row.ref
    _check_source(cfg, share_id, kind, ref)
    with _get_session(cfg.db_dsn) as db:
        row = _row(db, share_id)
        payload = _payload(cfg, row)
        # A refresh must not extend access: keep the original grant.
        payload["grant"], payload["grant_expires"] = grant, int(exp)
        payload["doc"]["assets"] = _asset_urls(
            row.id, row.grant_key, _document(cfg, row)["assets"], int(exp)
        )
        return payload


def open_asset(
    cfg: Any, share_id: str, asset_id: str, exp: Any, sig: str, range_header: Optional[str]
) -> tuple[int, dict[str, str], str, Iterator[bytes]]:
    from pawn_server.core.sessions_api import SessionsApiError, parse_byte_range  # noqa: PLC0415

    _require_enabled(cfg)
    with _get_session(cfg.db_dsn) as db:
        row = _granted(db, share_id, exp, f"asset|{share_id}|{asset_id}", sig or "")
        asset = next((a for a in _document(cfg, row)["assets"] if a["id"] == asset_id), None)
    if asset is None:
        raise ShareError("No such file", status_code=404)

    source = asset["src"]
    store = None
    if "file" in source:
        path = shares_dir(cfg) / share_id / asset_id
        if not path.is_file():
            raise ShareError("No such file", status_code=404)
        size = path.stat().st_size
    else:
        store = share_docs._store(cfg)
        stat = store.stat(source["vault"])
        if stat is None:
            raise ShareError("No such file", status_code=404)
        size = int(stat.size)
    try:
        span = parse_byte_range(range_header, size)
    except SessionsApiError as exc:
        raise ShareError(str(exc), status_code=416) from exc
    start, end = span if span is not None else (0, max(0, size - 1))
    length = end - start + 1 if size else 0

    def chunks() -> Iterator[bytes]:
        if not length:
            return
        if store is None:
            with open(shares_dir(cfg) / share_id / asset_id, "rb") as handle:
                handle.seek(start)
                left = length
                while left > 0:
                    block = handle.read(min(65536, left))
                    if not block:
                        return
                    left -= len(block)
                    yield block
            return
        body = store.open_range(source["vault"], start, end)
        try:
            while block := body.read(65536):
                yield block
        finally:
            close = getattr(body, "close", None)
            if close is not None:
                close()

    mime = asset.get("mime") or ""
    safe = mime in share_docs.INLINE_MIME or mime.startswith("audio/")
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", str(asset.get("name") or "file"))
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
        "Content-Disposition": f'{"inline" if safe else "attachment"}; filename="{name}"',
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
        "Referrer-Policy": "no-referrer",
    }
    status = 200
    if span is not None:
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return status, headers, mime if safe else "application/octet-stream", chunks()


# ── upkeep ───────────────────────────────────────────────────────────────────


def purge(cfg: Any, *, now: Optional[datetime] = None) -> int:
    """Forget the content of shares that are over and old access rows."""
    now = now or _now()
    ids: list[str] = []
    with _get_session(cfg.db_dsn) as db:
        for row in db.scalars(select(PortalShare)):
            state = state_of(row, now)
            if state not in ("expired", "burnt"):
                continue
            if state == "burnt" and row.last_opened_at is not None:
                if row.last_opened_at + timedelta(seconds=GRANT_TTL_S) > now:
                    continue  # the last reader may still be loading files
            if row.snapshot is not None or (shares_dir(cfg) / row.id).exists():
                row.snapshot = None
                ids.append(row.id)
        days = int(getattr(cfg.sharing, "access_log_days", 0) or 0)
        if days > 0:
            db.execute(
                delete(PortalShareAccess).where(PortalShareAccess.at < now - timedelta(days=days))
            )
    for share_id in ids:
        _drop_assets(cfg, share_id)
    return len(ids)


async def run_share_loop(cfg: Any) -> None:
    while True:
        try:
            await asyncio.to_thread(purge, cfg)
        except Exception:  # noqa: BLE001
            logger.warning("share purge failed", exc_info=True)
        await asyncio.sleep(PURGE_INTERVAL_S)
