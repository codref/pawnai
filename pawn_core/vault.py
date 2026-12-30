"""S3-backed Markdown vault store.

Pawn treats the vault as a flat keyspace of Markdown files under an optional
prefix. Obsidian Sync Engine (or any sync) keeps device copies in sync; this
module is the only way Pawn reads and writes the bucket.

Write guards (enforced here, not left to the model):
- Never touch ``.obsidian/``.
- Free write under ``agent_root`` (default ``Pawn/``).
- Outside the agent root, require frontmatter ``pawn: editable``.

Those two root rules bind the agent. Actions the user takes in the portal run
inside :func:`user_writes` and may touch the whole vault.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import boto3
import yaml
from botocore.client import BaseClient
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

# Sync Engine "asymmetric storage" keys: root id 00000, then optional folder id.
_ASYMMETRIC_ROOT_KEY_RE = re.compile(r"^00000[^/~]{0,5}~[^/]+$")
_ASYMMETRIC_CACHE_TTL = 60.0

ASYMMETRIC_STORAGE_ERROR = (
    "the vault bucket uses Sync Engine asymmetric storage (keys like "
    "'00000~Welcome.md'), so notes Pawn writes would never appear in Obsidian. "
    "Turn off 'Asymmetric storage' in Sync Engine on every device, let it migrate, "
    "then retry."
)


# ── write listeners ──────────────────────────────────────────────────────────
# Called after every successful write/move/delete as ``fn(op, key, dst)`` with
# op in ``write|move|delete`` (``dst`` only for moves). Used by
# ``pawn_agent/core/run_writes.py`` to journal what an agent turn wrote. A
# listener error is logged and never reaches the caller.

WriteListener = Callable[[str, str, Optional[str]], None]
_write_listeners: list[WriteListener] = []
_quiet = threading.local()


def add_write_listener(fn: WriteListener) -> None:
    """Register *fn* once (idempotent)."""
    if fn not in _write_listeners:
        _write_listeners.append(fn)


def remove_write_listener(fn: WriteListener) -> None:
    if fn in _write_listeners:
        _write_listeners.remove(fn)


def _emit_write(op: str, key: str, dst: Optional[str] = None) -> None:
    if getattr(_quiet, "depth", 0):
        return
    for fn in list(_write_listeners):
        try:
            fn(op, key, dst)
        except Exception:  # noqa: BLE001 - listeners never fail a write
            logger.exception("vault write listener failed for %r", key)


class VaultError(Exception):
    """Base error for vault operations."""


class VaultWriteDenied(VaultError):
    """Raised when a write violates vault guards."""


class VaultConflict(VaultError):
    """Raised when an ETag-checked write sees a mismatched remote object."""


class VaultNotFound(VaultError):
    """Raised when a key does not exist."""


@dataclass
class VaultStat:
    """Metadata for one vault object."""

    key: str
    etag: str
    size: int
    last_modified: Optional[datetime] = None


def normalize_vault_key(path: str) -> str:
    """Normalize to a forward-slash key without a leading slash."""
    key = (path or "").replace("\\", "/").strip()
    while "//" in key:
        key = key.replace("//", "/")
    return key.lstrip("/")


def is_obsidian_meta(key: str) -> bool:
    """True when *key* is under ``.obsidian/``."""
    k = normalize_vault_key(key)
    return k == ".obsidian" or k.startswith(".obsidian/")


# Notes encrypted in the browser (docs/PORTAL.md#encrypted-notes). The suffix is
# not ``.md`` on purpose: every Markdown reader (scanner, note tools, Obsidian)
# skips these keys.
ENCRYPTED_SUFFIX = ".md.enc"
ENCRYPTED_MARK = "pawn-note"
_ENVELOPE_FIELDS = ("salt", "iv", "ct")


def is_encrypted_key(key: str) -> bool:
    """True for a note stored as a client-side encrypted envelope."""
    return normalize_vault_key(key).lower().endswith(ENCRYPTED_SUFFIX)


# Notes with one writer. ``Self.md`` and ``Self/`` belong to the agent
# (pawn_agent/core/self_space.py): nobody else writes them, the portal included.
# Keys added by :func:`protect_key` are closed only in this process (CliTools
# close "About me.md", so note_write cannot rewrite the user's profile).
_owner: contextvars.ContextVar[bool] = contextvars.ContextVar("vault_owner_writes", default=False)
_protected: set[str] = set()


@contextlib.contextmanager
def owner_writes() -> Iterator[None]:
    """Writes inside may touch single-writer notes (only their own module uses this)."""
    token = _owner.set(True)
    try:
        yield
    finally:
        _owner.reset(token)


# The user's own actions (portal uploads, edits, folder operations).
_user: contextvars.ContextVar[bool] = contextvars.ContextVar("vault_user_writes", default=False)


@contextlib.contextmanager
def user_writes() -> Iterator[None]:
    """Writes inside come from the user, who is not limited to the agent root.

    Only for code that runs a direct user action (a portal route). Never open
    it around an agent turn or a background job. Worker threads need the
    context copied (``asyncio.to_thread`` does; a plain executor does not).
    ``.obsidian/`` and the agent's own space stay closed.
    """
    token = _user.set(True)
    try:
        yield
    finally:
        _user.reset(token)


def protect_key(relative: str) -> None:
    """Close ``{agent_root}/{relative}`` to ordinary writes in this process."""
    _protected.add(normalize_vault_key(relative).lower())


def is_self_key(key: str, agent_root: str = "Pawn") -> bool:
    """True for the agent's own space: ``{agent_root}/Self.md`` and ``Self/``."""
    k = normalize_vault_key(key).lower()
    root = (normalize_vault_key(agent_root).rstrip("/") or "Pawn").lower()
    return k == f"{root}/self.md" or k.startswith(f"{root}/self/")


def _assert_owner(key: str, agent_root: str) -> None:
    if _owner.get():
        return
    if is_self_key(key, agent_root):
        raise VaultWriteDenied(
            f"{key!r} is the agent's own space: you can read it, and reset it in Settings"
        )
    root = (normalize_vault_key(agent_root).rstrip("/") or "Pawn").lower()
    if normalize_vault_key(key).lower().removeprefix(f"{root}/") in _protected:
        raise VaultWriteDenied(f"{key!r} has its own tool: use about_me")


def is_encrypted_envelope(text: str) -> bool:
    """True when *text* is an envelope written by the portal's ``noteCrypto``."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("enc") != ENCRYPTED_MARK:
        return False
    if set(data) - {"enc", "v", "kdf", "iter", *_ENVELOPE_FIELDS}:
        return False
    return all(isinstance(data.get(f), str) and data[f] for f in _ENVELOPE_FIELDS)


def is_under_agent_root(key: str, agent_root: str = "Pawn") -> bool:
    """True when *key* is the agent root or a descendant."""
    root = normalize_vault_key(agent_root).rstrip("/")
    k = normalize_vault_key(key)
    if not root:
        return True
    return k == root or k.startswith(root + "/")


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Return ``(frontmatter_dict, body)``. Empty dict when no YAML fence."""
    if not text:
        return {}, ""
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    raw = match.group(1)
    body = text[match.end() :]
    try:
        meta = yaml.safe_load(raw) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, body


def dump_frontmatter(meta: dict[str, Any], body: str) -> str:
    """Serialize YAML frontmatter plus *body*."""
    if not meta:
        return body if body.endswith("\n") or not body else body + "\n"
    dumped = yaml.safe_dump(
        meta,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    ).rstrip()
    body_text = body if not body or body.startswith("\n") else "\n" + body
    if body_text and not body_text.endswith("\n"):
        body_text += "\n"
    return f"---\n{dumped}\n---\n{body_text}"


def _strip_etag(value: Optional[str]) -> str:
    if not value:
        return ""
    return value.strip().strip('"')


class VaultStore:
    """Read/write Markdown notes in an S3 bucket prefix."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "",
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        region: Optional[str] = None,
        path_style: bool = True,
        verify_ssl: bool = True,
        agent_root: str = "Pawn",
        client: Optional[BaseClient] = None,
    ) -> None:
        if not bucket and client is None:
            raise VaultError("vault.s3.bucket is required")
        self.bucket = bucket
        self.prefix = normalize_vault_key(prefix)
        if self.prefix and not self.prefix.endswith("/"):
            # Keep prefix as a directory-like string without forcing trailing
            # slash into relative keys; applied only in _full_key.
            pass
        self.agent_root = normalize_vault_key(agent_root).rstrip("/") or "Pawn"
        self._asymmetric_probe: Optional[tuple[float, bool]] = None
        # Folder markers this process has already seen or created.
        self._folder_markers: set[str] = set()
        if client is not None:
            self._client = client
        else:
            session_kwargs: dict[str, Any] = {}
            if access_key and secret_key:
                session_kwargs["aws_access_key_id"] = access_key
                session_kwargs["aws_secret_access_key"] = secret_key
            if region:
                session_kwargs["region_name"] = region
            session = boto3.session.Session(**session_kwargs)
            self._client = session.client(
                "s3",
                endpoint_url=endpoint_url,
                verify=verify_ssl,
                config=BotoConfig(s3={"addressing_style": "path" if path_style else "virtual"}),
            )

    def _full_key(self, key: str) -> str:
        rel = normalize_vault_key(key)
        if not self.prefix:
            return rel
        prefix = self.prefix.rstrip("/")
        return f"{prefix}/{rel}" if rel else prefix

    def assert_writable(
        self,
        key: str,
        *,
        existing_body: Optional[str] = None,
        new_body: Optional[str] = None,
    ) -> None:
        """Raise :class:`VaultWriteDenied` when *key* may not be written."""
        k = normalize_vault_key(key)
        if not k:
            raise VaultWriteDenied("empty vault key")
        _assert_owner(k, self.agent_root)
        if is_obsidian_meta(k):
            raise VaultWriteDenied("writes under .obsidian/ are forbidden")
        if _user.get() or is_under_agent_root(k, self.agent_root):
            return
        body = existing_body
        if body is None and new_body is not None:
            body = new_body
        if body is None:
            try:
                body = self.read(k)
            except VaultNotFound:
                body = ""
            except VaultError:
                body = ""
        meta, _ = parse_frontmatter(body or "")
        pawn = meta.get("pawn")
        if pawn == "editable" or pawn is True:
            return
        raise VaultWriteDenied(f"{k!r} is outside {self.agent_root}/ and lacks pawn: editable")

    def assert_tree(self, key: str, action: str = "writes") -> None:
        """Raise unless the caller may change *key* whatever its content is:
        the agent under its root, the user anywhere but ``.obsidian/``."""
        k = normalize_vault_key(key)
        _assert_owner(k, self.agent_root)
        if not k or is_obsidian_meta(k):
            raise VaultWriteDenied(f"{action} are not allowed here: {k!r}")
        if not _user.get() and not is_under_agent_root(k, self.agent_root):
            raise VaultWriteDenied(f"{action} are only allowed under {self.agent_root}/: {k!r}")

    def read(self, key: str) -> str:
        """Return object body as UTF-8 text."""
        full = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise VaultNotFound(normalize_vault_key(key)) from exc
            raise VaultError(f"read failed for {key!r}: {exc}") from exc
        raw = resp["Body"].read()
        return raw.decode("utf-8")

    def read_bytes(self, key: str) -> bytes:
        """Return an object body as raw bytes (audio capture, attachments)."""
        full = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise VaultNotFound(normalize_vault_key(key)) from exc
            raise VaultError(f"read failed for {key!r}: {exc}") from exc
        return bytes(resp["Body"].read())

    def open_range(self, key: str, start: int, end: int) -> Any:
        """A streaming body for bytes ``start..end`` (inclusive) of ``key``.

        Returns the botocore body (``read`` / ``iter_chunks``) so large
        media is never held in memory."""
        full = self._full_key(key)
        try:
            resp = self._client.get_object(
                Bucket=self.bucket, Key=full, Range=f"bytes={int(start)}-{int(end)}"
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise VaultNotFound(normalize_vault_key(key)) from exc
            raise VaultError(f"read failed for {key!r}: {exc}") from exc
        return resp["Body"]

    def exists(self, key: str) -> bool:
        return self.stat(key) is not None

    def stat(self, key: str) -> Optional[VaultStat]:
        full = self._full_key(key)
        try:
            resp = self._client.head_object(Bucket=self.bucket, Key=full)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound", "405", "403"}:
                # Some providers return 403/405 for missing keys on HEAD.
                if code in {"404", "NoSuchKey", "NotFound"}:
                    return None
                # Fall through: treat ambiguous as missing only when listed.
                return None
            raise VaultError(f"stat failed for {key!r}: {exc}") from exc
        return VaultStat(
            key=normalize_vault_key(key),
            etag=_strip_etag(resp.get("ETag")),
            size=int(resp.get("ContentLength") or 0),
            last_modified=resp.get("LastModified"),
        )

    def uses_asymmetric_storage(self) -> bool:
        """True when the prefix root holds Sync Engine asymmetric keys (cached briefly)."""
        now = time.monotonic()
        cached = self._asymmetric_probe
        if cached is not None and now - cached[0] < _ASYMMETRIC_CACHE_TTL:
            return cached[1]
        root = self.prefix.rstrip("/")
        list_prefix = f"{root}/" if root else ""
        found = False
        try:
            resp = self._client.list_objects_v2(
                Bucket=self.bucket, Prefix=list_prefix, Delimiter="/", MaxKeys=1000
            )
            for obj in resp.get("Contents") or []:
                rel = str(obj.get("Key", ""))[len(list_prefix) :]
                if _ASYMMETRIC_ROOT_KEY_RE.match(rel):
                    found = True
                    break
        except Exception as exc:  # noqa: BLE001 - detection is best effort
            logger.debug("asymmetric storage probe failed: %s", exc)
        self._asymmetric_probe = (now, found)
        if found:
            logger.error("vault %s/%s: %s", self.bucket, root, ASYMMETRIC_STORAGE_ERROR)
        return found

    def _assert_plain_layout(self) -> None:
        if self.uses_asymmetric_storage():
            raise VaultError(ASYMMETRIC_STORAGE_ERROR)

    def _ensure_folder_markers(self, key: str) -> None:
        """Best-effort zero-byte ``folder/`` markers for Sync Engine."""
        parts = normalize_vault_key(key).split("/")
        if len(parts) < 2:
            return
        for i in range(1, len(parts)):
            folder = "/".join(parts[:i]) + "/"
            if folder in self._folder_markers:
                continue
            full = self._full_key(folder)
            try:
                self._client.head_object(Bucket=self.bucket, Key=full)
                self._folder_markers.add(folder)
            except ClientError:
                try:
                    self._client.put_object(
                        Bucket=self.bucket,
                        Key=full,
                        Body=b"",
                        ContentType="application/x-directory",
                    )
                    self._folder_markers.add(folder)
                except ClientError as exc:
                    logger.debug("folder marker %s skipped: %s", folder, exc)

    def write(
        self,
        key: str,
        body: str,
        *,
        content_type: str = "text/markdown; charset=utf-8",
        skip_guards: bool = False,
    ) -> VaultStat:
        """Put *body* at *key*. Returns the resulting :class:`VaultStat`."""
        k = normalize_vault_key(key)
        _assert_owner(k, self.agent_root)
        if is_encrypted_key(k) and not is_encrypted_envelope(body):
            raise VaultWriteDenied(f"{k!r} is an encrypted note: only the portal can write it")
        if not skip_guards:
            existing: Optional[str] = None
            # The old body only matters for the frontmatter guard outside the
            # agent root; reading it on every save doubled the latency.
            if not is_under_agent_root(k, self.agent_root) and self.exists(k):
                try:
                    existing = self.read(k)
                except VaultError:
                    existing = None
            self.assert_writable(k, existing_body=existing, new_body=body)
        self._assert_plain_layout()
        self._ensure_folder_markers(k)
        full = self._full_key(k)
        data = body.encode("utf-8")
        try:
            resp = self._client.put_object(
                Bucket=self.bucket,
                Key=full,
                Body=data,
                ContentType=content_type,
            )
        except ClientError as exc:
            raise VaultError(f"write failed for {k!r}: {exc}") from exc
        _emit_write("write", k)
        etag = _strip_etag(resp.get("ETag"))
        if not etag:
            st = self.stat(k)
            if st is not None:
                return st
        return VaultStat(key=k, etag=etag, size=len(data))

    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> VaultStat:
        """Put binary *data* at *key* (attachments). See :meth:`assert_tree`."""
        k = normalize_vault_key(key)
        self.assert_tree(k, "binary writes")
        if is_encrypted_key(k) and not is_encrypted_envelope(data.decode("utf-8", "replace")):
            raise VaultWriteDenied(f"{k!r} is an encrypted note: only the portal can write it")
        self._assert_plain_layout()
        self._ensure_folder_markers(k)
        try:
            resp = self._client.put_object(
                Bucket=self.bucket,
                Key=self._full_key(k),
                Body=data,
                ContentType=content_type,
            )
        except ClientError as exc:
            raise VaultError(f"write failed for {k!r}: {exc}") from exc
        _emit_write("write", k)
        return VaultStat(key=k, etag=_strip_etag(resp.get("ETag")), size=len(data))

    def write_file(
        self,
        key: str,
        path: str,
        *,
        content_type: str = "application/octet-stream",
    ) -> VaultStat:
        """Upload the local file at *path* to *key* (multipart for large files,
        never held in memory). See :meth:`assert_tree`."""
        import os  # noqa: PLC0415

        k = normalize_vault_key(key)
        self.assert_tree(k, "binary writes")
        if is_encrypted_key(k):
            raise VaultWriteDenied(f"{k!r} is an encrypted note: only the portal can write it")
        self._assert_plain_layout()
        self._ensure_folder_markers(k)
        try:
            self._client.upload_file(
                path, self.bucket, self._full_key(k), ExtraArgs={"ContentType": content_type}
            )
        except (ClientError, OSError) as exc:
            raise VaultError(f"write failed for {k!r}: {exc}") from exc
        _emit_write("write", k)
        st = self.stat(k)
        return st if st is not None else VaultStat(key=k, etag="", size=os.path.getsize(path))

    def write_if_unchanged(
        self,
        key: str,
        body: str,
        expected_etag: str,
        *,
        content_type: str = "text/markdown; charset=utf-8",
    ) -> VaultStat:
        """Write only when the current ETag matches *expected_etag*."""
        k = normalize_vault_key(key)
        current = self.stat(k)
        want = _strip_etag(expected_etag)
        have = current.etag if current else ""
        if want and have and want != have:
            raise VaultConflict(f"{k!r}: etag mismatch (expected {want!r}, have {have!r})")
        if want and current is None:
            raise VaultConflict(f"{k!r}: expected etag {want!r} but object missing")
        return self.write(k, body, content_type=content_type)

    def append(self, key: str, suffix: str) -> VaultStat:
        """Append *suffix* to an existing note (or create it)."""
        k = normalize_vault_key(key)
        try:
            existing = self.read(k)
        except VaultNotFound:
            existing = ""
        if existing and not existing.endswith("\n"):
            existing += "\n"
        return self.write(k, existing + suffix)

    def list(self, prefix: str = "", *, suffix: str = ".md") -> list[str]:
        """List relative vault keys under *prefix* (optional *suffix* filter)."""
        return [stat.key for stat in self.list_meta(prefix, suffix=suffix)]

    def list_meta(self, prefix: str = "", *, suffix: str = "") -> list[VaultStat]:
        """Like :meth:`list` but with etag, size and last-modified per key.

        Unlike :meth:`list`, *suffix* defaults to no filter.
        """
        return self.list_tree(prefix, suffix=suffix)[0]

    def list_tree(self, prefix: str = "", *, suffix: str = "") -> tuple[list[VaultStat], list[str]]:
        """``(files, folder markers)`` under *prefix*. Markers are the
        ``folder/`` objects, so folders without files are listed too."""
        rel_prefix = normalize_vault_key(prefix)
        full_prefix = self._full_key(rel_prefix)
        if rel_prefix and not full_prefix.endswith("/"):
            # Allow listing a folder by path without trailing slash.
            full_prefix = full_prefix + "/"
        stats: list[VaultStat] = []
        folders: list[str] = []
        token: Optional[str] = None
        vault_prefix = self.prefix.rstrip("/")
        while True:
            kwargs: dict[str, Any] = {
                "Bucket": self.bucket,
                "Prefix": full_prefix,
            }
            if token:
                kwargs["ContinuationToken"] = token
            try:
                resp = self._client.list_objects_v2(**kwargs)
            except ClientError as exc:
                raise VaultError(f"list failed for {prefix!r}: {exc}") from exc
            for item in resp.get("Contents") or []:
                full = item.get("Key") or ""
                if full.endswith("/"):
                    folder = full[len(vault_prefix) + 1 :] if vault_prefix else full
                    if folder.rstrip("/"):
                        folders.append(folder.rstrip("/"))
                    continue
                if vault_prefix and full.startswith(vault_prefix + "/"):
                    rel = full[len(vault_prefix) + 1 :]
                elif vault_prefix and full == vault_prefix:
                    continue
                else:
                    rel = full
                if suffix and not rel.endswith(suffix):
                    continue
                stats.append(
                    VaultStat(
                        key=rel,
                        etag=_strip_etag(item.get("ETag")),
                        size=int(item.get("Size") or 0),
                        last_modified=item.get("LastModified"),
                    )
                )
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return sorted(stats, key=lambda st: st.key), sorted(folders)

    def move(self, src: str, dst: str, *, overwrite: bool = False) -> VaultStat:
        """Move *src* to *dst* (copy then delete). Both keys must be writable.

        *src* follows :meth:`assert_tree` (the agent moves only its own files);
        *dst* follows the normal write guards.
        """
        s = normalize_vault_key(src)
        d = normalize_vault_key(dst)
        if not s or not d:
            raise VaultWriteDenied("empty vault key")
        if s == d:
            raise VaultError("source and destination are the same")
        self.assert_tree(s, "moves")
        if not overwrite and self.exists(d):
            raise VaultConflict(f"{d!r} already exists")
        if is_encrypted_key(s) and not is_encrypted_key(d):
            raise VaultWriteDenied(f"an encrypted note must keep its {ENCRYPTED_SUFFIX} name")
        data = self.read_bytes(s)
        _quiet.depth = getattr(_quiet, "depth", 0) + 1
        try:
            if d.endswith(".md"):
                stat = self.write(d, data.decode("utf-8"))
            else:
                stat = self.write_bytes(d, data)
            self.delete(s)
        finally:
            _quiet.depth -= 1
        _emit_write("move", s, d)
        return stat

    def delete(self, key: str) -> None:
        """Delete one key. See :meth:`assert_tree`."""
        k = normalize_vault_key(key)
        self.assert_tree(k, "deletes")
        full = self._full_key(k)
        try:
            self._client.delete_object(Bucket=self.bucket, Key=full)
        except ClientError as exc:
            raise VaultError(f"delete failed for {k!r}: {exc}") from exc
        _emit_write("delete", k)

    # ── folders ──────────────────────────────────────────────────────────────
    # S3 has no folders: one is a set of keys plus a zero-byte ``folder/`` marker.

    def _folder_objects(self, folder: str) -> list[str]:
        """Every key under *folder*, markers (trailing ``/``) included."""
        stats, markers = self.list_tree(folder)
        return [s.key for s in stats] + [m + "/" for m in markers]

    def _assert_folder(self, folder: str, action: str) -> None:
        if any(p in ("", ".", "..") or p != p.strip() for p in folder.split("/")):
            raise VaultWriteDenied(f"not a valid folder path: {folder!r}")
        # A path inside, so the closed folders themselves are covered too.
        self.assert_tree(f"{folder}/x", action)
        # Self.md and Self/ live in the agent root, so the root cannot go either.
        if folder.lower() == self.agent_root.lower() and action != "new folders":
            raise VaultWriteDenied(f"{self.agent_root}/ is Pawn's own folder and must stay")

    def _forget_markers(self, folder: str) -> None:
        gone = folder + "/"
        self._folder_markers = {m for m in self._folder_markers if not m.startswith(gone)}

    def make_folder(self, path: str) -> str:
        """Create an empty folder (and its parents). Returns its key."""
        folder = normalize_vault_key(path).rstrip("/")
        self._assert_folder(folder, "new folders")
        if self._folder_objects(folder) or self.exists(folder):
            raise VaultConflict(f"{folder!r} already exists")
        self._assert_plain_layout()
        self._forget_markers(folder)
        self._ensure_folder_markers(folder + "/x")
        if folder + "/" not in self._folder_markers:
            raise VaultError(f"could not create folder {folder!r}")
        return folder

    def move_folder(self, src: str, dst: str) -> list[tuple[str, str, str]]:
        """Rename or move a folder with everything in it.

        Returns ``(old key, new key, etag)`` per file. Nothing is deleted until
        every object is copied; a failed copy removes the copies.
        """
        s = normalize_vault_key(src).rstrip("/")
        d = normalize_vault_key(dst).rstrip("/")
        self._assert_folder(s, "folder moves")
        self._assert_folder(d, "folder moves")
        if d == s or d.startswith(s + "/"):
            raise VaultWriteDenied("a folder cannot be moved into itself")
        keys = self._folder_objects(s)
        if not keys:
            raise VaultNotFound(s)
        if self._folder_objects(d) or self.exists(d):
            raise VaultConflict(f"{d!r} already exists")
        self._assert_plain_layout()

        def _copy(key: str) -> tuple[str, str, str]:
            new = d + key[len(s) :]
            resp = self._client.copy_object(
                Bucket=self.bucket,
                Key=self._raw_key(new),
                CopySource={"Bucket": self.bucket, "Key": self._raw_key(key)},
            )
            return key, new, _strip_etag((resp.get("CopyObjectResult") or {}).get("ETag"))

        copied, error = self._each(_copy, keys)
        if error is not None:
            self._each(self._delete_raw, [new for _, new, _ in copied])
            raise VaultError(f"moving {s!r} failed, nothing was changed: {error}") from error
        _, error = self._each(self._delete_raw, keys)
        self._forget_markers(s)
        self._ensure_folder_markers(d + "/x")
        files = [row for row in copied if not row[0].endswith("/")]
        for old, new, _ in files:
            _emit_write("move", old, new)
        if error is not None:
            raise VaultError(f"{s!r} was copied to {d!r} but not fully removed: {error}")
        return files

    def delete_folder(self, path: str, *, recursive: bool = False) -> list[str]:
        """Delete a folder. One that holds files needs *recursive*. Returns the files."""
        folder = normalize_vault_key(path).rstrip("/")
        self._assert_folder(folder, "deletes")
        keys = self._folder_objects(folder)
        files = [k for k in keys if not k.endswith("/")]
        if files and not recursive:
            raise VaultConflict(f"{folder!r} holds {len(files)} file(s)")
        if not keys:
            raise VaultNotFound(folder)
        done, error = self._each(self._delete_raw, keys)
        self._forget_markers(folder)
        for key in done:
            if not key.endswith("/"):
                _emit_write("delete", key)
        if error is not None:
            raise VaultError(f"{folder!r} was only partly deleted: {error}") from error
        return files

    def _raw_key(self, key: str) -> str:
        """Full S3 key; unlike :meth:`_full_key` input is used as is."""
        prefix = self.prefix.rstrip("/")
        return f"{prefix}/{key}" if prefix else key

    def _delete_raw(self, key: str) -> str:
        self._client.delete_object(Bucket=self.bucket, Key=self._raw_key(key))
        return key

    @staticmethod
    def _each(fn: Callable[[str], Any], keys: Any) -> tuple[Any, Optional[Exception]]:
        """Run *fn* over *keys* in parallel: ``(results, first error)``."""
        done, error = [], None
        with ThreadPoolExecutor(max_workers=8) as pool:
            for future in [pool.submit(fn, k) for k in keys]:
                try:
                    done.append(future.result())
                except (ClientError, BotoCoreError) as exc:
                    error = error or exc
        return done, error


def resolve_path_template(
    template: str,
    *,
    agent_root: str = "Pawn",
    session_id: str = "",
    title: str = "",
    date: Optional[str] = None,
    task_id: str = "",
    now: Optional[datetime] = None,
) -> str:
    """Format a vault path template and normalize the result."""
    from datetime import timezone

    when = now or datetime.now(timezone.utc)
    date_str = date or when.strftime("%Y-%m-%d")
    rendered = template.format(
        agent_root=agent_root.rstrip("/"),
        session_id=session_id,
        title=title or session_id,
        date=date_str,
        year=when.strftime("%Y"),
        month=when.strftime("%m"),
        id=task_id,
    )
    return normalize_vault_key(rendered)
