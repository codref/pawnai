"""What a share exposes: one allowlist builder per kind (docs/SHARING.md).

Every builder returns the same document, used for the frozen snapshot, the live
view and the owner's preview::

    {kind, title, meta, sections: [{heading, markdown}],
     messages: [{role, text, assets}], turns: [{speaker, start, text}],
     assets: [{id, name, mime, size, src}]}

``src`` says where an asset's bytes are and never leaves the server
(:func:`public_doc`). A builder copies only the fields it names, so anything
added to a source later stays private until a builder asks for it.
"""

from __future__ import annotations

import hashlib
import mimetypes
import re
from typing import Any, Optional

from sqlalchemy import select

from pawn_agent.utils.db import _get_session
from pawn_core.vault import (
    VaultNotFound,
    is_encrypted_key,
    is_obsidian_meta,
    is_self_key,
    normalize_vault_key,
    parse_frontmatter,
)

KINDS = ("chat", "file", "library", "session", "item")
INLINE_MIME = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "application/pdf",
}
_TEXT_SUFFIXES = (".md", ".markdown", ".txt")


class SourceGone(Exception):
    """The shared thing no longer exists."""


class NotShareable(Exception):
    """This thing cannot be shared (wrong type, too large, hidden)."""


def _store(cfg: Any) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def asset_id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def visible_key(key: str) -> bool:
    parts = key.split("/")
    return not is_obsidian_meta(key) and not any(p.startswith(".") for p in parts)


# ── Markdown ─────────────────────────────────────────────────────────────────

_WIKILINK = re.compile(r"!?\[\[([^\[\]\n]+)\]\]")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_OBSIDIAN_COMMENT = re.compile(r"%%.*?%%", re.S)
_BLOCK = re.compile(r"^```pawn-block[ \t]*\r?\n(.*?)\r?\n```[ \t]*$", re.M | re.S)
_PRIVATE_BLOCK = re.compile(r'"type"\s*:\s*"(?:pulse|map)"')


def _link_label(match: re.Match[str]) -> str:
    inner = match.group(1)
    target, _, alias = inner.partition("|")
    if alias.strip() and not match.group(0).startswith("!"):
        return alias.strip()
    return target.split("#")[0].rstrip("/").split("/")[-1].strip()


def clean_markdown(text: str) -> str:
    """Drop what would leak: comments, vault link targets, live pawn-blocks."""
    out = _COMMENT.sub("", text or "")
    out = _OBSIDIAN_COMMENT.sub("", out)
    out = _BLOCK.sub(
        lambda m: "_(live block not shared)_" if _PRIVATE_BLOCK.search(m.group(1)) else m.group(0),
        out,
    )
    return _WIKILINK.sub(_link_label, out).strip()


def _doc(kind: str, title: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "title": title,
        "meta": {},
        "sections": [],
        "messages": [],
        "turns": [],
        "assets": [],
    }


def _vault_asset(cfg: Any, doc: dict[str, Any], store: Any, key: str, name: str, mime: str) -> str:
    """Attach the vault object ``key``; returns its asset id."""
    stat = store.stat(key)
    if stat is None:
        raise SourceGone(key)
    limit = int(getattr(cfg.sharing, "max_asset_mb", 300)) * 1024 * 1024
    if int(stat.size) > limit:
        raise NotShareable(f"{name} is larger than {cfg.sharing.max_asset_mb} MB")
    aid = asset_id(key)
    if not any(a["id"] == aid for a in doc["assets"]):
        doc["assets"].append(
            {"id": aid, "name": name, "mime": mime, "size": int(stat.size), "src": {"vault": key}}
        )
    return aid


# ── chat ─────────────────────────────────────────────────────────────────────


def build_chat(cfg: Any, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    from pawn_agent.core.sallm_session import strip_tool_trail  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalChat, PortalMessage  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        chat = db.get(PortalChat, ref)
        if chat is None:
            raise SourceGone(ref)
        rows = db.scalars(
            select(PortalMessage)
            .where(PortalMessage.chat_id == ref, PortalMessage.archived_at.is_(None))
            .order_by(PortalMessage.seq)
        )
        picked = [
            (m.role, m.content or "", list((m.context or {}).get("images") or []))
            for m in rows
            if m.role in ("user", "assistant")
        ]
        doc = _doc("chat", chat.title or "Untitled chat")

    store = None
    for role, content, images in picked:
        text = strip_tool_trail(content) if role == "assistant" else content
        assets: list[str] = []
        for image in images:
            key = normalize_vault_key(str(image.get("path") or ""))
            mime = str(image.get("media_type") or "")
            if not key or mime not in INLINE_MIME:
                continue
            store = store or _store(cfg)
            try:
                name = str(image.get("filename") or "image")
                assets.append(_vault_asset(cfg, doc, store, key, name, mime))
            except (SourceGone, NotShareable, VaultNotFound):
                continue
        text = clean_markdown(text)
        if text or assets:
            doc["messages"].append({"role": role, "text": text, "assets": assets})
    return doc


# ── vault file ───────────────────────────────────────────────────────────────


def _is_private(cfg: Any, key: str) -> bool:
    """``About me.md`` (its draft too) and the agent's own space (docs/PERSONA.md)."""
    from pawn_agent.core import about_me, about_me_seed  # noqa: PLC0415

    root = about_me.note_key(cfg).rsplit("/", 1)[0]
    return is_self_key(key, root) or key.lower() in {
        about_me.note_key(cfg).lower(),
        about_me_seed.draft_key(cfg).lower(),
    }


def build_file(cfg: Any, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    key = normalize_vault_key(ref)
    if not key or not visible_key(key):
        raise NotShareable("this file cannot be shared")
    if is_encrypted_key(key):
        raise NotShareable("encrypted notes cannot be shared")
    if _is_private(cfg, key):
        raise NotShareable("what Pawn knows about you, and its own notes, are never shared")
    store = _store(cfg)
    if store.stat(key) is None:
        raise SourceGone(key)
    name = key.split("/")[-1]
    doc = _doc("file", name.rsplit(".", 1)[0] if "." in name else name)
    if key.lower().endswith(_TEXT_SUFFIXES):
        _, body = parse_frontmatter(store.read(key))
        doc["sections"].append({"heading": "", "markdown": clean_markdown(body)})
        return doc
    mime = mimetypes.guess_type(key)[0] or ""
    if mime not in INLINE_MIME:
        raise NotShareable("only Markdown, text, images and PDF files can be shared")
    _vault_asset(cfg, doc, store, key, name, mime)
    return doc


# ── library item ─────────────────────────────────────────────────────────────


def build_library(cfg: Any, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    from pawn_server.core import library  # noqa: PLC0415

    store = _store(cfg)
    try:
        item = library.read_note(cfg, ref, store=store)
    except library.LibraryError as exc:
        raise SourceGone(ref) from exc
    doc = _doc("library", item.get("title") or "Untitled")
    url = str(item.get("source_url") or "")
    doc["meta"] = {
        k: v
        for k, v in {
            "url": url if url.startswith(("http://", "https://")) else "",
            "site": item.get("site"),
            "author": item.get("author") or item.get("artist"),
            "published": str(item.get("published") or "")[:10],
        }.items()
        if v
    }
    summary = str(item.get("summary") or "").strip()
    points = "\n".join(f"- {p}" for p in item.get("key_points") or [])
    for heading, text in (
        ("Summary", "\n\n".join(t for t in (summary, points) if t)),
        ("Article", item.get("markdown") or ""),
        ("Narration", item.get("narration") or ""),
    ):
        text = clean_markdown(str(text))
        if text:
            doc["sections"].append({"heading": heading, "markdown": text})
    key = str(item.get("audio_path") or "")
    if key:
        ext = key.rsplit(".", 1)[-1]
        try:
            _vault_asset(cfg, doc, store, key, f"audio.{ext}", library.audio_mime(key))
        except SourceGone:
            pass  # the text is still worth sharing
    return doc


# ── session transcript ───────────────────────────────────────────────────────


def _session_title(cfg: Any, ref: str) -> tuple[str, str]:
    """Title and date of a session; its id and no date when they are unknown."""
    from pawn_server.core import sessions_api  # noqa: PLC0415

    try:
        detail = sessions_api.get_session(cfg, ref)
    except Exception:  # noqa: BLE001 - the id and no date are good enough
        return ref, ""
    when = str(detail.get("created_at") or detail.get("updated_at") or "")[:10]
    return str(detail.get("title") or ref), when


def build_session(cfg: Any, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    from pawn_agent.core import session_lifecycle  # noqa: PLC0415
    from pawn_server.core import sessions_api  # noqa: PLC0415

    if ref in session_lifecycle.trashed_ids(cfg.db_dsn):
        raise SourceGone(ref)
    try:
        transcript = sessions_api.session_transcript(cfg, ref)
    except sessions_api.SessionsApiError as exc:
        if exc.status_code == 404:
            raise SourceGone(ref) from exc
        raise
    title, when = _session_title(cfg, ref)
    anonymize = bool(options.get("anonymize"))
    names: dict[str, str] = {}
    for n, speaker in enumerate(transcript.get("speakers") or [], start=1):
        label = speaker["label"]
        real = speaker.get("name") or f"Speaker {n}"
        names[label] = f"Speaker {n}" if anonymize else real
    if anonymize and title == ref:
        title = "Session"
    doc = _doc("session", title)
    doc["meta"] = {"published": when} if when else {}
    for turn in transcript.get("turns") or []:
        text = " ".join(str(s.get("text") or "").strip() for s in turn.get("segments") or [])
        if text.strip():
            doc["turns"].append(
                {
                    "speaker": names.get(turn.get("label"), "Speaker"),
                    "start": float(turn.get("start") or 0.0),
                    "text": text.strip(),
                }
            )
    return doc


# ── inbox item ───────────────────────────────────────────────────────────────


def _live_item(cfg: Any, ref: str) -> Optional[dict[str, Any]]:
    """The item, unless it was dismissed or deleted or its session is in the trash."""
    from pawn_agent.core import session_lifecycle  # noqa: PLC0415
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    item = itemdb.get_item(cfg.db_dsn, ref)
    if item is None or item["status"] == "dismissed":  # what Delete leaves behind
        return None
    if item["source_kind"] == "session" and item["source_ref"] in session_lifecycle.trashed_ids(
        cfg.db_dsn
    ):
        return None
    return item


def build_item(cfg: Any, ref: str, options: dict[str, Any]) -> dict[str, Any]:
    item = _live_item(cfg, ref)
    if item is None:
        raise SourceGone(ref)
    text = clean_markdown(item["text"])
    first = text.split("\n", 1)[0].strip()
    title = first if len(first) <= 120 else first[:119].rstrip() + "…"
    doc = _doc("item", title or "Inbox item")
    if item["created_at"]:
        doc["meta"] = {"published": item["created_at"][:10]}
    source = ""
    if item["source_kind"] == "session":
        source = _session_title(cfg, item["source_ref"])[0]
    elif item["source_kind"] == "note":
        source = item["source_ref"].split("/")[-1].removesuffix(".md")
    details = "\n".join(
        f"- **{label}:** {clean_markdown(str(value))}"
        for label, value in (
            ("Kind", (item["kind"] or "").replace("_", " ")),
            ("Thread", item["thread"]),
            ("Owner", item["owner"]),
            ("Due", item["due"]),
            ("From", source),
        )
        if value
    )
    quoted = "\n".join(f"> {line}" for line in clean_markdown(item["quote"] or "").splitlines())
    # A pulse's reason holds the address it watches, which may be private.
    reason = "" if item["source_kind"] == "pulse" else clean_markdown(item["reason"] or "")
    for heading, body in (
        ("", text if text != title else ""),
        ("Context", clean_markdown(item["context"] or "")),
        ("Quote", quoted),
        ("Why you were notified", reason),
        ("Details", details),
    ):
        if body:
            doc["sections"].append({"heading": heading, "markdown": body})
    return doc


_BUILDERS = {
    "chat": build_chat,
    "file": build_file,
    "library": build_library,
    "session": build_session,
    "item": build_item,
}


def build(
    cfg: Any, kind: str, ref: str, options: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    builder = _BUILDERS.get(kind)
    if builder is None:
        raise NotShareable(f"cannot share a {kind!r}")
    try:
        return builder(cfg, ref, options or {})
    except VaultNotFound as exc:
        raise SourceGone(ref) from exc


def source_exists(cfg: Any, kind: str, ref: str) -> bool:
    """Cheap "is it still there" check, run on every open of a share."""
    if kind == "file":
        return _store(cfg).stat(normalize_vault_key(ref)) is not None
    if kind == "session":
        from pawn_agent.core import session_lifecycle  # noqa: PLC0415

        return ref not in session_lifecycle.trashed_ids(
            cfg.db_dsn
        ) and session_lifecycle.session_exists(cfg.db_dsn, ref)
    if kind == "item":
        return _live_item(cfg, ref) is not None
    from pawn_agent.utils.db import LibraryItem  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalChat  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        return db.get(PortalChat if kind == "chat" else LibraryItem, ref) is not None


def public_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """The document without server-side asset locations."""
    assets = [{k: v for k, v in a.items() if k != "src"} for a in doc.get("assets") or []]
    return {**doc, "assets": assets}


_SECRETS = (
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("an API key", re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{20,}")),
    ("a cloud access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a GitHub or Hugging Face token", re.compile(r"\b(?:gh[pousr]|hf)_[A-Za-z0-9]{20,}")),
    ("a bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}")),
    ("a JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.")),
    ("a URL with a password", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]{3,}@")),
    ("a password", re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key)\s*[:=]\s*\S{6,}")),
)


def warnings_for(doc: dict[str, Any]) -> list[str]:
    """What in this document looks like a credential (shown before sharing)."""
    text = "\n".join(
        [doc.get("title") or ""]
        + [s.get("markdown") or "" for s in doc.get("sections") or []]
        + [m.get("text") or "" for m in doc.get("messages") or []]
        + [t.get("text") or "" for t in doc.get("turns") or []]
    )
    return [f"The content seems to contain {what}." for what, rx in _SECRETS if rx.search(text)]
