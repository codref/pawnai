"""Vault note read/search/write and task note updates."""

from __future__ import annotations

import re

from pawn_agent.utils.config import AgentConfig
from pawn_core.doc_text import DOCUMENT_SUFFIXES, document_text
from pawn_core.vault import (
    VaultNotFound,
    VaultWriteDenied,
    dump_frontmatter,
    is_self_key,
    normalize_vault_key,
    parse_frontmatter,
    resolve_path_template,
)
from pawn_core.vault_config import vault_store_from_config

_WIKI_LINK_RE = re.compile(r"\[\[([^\]|#]+?)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_CHECKBOX_RE = re.compile(r"^\s*[-*] \[[ xX]\]\s+\S", re.MULTILINE)
_FAKE_BOARD_MSG = (
    "Error: this is a checklist page, not TaskNotes tasks. "
    "Boxes on a note such as Pawn/Boards/Edo's Board.md do not show on the "
    "kanban or calendar; someone would have to convert each line by hand. "
    "Create one task note per action with tasknotes_commit --items-file @note "
    "--boards assignee. "
    '"Edo\'s board" means assignee Edo and a .base board named Edo, not a '
    "Markdown page. A heading above a group is the project. The short action "
    "is the title; the rest of the line is details. Do not write under Boards/."
)
_RESULT_SECTION_RE = re.compile(
    r"(?is)(^##\s*Result\s*\n)(.*?)(?=^##\s|\Z)",
    re.MULTILINE,
)


# Text returned per note_read of a PDF; the rest is read with --pages.
_DOCUMENT_CHARS = 20_000


def _agent_root(cfg: AgentConfig) -> str:
    return (getattr(cfg.vault, "agent_root", None) or "Pawn").rstrip("/")


def _resolve_wiki_candidates(from_key: str, link: str, agent_root: str) -> list[str]:
    name = (link or "").strip()
    if not name:
        return []
    if "/" in name:
        key = normalize_vault_key(name)
        return [key if key.endswith(".md") else f"{key}.md"]
    base_dir = from_key.rsplit("/", 1)[0] if "/" in from_key else ""
    root = agent_root.rstrip("/")
    candidates: list[str] = []
    if base_dir:
        candidates.append(normalize_vault_key(f"{base_dir}/{name}.md"))
    candidates.append(normalize_vault_key(f"{name}.md"))
    if root:
        candidates.append(normalize_vault_key(f"{root}/{name}.md"))
    seen: set[str] = set()
    out: list[str] = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _read_note_body(store, key: str) -> tuple[str, str]:
    text = store.read(key)
    return key, text


def _page_range(pages: str) -> tuple[int, int | None]:
    """``"3"`` → (3, 3), ``"3-7"`` → (3, 7), ``"3-"`` → (3, None), ``""`` → all."""
    m = re.fullmatch(r"\s*(\d+)\s*(-\s*(\d*)\s*)?", pages or "1-")
    if not m or int(m.group(1)) < 1:
        raise ValueError(f"--pages takes N, N-M or N-, not {pages!r}")
    first = int(m.group(1))
    if m.group(2) is None:
        return first, first
    return first, int(m.group(3)) if m.group(3) else None


def _document_read(store, key: str, pages: str) -> str:
    try:
        first, last = _page_range(pages)
        text = document_text(
            key, store.read_bytes(key), first=first, last=last, max_chars=_DOCUMENT_CHARS
        )
    except VaultNotFound:
        return f"Error: file not found: {key!r}"
    except Exception as exc:  # noqa: BLE001 - damaged files raise many types
        return f"Error reading {key!r}: {exc}"
    return text.rstrip() + "\n"


def note_read_impl(cfg: AgentConfig, path: str, *, follow_links: int = 0, pages: str = "") -> str:
    """Read *path* and optionally follow ``[[wiki links]]`` up to *follow_links* depth.

    A PDF or DOCX returns its extracted text; *pages* picks PDF pages.
    """
    store = vault_store_from_config(cfg)
    key = normalize_vault_key(path)
    if not key:
        return "Error: empty vault path"
    if key.lower().endswith(DOCUMENT_SUFFIXES):
        return _document_read(store, key, pages)
    try:
        _, text = _read_note_body(store, key)
    except VaultNotFound:
        return f"Error: note not found: {key!r}"
    except Exception as exc:
        return f"Error reading {key!r}: {exc}"

    # Return raw note bytes so agents cannot round-trip a "# Vault:" envelope
    # into the file and break Obsidian frontmatter (must stay at byte 0).
    parts: list[str] = [text.rstrip()]
    if follow_links <= 0:
        return parts[0] + "\n"

    agent_root = _agent_root(cfg)
    visited: set[str] = {key}
    frontier: list[tuple[str, int]] = [(key, 0)]
    while frontier:
        current_key, depth = frontier.pop(0)
        if depth >= follow_links:
            continue
        try:
            body = store.read(current_key)
        except VaultNotFound:
            continue
        except Exception:
            continue
        for match in _WIKI_LINK_RE.finditer(body):
            link_name = match.group(1).strip()
            for target in _resolve_wiki_candidates(current_key, link_name, agent_root):
                if target in visited:
                    continue
                visited.add(target)
                try:
                    _, linked = _read_note_body(store, target)
                except VaultNotFound:
                    continue
                except Exception:
                    continue
                parts.append(f"\n\n===== linked: {target} =====\n\n{linked.rstrip()}")
                frontier.append((target, depth + 1))
                break

    return "\n".join(parts).rstrip() + "\n"


def _note_matches_tag(text: str, tag: str) -> bool:
    needle = tag.strip().lstrip("#").lower()
    if not needle:
        return True
    meta, body = parse_frontmatter(text)
    tags = meta.get("tags")
    if isinstance(tags, list):
        for t in tags:
            if str(t).strip().lstrip("#").lower() == needle:
                return True
    elif isinstance(tags, str) and tags.strip().lstrip("#").lower() == needle:
        return True
    pattern = rf"(?<![\w/])#{re.escape(needle)}\b"
    return re.search(pattern, body, re.IGNORECASE) is not None


def _listed(key: str) -> bool:
    hidden = key.startswith(".") or "/." in key
    return not hidden and key.lower().endswith((".md", ".txt", *DOCUMENT_SUFFIXES))


def _text_search(cfg: AgentConfig, query: str, *, folder: str, limit: int) -> str:
    """Files whose name or text matches, from the portal's file index."""
    from sqlalchemy import select  # noqa: PLC0415

    from pawn_core.database import _get_session  # noqa: PLC0415
    from pawn_server.core.file_index import match_clause  # noqa: PLC0415
    from pawn_server.core.portal_models import PortalFileIndex as Row  # noqa: PLC0415

    prefix = normalize_vault_key(folder).rstrip("/")
    with _get_session(cfg.db_dsn) as db:
        stmt = select(Row.key, Row.title, Row.content).where(match_clause(db, query))
        if prefix:
            stmt = stmt.where(Row.key.startswith(prefix + "/", autoescape=True))
        rows = db.execute(stmt.order_by(Row.modified.desc()).limit(max(1, min(int(limit), 100))))
        hits = [r for r in rows if not is_self_key(r.key, _agent_root(cfg))]
    if not hits:
        return f"(no files match {query!r})"
    out = []
    word = query.split()[0].strip('"').lower()
    for key, title, content in hits:
        at = max(0, content.lower().find(word))
        snippet = " ".join(content[max(0, at - 60) : at + 140].split())
        out.append(f"- {key} — {title}\n  {snippet}")
    return "\n".join(out) + "\n"


def note_search_impl(
    cfg: AgentConfig,
    *,
    folder: str = "",
    tag: str = "",
    limit: int = 50,
    query: str = "",
) -> str:
    """List readable files under *folder*, optionally filtered by tag, or find
    files anywhere in the vault that contain *query*."""
    if query.strip():
        return _text_search(cfg, query.strip(), folder=folder, limit=limit)
    store = vault_store_from_config(cfg)
    agent_root = _agent_root(cfg)
    prefix = normalize_vault_key(folder) if folder else agent_root
    try:
        keys = [k for k in store.list(prefix, suffix="") if _listed(k)]
    except Exception as exc:
        return f"Error listing {prefix!r}: {exc}"
    # The agent's own space is opened with self_read; it is not a source of facts.
    keys = [k for k in keys if not is_self_key(k, agent_root)]

    cap = max(1, int(limit))
    if not tag.strip():
        shown = keys[:cap]
        if not shown:
            return f"(no notes under {prefix!r})"
        return "\n".join(f"- {k}" for k in shown) + "\n"

    matched: list[str] = []
    for key in keys:
        if len(matched) >= cap:
            break
        if not key.endswith(".md"):
            continue
        try:
            text = store.read(key)
        except Exception:
            continue
        if _note_matches_tag(text, tag):
            matched.append(key)

    if not matched:
        return f"(no notes under {prefix!r} matching tag {tag!r})"
    return "\n".join(f"- {k}" for k in matched) + "\n"


def _is_board_path(key: str) -> bool:
    parts = [part.casefold() for part in key.split("/") if part]
    if not parts:
        return False
    if any(part in {"board", "boards"} for part in parts[:-1]):
        return True
    stem = parts[-1].removesuffix(".md").replace("’", "'")
    return stem.endswith(" board") or stem.endswith("'s board")


def reject_fake_task_board(path: str, content: str) -> str | None:
    """Refuse a Markdown checklist standing in for TaskNotes tasks."""
    key = normalize_vault_key(path)
    if _is_board_path(key):
        return _FAKE_BOARD_MSG
    checks = _CHECKBOX_RE.findall(content or "")
    if len(checks) < 3:
        return None
    nonempty = [line for line in (content or "").splitlines() if line.strip()]
    if len(checks) >= 5 or len(checks) * 2 >= max(len(nonempty), 1):
        return _FAKE_BOARD_MSG
    return None


def note_write_impl(
    cfg: AgentConfig,
    path: str,
    content: str,
    *,
    create_only: bool = False,
) -> str:
    """Write *content* to *path* via :class:`VaultStore`."""
    refused = reject_fake_task_board(path, content)
    if refused:
        return refused
    store = vault_store_from_config(cfg)
    key = normalize_vault_key(path)
    if not key:
        return "Error: empty vault path"
    try:
        if create_only and store.exists(key):
            return f"Error: note already exists: {key!r} (create_only)"
        stat = store.write(key, content)
        return f"wrote {key} (etag={stat.etag})"
    except VaultWriteDenied as exc:
        return f"Error: write denied: {exc}"
    except Exception as exc:
        return f"Error writing {key!r}: {exc}"


def note_append_impl(cfg: AgentConfig, path: str, content: str) -> str:
    """Append *content* to an existing note (or create it)."""
    refused = reject_fake_task_board(path, content)
    if refused:
        return refused
    store = vault_store_from_config(cfg)
    key = normalize_vault_key(path)
    if not key:
        return "Error: empty vault path"
    try:
        stat = store.append(key, content)
        return f"appended {key} (etag={stat.etag})"
    except VaultWriteDenied as exc:
        return f"Error: append denied: {exc}"
    except Exception as exc:
        return f"Error appending {key!r}: {exc}"


def _task_note_key(cfg: AgentConfig, task_id: str) -> str:
    raw = (task_id or "").strip()
    if not raw:
        raise ValueError("empty task_id")
    if raw.endswith(".md") or "/" in raw:
        return normalize_vault_key(raw)
    vault = cfg.vault
    return resolve_path_template(
        vault.task_path_template,
        agent_root=vault.agent_root,
        task_id=raw,
    )


def replace_result_section(body: str, result: str) -> str:
    """Replace or append the ``## Result`` section in *body*."""
    text = body if body.endswith("\n") or not body else body + "\n"
    result_body = result.rstrip() + "\n"
    match = _RESULT_SECTION_RE.search(text)
    if match:
        start, end = match.span(2)
        return text[:start] + result_body + text[end:]
    if not text.strip():
        return f"## Result\n\n{result_body}"
    return text.rstrip() + f"\n\n## Result\n\n{result_body}"


def task_update_impl(
    cfg: AgentConfig,
    task_id: str,
    *,
    status: str | None = None,
    result: str | None = None,
) -> str:
    """Update frontmatter *status* and/or ``## Result`` on a task note."""
    if status is None and result is None:
        return "Error: provide --status and/or --result"
    store = vault_store_from_config(cfg)
    try:
        key = _task_note_key(cfg, task_id)
    except ValueError as exc:
        return f"Error: {exc}"

    try:
        existing = store.read(key)
    except VaultNotFound:
        return f"Error: task note not found: {key!r}"
    except Exception as exc:
        return f"Error reading {key!r}: {exc}"

    meta, body = parse_frontmatter(existing)
    if status is not None:
        meta["status"] = status.strip()
    if result is not None:
        body = replace_result_section(body, result)

    updated = dump_frontmatter(meta, body)
    try:
        stat = store.write(key, updated)
    except VaultWriteDenied as exc:
        return f"Error: write denied: {exc}"
    except Exception as exc:
        return f"Error writing {key!r}: {exc}"

    parts = [f"updated {key} (etag={stat.etag})"]
    if status is not None:
        parts.append(f"status={status!r}")
    if result is not None:
        parts.append("result section replaced")
    return "; ".join(parts)
