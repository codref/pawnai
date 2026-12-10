"""Skills Pawn proposes (``skill_propose``) and the user approves.

The agent never writes a live skill note. A proposal is a draft note
``{agent_root}/Skills/Proposals/{slug}.md`` (the scanner in
:mod:`pawn_agent.core.user_skills` ignores sub-folders) plus one open
coworker item (kind ``skill_proposal``, lane ``approvals``) whose payload
carries the draft's hash. Approving checks that hash against the draft, copies
the draft over the live note, records the approval in ``agent_user_skills``
and deletes the draft; rejecting deletes the draft. A live skill keeps working
untouched while a change to it waits.

A newer proposal for the same skill replaces the draft and dismisses the older
item, so only the latest version can be approved.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from pawn_agent.core import user_skills as us

logger = logging.getLogger(__name__)

KIND = "skill_proposal"
SOURCE_KIND = "skill"


class ProposalError(ValueError):
    pass


def proposals_dir(cfg: Any) -> str:
    return f"{us.skills_dir(cfg)}/Proposals"


def draft_key(cfg: Any, slug: str) -> str:
    return f"{proposals_dir(cfg)}/{us.slugify(slug)}.md"


def _store(cfg: Any, store: Any) -> Any:
    if store is not None:
        return store
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def _read(store: Any, key: str) -> Optional[str]:
    try:
        return store.read(key)
    except Exception:  # noqa: BLE001 — VaultNotFound and friends
        return None


def note_diff(old: str, new: str, *, old_name: str = "live", new_name: str = "proposed") -> str:
    """Unified diff of two notes (empty *old* = a new skill)."""
    return "".join(
        difflib.unified_diff(
            (old or "").splitlines(keepends=True),
            (new or "").splitlines(keepends=True),
            fromfile=old_name,
            tofile=new_name,
        )
    )


def _open_items(cfg: Any, slug: str) -> list[dict[str, Any]]:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    return itemdb.list_items(
        cfg.db_dsn,
        statuses=list(itemdb.OPEN_STATUSES),
        kind=KIND,
        source_kind=SOURCE_KIND,
        source_ref=slug,
    )


def propose(
    cfg: Any,
    *,
    name: str,
    description: str,
    instructions: str,
    tools: Iterable[str] = (),
    workflows: Iterable[str] = (),
    title: str = "",
    slash: str = "",
    auto_select: bool = True,
    autonomy: str = "confirm",
    voice: bool = False,
    reason: str = "",
    conversation: str = "",
    store: Any = None,
) -> dict[str, Any]:
    """Write the draft and its inbox item. Raises :class:`ProposalError` with
    every problem at once so the agent can fix them in one go."""
    store = _store(cfg, store)
    slug = us.slugify(name)
    if not slug:
        raise ProposalError("--name is required")
    text = us.render_skill_note(
        name=slug,
        title=title or slug.replace("_", " ").capitalize(),
        description=description,
        instructions=instructions,
        tools=list(tools),
        workflows=list(workflows),
        slash=slash,
        auto_select=auto_select,
        autonomy=autonomy,
        voice=voice,
    )
    key = draft_key(cfg, slug)
    defn = us.parse_skill_note(
        us.skill_key(cfg, slug),
        text,
        known_tools=us.known_tool_names(),
        builtin_names=us.builtin_skill_names(),
    )
    if defn.errors:
        raise ProposalError("; ".join(defn.errors))
    live_text = _read(store, us.skill_key(cfg, slug)) or ""
    if live_text:
        live = us.parse_skill_note(us.skill_key(cfg, slug), live_text)
        if live.sha256 == defn.sha256:
            raise ProposalError(f"skill {slug!r} already says exactly this; nothing to propose")
    store.write(key, text, skip_guards=True)
    us.invalidate()

    change = "Change to" if live_text else "New"
    item_text = f"{change} skill {defn.title} ({defn.commands[-1]}): {defn.description}"[:500]
    item = _upsert_item(
        cfg,
        slug=slug,
        sha256=defn.sha256,
        text=item_text,
        reason=reason or "Pawn proposed this skill; it runs only after you approve it.",
        payload={
            "slug": slug,
            "sha256": defn.sha256,
            "draft": key,
            "title": defn.title,
            "commands": list(defn.commands),
            "change": bool(live_text),
            "conversation": conversation,
            "proposed_at": time.time(),
        },
    )
    return {
        "slug": slug,
        "title": defn.title,
        "commands": list(defn.commands),
        "sha256": defn.sha256,
        "draft": key,
        "change": bool(live_text),
        "item_id": item["id"] if item else None,
        "short_id": item["short_id"] if item else None,
    }


def _upsert_item(
    cfg: Any, *, slug: str, sha256: str, text: str, reason: str, payload: dict[str, Any]
) -> Optional[dict[str, Any]]:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    try:
        for old in _open_items(cfg, slug):
            itemdb.update_item(cfg.db_dsn, old["id"], status="dismissed")
        return itemdb.insert_item(
            cfg.db_dsn,
            source_kind=SOURCE_KIND,
            source_ref=slug,
            kind=KIND,
            text=text,
            reason=reason,
            fingerprint=hashlib.sha256(f"skill:{slug}:{sha256}".encode()).hexdigest(),
            interrupt=False,
            status="new",
            lane="approvals",
            payload=payload,
        )
    except Exception as exc:  # noqa: BLE001 — approval still works from Settings
        logger.info("skill proposal item for %s skipped: %s", slug, exc)
        return None


def pending(cfg: Any, *, store: Any = None) -> list[dict[str, Any]]:
    """Every draft under Proposals/, with its diff against the live note."""
    store = _store(cfg, store)
    prefix = proposals_dir(cfg) + "/"
    out = []
    for key in sorted(store.list(prefix)):
        if "/" in key[len(prefix) :]:
            continue
        out.append(detail(cfg, key.rsplit("/", 1)[-1].removesuffix(".md"), store=store))
    return [p for p in out if p is not None]


def detail(cfg: Any, slug: str, *, store: Any = None) -> Optional[dict[str, Any]]:
    store = _store(cfg, store)
    slug = us.slugify(slug)
    draft = _read(store, draft_key(cfg, slug))
    if draft is None:
        return None
    live = _read(store, us.skill_key(cfg, slug)) or ""
    defn = us.parse_skill_note(
        us.skill_key(cfg, slug),
        draft,
        known_tools=us.known_tool_names(),
        builtin_names=us.builtin_skill_names(),
    )
    item_id = None
    try:
        items = _open_items(cfg, slug)
        if items:
            item_id = items[0]["id"]
    except Exception:  # noqa: BLE001 — no coworker tables
        pass
    out = defn.as_dict()
    out.update(
        {
            "draft": draft_key(cfg, slug),
            "change": bool(live),
            "diff": note_diff(live, draft),
            "item_id": item_id,
            "commands": list(defn.commands),
        }
    )
    return out


def approve(cfg: Any, slug: str, sha256: str, *, store: Any = None) -> dict[str, Any]:
    """Copy the draft over the live note and approve it. *sha256* must be the
    hash the user reviewed."""
    store = _store(cfg, store)
    slug = us.slugify(slug)
    info = detail(cfg, slug, store=store)
    if info is None:
        raise ProposalError(f"no pending proposal for {slug!r}")
    if info["errors"]:
        raise ProposalError("; ".join(info["errors"]))
    if not sha256 or sha256 != info["sha256"]:
        raise ProposalError("the proposal changed since you reviewed it")
    draft = store.read(info["draft"])
    live_key = us.skill_key(cfg, slug)
    store.write(live_key, draft, skip_guards=True)
    store.delete(info["draft"])
    states = {}
    try:
        states = us.load_states(cfg.db_dsn)
    except Exception:  # noqa: BLE001
        pass
    changes: dict[str, Any] = {
        "path": live_key,
        "sha256_seen": sha256,
        "sha256_approved": sha256,
        "approved_at": datetime.now(timezone.utc),
        "enabled": True,
        "autonomy": "confirm",
    }
    if slug not in states:
        changes["origin"] = "agent"
    us.save_state(cfg.db_dsn, slug, **changes)
    _close_items(cfg, slug, "filed")
    return {"slug": slug, "title": info["title"], "commands": info["commands"], "status": "active"}


def reject(cfg: Any, slug: str, *, store: Any = None) -> dict[str, Any]:
    store = _store(cfg, store)
    slug = us.slugify(slug)
    key = draft_key(cfg, slug)
    existed = _read(store, key) is not None
    if existed:
        store.delete(key)
        us.invalidate()
    _close_items(cfg, slug, "dismissed")
    return {"slug": slug, "rejected": existed}


def _close_items(cfg: Any, slug: str, status: str) -> None:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    try:
        for item in _open_items(cfg, slug):
            itemdb.update_item(cfg.db_dsn, item["id"], status=status)
    except Exception as exc:  # noqa: BLE001
        logger.info("skill proposal items for %s not closed: %s", slug, exc)


def resolve_item(cfg: Any, item: dict[str, Any], action: str, *, store: Any = None) -> str:
    """Inbox ``approve`` / ``reject`` on a ``skill_proposal`` item."""
    payload = item.get("payload") or {}
    slug = str(payload.get("slug") or item.get("source_ref") or "")
    try:
        if action == "approve":
            done = approve(cfg, slug, str(payload.get("sha256") or ""), store=store)
            return f"Skill {done['title']} is on ({done['commands'][-1]})."
        reject(cfg, slug, store=store)
        return f"Rejected the proposed skill {slug}."
    except ProposalError as exc:
        _close_items(cfg, slug, "dismissed")
        return f"Skill proposal {item.get('short_id')} is stale ({exc}); closed it."


def for_conversation(cfg: Any, conversation: str, since: float) -> list[dict[str, Any]]:
    """Proposals made in *conversation* after *since* (epoch seconds), newest last."""
    if not conversation:
        return []
    try:
        from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

        items = itemdb.list_items(
            cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), kind=KIND, limit=50
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("skill proposals not collected: %s", exc)
        return []
    out = []
    for item in items:
        p = item.get("payload") or {}
        if p.get("conversation") != conversation or float(p.get("proposed_at") or 0) < since:
            continue
        out.append(
            {
                "slug": p.get("slug"),
                "title": p.get("title"),
                "commands": p.get("commands") or [],
                "sha256": p.get("sha256"),
                "change": bool(p.get("change")),
                "item_id": item["id"],
                "text": item.get("text") or "",
            }
        )
    return list(reversed(out))
