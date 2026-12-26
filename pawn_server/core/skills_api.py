"""Portal skills routes (``/v1/portal/skills``, ``/v1/portal/slash``).

User skills are vault notes under ``{agent_root}/Skills/`` (see
:mod:`pawn_agent.core.user_skills`); this module writes those notes and the
``agent_user_skills`` rows that approve and switch them.

Saving from the portal is the user acting, so ``approve: true`` (the editor's
default) stores the new hash at once. Notes the agent wrote (``skill_propose``)
or edited in Obsidian stay ``needs_approval`` / ``changed`` until the user
approves the exact hash they were shown (``POST /{slug}/approve`` with
``sha256``), so a note cannot change between review and approval.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, Depends, HTTPException

from pawn_agent.core import user_skills as us

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "pawn_agent" / "skills_templates"

#: Built-in chat commands shown by the composer's ``/`` menu.
BUILTIN_COMMANDS: list[dict[str, str]] = [
    {"command": "/idea", "usage": "/idea <one line>", "help": "Write an idea note (no model turn)."},
    {"command": "/drop", "usage": "/drop <text>", "help": "Save a quick drop note."},
    {"command": "/event", "usage": "/event <title> [when]", "help": "Add a planner event."},
    {"command": "/research", "usage": "/research <question or URL>", "help": "Background web read with a cited brief."},
    {"command": "/goal", "usage": "/goal <line> | /goal apply", "help": "Add an active goal thread."},
    {"command": "/park", "usage": "/park <line>", "help": "Park a goal thread."},
    {"command": "/goals", "usage": "/goals", "help": "List goal threads."},
    {"command": "/inbox", "usage": "/inbox", "help": "List open inbox items."},
    {"command": "/me", "usage": "/me", "help": "Show what Pawn knows about you."},
    {"command": "/remember", "usage": "/remember <fact about you>", "help": "Save a fact about yourself."},
    {"command": "/model", "usage": "/model [id|reset]", "help": "Show or change the background model."},
    {"command": "/skills", "usage": "/skills", "help": "List your skills."},
    {"command": "/reset", "usage": "/reset", "help": "Clear this conversation."},
    {"command": "/flag", "usage": "/flag [what went wrong]", "help": "Portal: flag the last answer as bad."},
    {"command": "/archive", "usage": "/archive <YYYY-MM-DD|30d>", "help": "Portal: hide this chat's messages before a date (still searchable)."},
    {"command": "/unarchive", "usage": "/unarchive", "help": "Portal: show this chat's archived messages again."},
]  # fmt: skip


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _store(cfg: Any) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    return vault_store_from_config(cfg)


def _tool_catalog() -> list[dict[str, str]]:
    from pawn_agent.core.sallm_tools import build_pawn_clitools  # noqa: PLC0415

    out = []
    for name, tool in sorted(build_pawn_clitools().items()):
        summary = str(getattr(tool, "summary", "") or "")
        out.append({"name": name, "summary": summary.split(". ")[0][:200]})
    return out


def _builtin_rows(ov: us.SkillOverlay) -> list[dict[str, Any]]:
    from pawn_agent.core.sallm_skills import builtin_skills  # noqa: PLC0415

    rows = []
    for skill in builtin_skills():
        override = ov.builtin_overrides.get(skill.name)
        enabled = True if override is None or skill.name == "converse" else override.enabled
        auto = skill.auto_select
        if override is not None and override.auto_select is not None:
            auto = bool(override.auto_select)
        rows.append(
            {
                "slug": skill.name,
                "kind": "builtin",
                "origin": "builtin",
                "title": skill.name.replace("_", " ").capitalize(),
                "description": skill.description,
                "tools": list(skill.tools) if skill.tools is not None else None,
                "instructions": skill.prompt,
                "status": "active" if enabled else "disabled",
                "enabled": enabled,
                "auto_select": auto,
                "locked": skill.name == "converse",
                "commands": [],
            }
        )
    return rows


def list_payload(cfg: Any, *, store: Any = None) -> dict[str, Any]:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415

    ov = us.overlay(cfg, store=store, force=True)
    try:
        proposals = sp.pending(cfg, store=store)
    except Exception as exc:  # noqa: BLE001 — the page still lists skills
        logger.warning("skill proposals not listed: %s", exc)
        proposals = []
    try:
        from pawn_server.core.browser import workflows as wf  # noqa: PLC0415

        flows = wf.list_workflows(cfg, store=store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("workflows not listed: %s", exc)
        flows = []
    return {
        "dir": us.skills_dir(cfg),
        "user": [e.as_dict() for e in ov.entries],
        "proposals": proposals,
        "workflows": flows,
        "builtin": _builtin_rows(ov),
        "tools": _tool_catalog(),
        "templates": list_templates(),
    }


def slash_payload(cfg: Any, *, store: Any = None) -> dict[str, Any]:
    ov = us.overlay(cfg, store=store)
    skills = []
    for entry in ov.active():
        skills.append(
            {
                "command": entry.defn.commands[-1],
                "aliases": list(entry.defn.commands[:-1]),
                "usage": f"{entry.defn.commands[-1]} <request>",
                "help": entry.defn.title
                + (": " + entry.defn.description if entry.defn.description else ""),
                "skill": entry.defn.slug,
            }
        )
    return {"builtin": BUILTIN_COMMANDS, "skills": skills}


def _entry_or_404(cfg: Any, slug: str, *, store: Any = None) -> us.SkillEntry:
    ov = us.overlay(cfg, store=store, force=True)
    entry = ov.get(slug)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"skill {slug!r} not found")
    return entry


def get_payload(cfg: Any, slug: str, *, store: Any = None) -> dict[str, Any]:
    return _entry_or_404(cfg, slug, store=store).as_dict()


_EDITABLE = (
    "name", "title", "description", "instructions", "tools", "workflows", "slash",
    "auto_select", "autonomy", "voice",
)  # fmt: skip


def save_skill(
    cfg: Any,
    body: dict[str, Any],
    *,
    slug: Optional[str] = None,
    store: Any = None,
    origin: str = "user",
) -> dict[str, Any]:
    """Create (``slug`` None) or replace one skill note; returns the entry."""
    store = store if store is not None else _store(cfg)
    unknown = set(body) - set(_EDITABLE) - {"approve", "enabled"}
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown fields: {sorted(unknown)}")
    name = us.slugify(str(body.get("name") or slug or body.get("title") or ""))
    if not name:
        raise HTTPException(status_code=422, detail="name is required")
    if slug is not None and name != slug:
        raise HTTPException(
            status_code=422, detail="renaming a skill is not supported; create a new one"
        )
    key = us.skill_key(cfg, name)
    exists = store.exists(key)
    if slug is None and exists:
        raise HTTPException(status_code=409, detail=f"skill {name!r} already exists")
    if slug is not None and not exists:
        raise HTTPException(status_code=404, detail=f"skill {slug!r} not found")
    text = us.render_skill_note(
        name=name,
        title=str(body.get("title") or ""),
        description=str(body.get("description") or ""),
        instructions=str(body.get("instructions") or ""),
        tools=[str(t) for t in (body.get("tools") or [])],
        workflows=[str(w) for w in (body.get("workflows") or [])],
        slash=str(body.get("slash") or ""),
        auto_select=bool(body.get("auto_select", True)),
        autonomy=str(body.get("autonomy") or "confirm"),
        voice=bool(body.get("voice", False)),
    )
    defn = us.parse_skill_note(
        key, text, known_tools=us.known_tool_names(), builtin_names=us.builtin_skill_names()
    )
    if defn.errors:
        raise HTTPException(status_code=422, detail={"errors": list(defn.errors)})
    store.write(key, text, skip_guards=True)
    changes: dict[str, Any] = {"path": key, "sha256_seen": defn.sha256, "last_error": None}
    if slug is None:
        changes["origin"] = origin
    if body.get("approve", True) and origin == "user":
        changes.update(sha256_approved=defn.sha256, approved_at=_now())
        changes["enabled"] = bool(body.get("enabled", True))
    changes["autonomy"] = defn.autonomy
    us.save_state(cfg.db_dsn, name, **changes)
    return get_payload(cfg, name, store=store)


def approve_skill(cfg: Any, slug: str, sha256: str, *, store: Any = None) -> dict[str, Any]:
    entry = _entry_or_404(cfg, slug, store=store)
    if entry.defn.errors:
        raise HTTPException(status_code=422, detail={"errors": list(entry.defn.errors)})
    if not sha256 or sha256 != entry.defn.sha256:
        raise HTTPException(
            status_code=409,
            detail="the note changed since you reviewed it; reload and approve again",
        )
    us.save_state(
        cfg.db_dsn,
        slug,
        path=entry.defn.path,
        sha256_approved=sha256,
        sha256_seen=sha256,
        approved_at=_now(),
        enabled=True,
        autonomy=(
            entry.defn.autonomy if entry.state.autonomy not in us.AUTONOMY else entry.state.autonomy
        ),
    )
    return get_payload(cfg, slug, store=store)


def patch_skill(cfg: Any, slug: str, body: dict[str, Any], *, store: Any = None) -> dict[str, Any]:
    """Switches only: ``enabled``, ``auto_select``, ``autonomy`` (built-ins: first two)."""
    from pawn_agent.core.sallm_skills import builtin_skills  # noqa: PLC0415

    allowed = {"enabled", "auto_select", "autonomy"}
    unknown = set(body) - allowed
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown fields: {sorted(unknown)}")
    builtin = {s.name for s in builtin_skills()}
    changes: dict[str, Any] = {}
    if "enabled" in body:
        changes["enabled"] = bool(body["enabled"])
    if "auto_select" in body:
        changes["auto_select"] = None if body["auto_select"] is None else bool(body["auto_select"])
    if slug in builtin:
        if slug == "converse":
            raise HTTPException(status_code=422, detail="converse cannot be changed")
        if "autonomy" in body:
            raise HTTPException(status_code=422, detail="built-in skills have no autonomy")
        if "enabled" not in changes:
            current = us.current().builtin_overrides.get(slug)
            changes["enabled"] = True if current is None else current.enabled
        us.save_state(cfg.db_dsn, slug, origin="builtin", **changes)
        payload = list_payload(cfg, store=store)
        return next(row for row in payload["builtin"] if row["slug"] == slug)
    entry = _entry_or_404(cfg, slug, store=store)
    if "autonomy" in body:
        value = str(body["autonomy"] or "").lower()
        if value not in us.AUTONOMY:
            raise HTTPException(
                status_code=422, detail=f"autonomy must be one of {', '.join(us.AUTONOMY)}"
            )
        if value == "auto" and entry.defn.autonomy != "auto":
            raise HTTPException(
                status_code=422,
                detail="the skill note asks for confirm; edit it to autonomy: auto first",
            )
        changes["autonomy"] = value
    us.save_state(cfg.db_dsn, slug, path=entry.defn.path, **changes)
    return get_payload(cfg, slug, store=store)


def delete_skill(cfg: Any, slug: str, *, store: Any = None) -> dict[str, Any]:
    store = store if store is not None else _store(cfg)
    entry = _entry_or_404(cfg, slug, store=store)
    try:
        store.delete(entry.defn.path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("skill note delete failed %s: %s", entry.defn.path, exc)
    us.delete_state(cfg.db_dsn, slug)
    return {"deleted": slug}


# ── proposals (written by Pawn with skill_propose) ─────────────────────────


def proposal_payload(cfg: Any, slug: str, *, store: Any = None) -> dict[str, Any]:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415

    info = sp.detail(cfg, slug, store=store)
    if info is None:
        raise HTTPException(status_code=404, detail=f"no proposal for {slug!r}")
    return info


def approve_proposal(cfg: Any, slug: str, sha256: str, *, store: Any = None) -> dict[str, Any]:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415

    try:
        sp.approve(cfg, slug, sha256, store=store)
    except sp.ProposalError as exc:
        code = 404 if "no pending proposal" in str(exc) else 409
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return get_payload(cfg, us.slugify(slug), store=store)


def reject_proposal(cfg: Any, slug: str, *, store: Any = None) -> dict[str, Any]:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415

    return sp.reject(cfg, slug, store=store)


# ── templates ───────────────────────────────────────────────────────────────


def list_templates() -> list[dict[str, Any]]:
    out = []
    if not TEMPLATES_DIR.is_dir():
        return out
    for path in sorted(TEMPLATES_DIR.glob("*.md")):
        defn = us.parse_skill_note(path.name, path.read_text(encoding="utf-8"))
        out.append(
            {
                "id": path.stem,
                "title": defn.title,
                "description": defn.description,
                "slash": defn.slash,
                "tools": list(defn.tools),
                "workflows": list(defn.workflows),
            }
        )
    return out


def install_template(cfg: Any, template_id: str, *, store: Any = None) -> dict[str, Any]:
    path = TEMPLATES_DIR / f"{us.slugify(template_id)}.md"
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"template {template_id!r} not found")
    defn = us.parse_skill_note(path.name, path.read_text(encoding="utf-8"))
    body = {
        "name": defn.slug,
        "title": defn.title,
        "description": defn.description,
        "instructions": defn.instructions,
        "tools": list(defn.tools),
        "workflows": list(defn.workflows),
        "slash": defn.slash,
        "auto_select": defn.auto_select,
        "autonomy": defn.autonomy,
        "voice": defn.voice,
        # Templates that need browser workflows wait until those exist.
        "approve": not defn.workflows,
    }
    store = store if store is not None else _store(cfg)
    save_skill(cfg, body, store=store, origin="user")
    us.save_state(cfg.db_dsn, defn.slug, origin="template")
    return get_payload(cfg, defn.slug, store=store)


# ── router ──────────────────────────────────────────────────────────────────


# ── workflows ─────────────────────────────────────────────────────────────


def _workflow_or_404(cfg: Any, slug: str, store: Any = None) -> dict[str, Any]:
    from pawn_server.core.browser import workflows as wf  # noqa: PLC0415

    for row in wf.list_workflows(cfg, store=store):
        if row["slug"] == slug:
            return row
    raise HTTPException(status_code=404, detail=f"workflow {slug!r} not found")


def approve_workflow(cfg: Any, slug: str, sha256: str, *, store: Any = None) -> dict[str, Any]:
    from pawn_server.core.browser import workflows as wf  # noqa: PLC0415

    row = _workflow_or_404(cfg, slug, store)
    if row.get("status") == "invalid":
        raise HTTPException(status_code=422, detail=row.get("error") or "invalid workflow")
    if not sha256 or sha256 != row["sha256"]:
        raise HTTPException(
            status_code=409, detail="the workflow changed since you opened it; review it again"
        )
    wf.approve_workflow(cfg.db_dsn, slug, sha256)
    return _workflow_or_404(cfg, slug, store)


def patch_workflow(
    cfg: Any, slug: str, body: dict[str, Any], *, store: Any = None
) -> dict[str, Any]:
    from pawn_server.core.browser import workflows as wf  # noqa: PLC0415

    unknown = set(body) - {"autonomy", "runs_on", "approved"}
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown fields: {sorted(unknown)}")
    _workflow_or_404(cfg, slug, store)
    changes: dict[str, Any] = {}
    if "autonomy" in body:
        if body["autonomy"] not in wf.AUTONOMY:
            raise HTTPException(status_code=422, detail="autonomy must be confirm or auto")
        changes["autonomy"] = body["autonomy"]
    if "runs_on" in body:
        changes["runs_on"] = str(body["runs_on"] or "").strip() or None
    if body.get("approved") is False:
        changes.update(sha256_approved=None, approved_at=None)
    if changes:
        wf.save_workflow_state(cfg.db_dsn, slug, **changes)
    return _workflow_or_404(cfg, slug, store)


def workflow_action(cfg: Any, run_id: str, verb: str) -> dict[str, Any]:
    from pawn_server.core.browser import workflows as wf  # noqa: PLC0415

    try:
        if verb == "approve":
            from pawn_server.core.browser.workflow_followup import continue_chat  # noqa: PLC0415

            return wf.approve_action(cfg, run_id, follow_up=continue_chat)
        if verb == "reject":
            return wf.reject_action(cfg, run_id)
    except wf.ActionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    view = wf.get_run(cfg.db_dsn, run_id)
    if view is None:
        raise HTTPException(status_code=404, detail=f"no workflow action {run_id}")
    return view


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/v1/portal", tags=["portal"], dependencies=[Depends(require_token)])

    @router.get("/skills")
    async def skills_list(cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(list_payload, cfg)

    @router.get("/slash")
    async def slash_list(cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(slash_payload, cfg)

    @router.post("/skills", status_code=201)
    async def skills_create(body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(save_skill, cfg, body)

    @router.post("/skills/templates/{template_id}", status_code=201)
    async def skills_install(template_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(install_template, cfg, template_id)

    @router.get("/skills/proposals/{slug}")
    async def skills_proposal(slug: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(proposal_payload, cfg, slug)

    @router.post("/skills/proposals/{slug}/approve")
    async def skills_proposal_approve(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(approve_proposal, cfg, slug, str(body.get("sha256") or ""))

    @router.post("/skills/proposals/{slug}/reject")
    async def skills_proposal_reject(slug: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(reject_proposal, cfg, slug)

    @router.get("/skills/{slug}")
    async def skills_get(slug: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(get_payload, cfg, slug)

    @router.put("/skills/{slug}")
    async def skills_put(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(save_skill, cfg, body, slug=slug)

    @router.patch("/skills/{slug}")
    async def skills_patch(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(patch_skill, cfg, slug, body)

    @router.post("/skills/{slug}/approve")
    async def skills_approve(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(approve_skill, cfg, slug, str(body.get("sha256") or ""))

    @router.delete("/skills/{slug}")
    async def skills_delete(slug: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(delete_skill, cfg, slug)

    @router.get("/workflows/actions/{run_id}")
    async def workflow_action_get(run_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(workflow_action, cfg, run_id, "get")

    @router.post("/workflows/actions/{run_id}/approve")
    async def workflow_action_approve(run_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(workflow_action, cfg, run_id, "approve")

    @router.post("/workflows/actions/{run_id}/reject")
    async def workflow_action_reject(run_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(workflow_action, cfg, run_id, "reject")

    @router.get("/workflows/{slug}")
    async def workflow_get(slug: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await asyncio.to_thread(_workflow_or_404, cfg, slug)

    @router.patch("/workflows/{slug}")
    async def workflow_patch(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(patch_workflow, cfg, slug, body)

    @router.post("/workflows/{slug}/approve")
    async def workflow_approve(
        slug: str, body: dict[str, Any] = Body(...), cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await asyncio.to_thread(approve_workflow, cfg, slug, str(body.get("sha256") or ""))

    return router
