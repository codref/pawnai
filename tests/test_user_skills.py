"""User skills: notes, hash approval, registry merge, slash commands, portal API."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from pawn_agent.core import user_skills as us
from pawn_agent.core.coworker.slash import resolve_chat_message, resolve_skill_command
from pawn_agent.core.sallm_skills import build_pawn_skills
from pawn_core.vault import VaultNotFound
from pawn_server.core import skills_api

NOTE = """---
pawn: skill
name: teams_message
title: Message a colleague
description: Send a Teams chat message to a named colleague.
slash: /teams
auto_select: false
tools: [people_show, knowledge_search]
autonomy: confirm
voice: false
---
## Instructions
Resolve the colleague with people_show, then draft the message.
"""


class MemStore:
    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files = dict(files or {})

    def read(self, key: str) -> str:
        if key not in self.files:
            raise VaultNotFound(key)
        return self.files[key]

    def write(self, key: str, body: str, skip_guards: bool = False) -> None:
        self.files[key] = body

    def exists(self, key: str) -> bool:
        return key in self.files

    def delete(self, key: str) -> None:
        self.files.pop(key, None)

    def list(self, prefix: str = "", *, suffix: str = ".md") -> list[str]:
        return sorted(k for k in self.files if k.startswith(prefix) and k.endswith(suffix))


@pytest.fixture()
def states(monkeypatch):
    """In-memory agent_user_skills table."""
    table: dict[str, us.SkillState] = {}

    def load(_dsn):
        return dict(table)

    def save(_dsn, slug, **changes):
        base = table.get(slug) or us.SkillState(slug=slug, origin=changes.get("origin") or "user")
        table[slug] = replace(base, **changes)
        us.invalidate()
        return table[slug]

    def delete(_dsn, slug):
        us.invalidate()
        return table.pop(slug, None) is not None

    monkeypatch.setattr(us, "load_states", load)
    monkeypatch.setattr(us, "save_state", save)
    monkeypatch.setattr(us, "delete_state", delete)
    us.reset_cache_for_tests()
    yield table
    us.reset_cache_for_tests()


def _cfg():
    return SimpleNamespace(
        vault=SimpleNamespace(agent_root="Pawn"),
        db_dsn="postgresql://unused",
        coworker=SimpleNamespace(enabled=False),
    )


KEY = "Pawn/Skills/teams_message.md"


# ── parsing and hash ─────────────────────────────────────────────────────────


def test_parse_valid_note() -> None:
    d = us.parse_skill_note(KEY, NOTE, known_tools=us.known_tool_names(), builtin_names=["browse"])
    assert d.errors == ()
    assert d.slug == "teams_message"
    assert d.commands == ("/teams_message", "/teams")
    assert d.auto_select is False
    assert d.tools == ("people_show", "knowledge_search")
    assert "people_show" in d.instructions


def test_parse_rejects_unknown_tools_reserved_slash_and_builtin_names() -> None:
    bad = NOTE.replace("people_show, knowledge_search", "people_show, rm_rf").replace(
        "/teams", "/idea"
    )
    d = us.parse_skill_note(KEY, bad, known_tools=us.known_tool_names())
    joined = " ".join(d.errors)
    assert "unknown tools: rm_rf" in joined
    assert "built-in command" in joined
    clash = us.parse_skill_note(
        KEY, NOTE.replace("teams_message", "browse"), builtin_names=["browse"]
    )
    assert any("built-in skill" in e for e in clash.errors)
    missing = us.parse_skill_note(KEY, "no frontmatter")
    assert any("pawn: skill" in e for e in missing.errors)


def test_hash_covers_behaviour_not_title() -> None:
    a = us.parse_skill_note(KEY, NOTE)
    retitled = us.parse_skill_note(KEY, NOTE.replace("Message a colleague", "Ping"))
    assert a.sha256 == retitled.sha256
    for old, new in [
        ("then draft", "then send"),
        ("knowledge_search]", "knowledge_search, note_write]"),
        ("/teams", "/tm"),
        ("autonomy: confirm", "autonomy: auto"),
    ]:
        assert us.parse_skill_note(KEY, NOTE.replace(old, new)).sha256 != a.sha256, old


def test_render_round_trips() -> None:
    text = us.render_skill_note(
        name="Daily brief",
        description="d",
        instructions="Do it.",
        tools=["planner_day"],
        slash="brief",
    )
    d = us.parse_skill_note("Pawn/Skills/daily_brief.md", text)
    assert d.errors == ()
    assert (d.slug, d.slash, d.tools) == ("daily_brief", "/brief", ("planner_day",))


# ── overlay and registry ─────────────────────────────────────────────────────


def test_status_follows_approved_hash(states) -> None:
    store = MemStore({KEY: NOTE})
    ov = us.overlay(_cfg(), store=store, force=True)
    assert ov.get("teams_message").status == "needs_approval"
    assert ov.active() == []

    digest = ov.get("teams_message").defn.sha256
    states["teams_message"] = us.SkillState(
        slug="teams_message", enabled=True, sha256_approved=digest,
        approved_at=datetime.now(timezone.utc),
    )  # fmt: skip
    ov = us.overlay(_cfg(), store=store, force=True)
    assert ov.get("teams_message").status == "active"
    v1 = ov.version

    store.files[KEY] = NOTE.replace("then draft", "then send at once")
    ov = us.overlay(_cfg(), store=store, force=True)
    assert ov.get("teams_message").status == "changed"
    assert ov.active() == []
    assert ov.version > v1


def test_registry_merges_active_user_skills(states) -> None:
    store = MemStore({KEY: NOTE})
    digest = us.parse_skill_note(KEY, NOTE).sha256
    states["teams_message"] = us.SkillState(
        slug="teams_message", enabled=True, sha256_approved=digest
    )
    states["library"] = us.SkillState(slug="library", origin="builtin", enabled=False)
    states["browse"] = us.SkillState(
        slug="browse", origin="builtin", enabled=True, auto_select=False
    )
    us.overlay(_cfg(), store=store, force=True)

    reg = build_pawn_skills()
    assert "teams_message" in reg.names()
    assert reg.get("teams_message").tools == ("people_show", "knowledge_search")
    assert "Active skill: teams_message" in reg.get("teams_message").prompt
    # auto_select false: callable by slash only, hidden from the controller.
    assert "teams_message" not in reg.descriptions()
    assert "library" not in reg.names()
    assert "- browse:" not in reg.descriptions()
    assert "- sessions:" in reg.descriptions()
    assert reg.overlay_version == us.current().version
    # Voice agents only get skills marked voice: true.
    assert "teams_message" not in build_pawn_skills(voice=True).names()


def test_slash_clash_keeps_older_approval(states) -> None:
    other = NOTE.replace("teams_message", "teams_two")
    key2 = "Pawn/Skills/teams_two.md"
    store = MemStore({KEY: NOTE, key2: other})
    early = datetime(2026, 1, 1, tzinfo=timezone.utc)
    late = datetime(2026, 2, 1, tzinfo=timezone.utc)
    for slug, text, at in (("teams_message", NOTE, early), ("teams_two", other, late)):
        states[slug] = us.SkillState(
            slug=slug,
            enabled=True,
            sha256_approved=us.parse_skill_note("x", text).sha256,
            approved_at=at,
        )
    ov = us.overlay(_cfg(), store=store, force=True)
    assert ov.by_command("/teams").defn.slug == "teams_message"
    assert ov.get("teams_two").status == "invalid"


def test_refresh_skills_pops_removed_skill(states) -> None:
    from pawn_agent.core.sallm_session import SallmChatSession

    class Repo:
        def __init__(self):
            self.stack = ["converse", "teams_message"]

        def active_skill(self, _sid):
            return self.stack[-1]

        def pop_skill(self, _sid):
            return self.stack.pop() if len(self.stack) > 1 else None

        def replace_skill(self, _sid, name):
            self.stack[-1] = name

    agent = SimpleNamespace(skills=SimpleNamespace(overlay_version=-1), repo=Repo())
    fake = SimpleNamespace(_agent=agent, _cfg=_cfg(), _voice=None, conversation_id="c1")
    us.set_overlay_for_tests(us.SkillOverlay(version=7))
    import pawn_agent.core.user_skills as mod

    original = mod.overlay
    mod.overlay = lambda cfg, **kw: mod.current()
    try:
        assert SallmChatSession.refresh_skills(fake) is True
        assert agent.repo.stack == ["converse"]
        assert agent.skills.overlay_version == 7
        assert SallmChatSession.refresh_skills(fake) is False
    finally:
        mod.overlay = original


# ── slash commands ───────────────────────────────────────────────────────────


def _active_overlay(states, store):
    digest = us.parse_skill_note(KEY, NOTE).sha256
    states["teams_message"] = us.SkillState(
        slug="teams_message", enabled=True, sha256_approved=digest
    )
    return us.overlay(_cfg(), store=store, force=True)


def test_slash_pins_skill(states) -> None:
    store = MemStore({KEY: NOTE})
    _active_overlay(states, store)
    res = asyncio.run(
        resolve_skill_command(_cfg(), "/teams tell Marco the deck is ready", store=store)
    )
    assert (res.mode, res.text, res.skill, res.rewritten) == (
        "prompt", "tell Marco the deck is ready", "teams_message", True,
    )  # fmt: skip
    bare = asyncio.run(resolve_skill_command(_cfg(), "/teams_message", store=store))
    assert bare.skill == "teams_message" and "Ask me" in bare.text
    assert asyncio.run(resolve_skill_command(_cfg(), "/nothing here", store=store)) is None


def test_slash_for_unapproved_skill_says_why(states) -> None:
    store = MemStore({KEY: NOTE})
    _active_overlay(states, store)
    states["teams_message"] = us.SkillState(
        slug="teams_message", enabled=True, sha256_approved="stale"
    )
    us.overlay(_cfg(), store=store, force=True)
    res = asyncio.run(
        resolve_skill_command(_cfg(), "/teams tell Marco the deck is ready", store=store)
    )
    assert res.mode == "reply" and not res.skill
    assert "waits for your approval" in res.text and "/teams" in res.text


def test_skills_listing_and_builtins_win(states) -> None:
    store = MemStore({KEY: NOTE})
    _active_overlay(states, store)
    listing = asyncio.run(resolve_chat_message(_cfg(), "/skills", store=store))
    assert listing.mode == "reply" and "/teams" in listing.text
    plain = asyncio.run(resolve_chat_message(_cfg(), "hello there", store=store))
    assert plain.mode == "prompt" and plain.skill == ""
    via = asyncio.run(resolve_chat_message(_cfg(), "/teams hi Ada", store=store))
    assert via.skill == "teams_message"


# ── portal API ───────────────────────────────────────────────────────────────


def _body(**extra):
    body = {
        "name": "standup_lite",
        "title": "Standup",
        "description": "Prepare a standup update.",
        "instructions": "Call planner_day, then write three short parts.",
        "tools": ["planner_day"],
        "slash": "/su",
    }
    body.update(extra)
    return body


def test_portal_save_approves_and_edit_requires_reapproval(states) -> None:
    store = MemStore()
    cfg = _cfg()
    out = skills_api.save_skill(cfg, _body(), store=store)
    assert out["status"] == "active"
    assert "Pawn/Skills/standup_lite.md" in store.files

    with pytest.raises(HTTPException) as dup:
        skills_api.save_skill(cfg, _body(), store=store)
    assert dup.value.status_code == 409

    # An edit in Obsidian (or by the agent) takes it offline until approved.
    store.files["Pawn/Skills/standup_lite.md"] += "\nAlso send it to the team.\n"
    entry = skills_api.get_payload(cfg, "standup_lite", store=store)
    assert entry["status"] == "changed"
    with pytest.raises(HTTPException) as stale:
        skills_api.approve_skill(cfg, "standup_lite", "deadbeef", store=store)
    assert stale.value.status_code == 409
    ok = skills_api.approve_skill(cfg, "standup_lite", entry["sha256"], store=store)
    assert ok["status"] == "active"


def test_portal_rejects_bad_notes_and_auto_without_note(states) -> None:
    store = MemStore()
    cfg = _cfg()
    with pytest.raises(HTTPException) as bad:
        skills_api.save_skill(cfg, _body(tools=["no_such_tool"]), store=store)
    assert bad.value.status_code == 422
    skills_api.save_skill(cfg, _body(), store=store)
    with pytest.raises(HTTPException):
        skills_api.patch_skill(cfg, "standup_lite", {"autonomy": "auto"}, store=store)
    off = skills_api.patch_skill(cfg, "standup_lite", {"enabled": False}, store=store)
    assert off["status"] == "disabled"


def test_portal_builtin_toggle_and_listing(states) -> None:
    store = MemStore()
    cfg = _cfg()
    row = skills_api.patch_skill(cfg, "library", {"enabled": False}, store=store)
    assert row["enabled"] is False and row["status"] == "disabled"
    with pytest.raises(HTTPException):
        skills_api.patch_skill(cfg, "converse", {"enabled": False}, store=store)
    payload = skills_api.list_payload(cfg, store=store)
    assert {t["name"] for t in payload["tools"]} >= {"planner_day", "note_write"}
    assert any(r["slug"] == "converse" and r["locked"] for r in payload["builtin"])
    assert {t["id"] for t in payload["templates"]} >= {"standup", "follow_up"}


def test_templates_install_and_slash_payload(states) -> None:
    store = MemStore()
    cfg = _cfg()
    for tpl in skills_api.list_templates():
        defn = us.parse_skill_note(
            "x.md",
            (skills_api.TEMPLATES_DIR / f"{tpl['id']}.md").read_text(),
            known_tools=us.known_tool_names(),
        )
        assert defn.errors == (), tpl["id"]
    out = skills_api.install_template(cfg, "standup", store=store)
    assert out["status"] == "active" and out["origin"] == "template"
    slash = skills_api.slash_payload(cfg, store=store)
    assert any(s["command"] == "/standup" for s in slash["skills"])
    assert any(c["command"] == "/idea" for c in slash["builtin"])
    gone = skills_api.delete_skill(cfg, "standup", store=store)
    assert gone == {"deleted": "standup"} and not store.files


# ── proposals (phase 2) ──────────────────────────────────────────────────────

from pawn_agent.core import skill_proposals as sp  # noqa: E402


@pytest.fixture()
def items(monkeypatch):
    """In-memory coworker items for skill_proposal rows."""
    from pawn_agent.core.coworker import db as itemdb

    rows: dict[str, dict] = {}

    def insert_item(_dsn, **fields):
        iid = f"i{len(rows) + 1}"
        row = {"id": iid, "short_id": iid, "created_at": None, **fields}
        rows[iid] = row
        return row

    def update_item(_dsn, item_id, **fields):
        rows[item_id].update(fields)
        return rows[item_id]

    def list_items(
        _dsn, *, statuses=None, kind=None, source_kind=None, source_ref=None, limit=100, **_
    ):
        out = [
            r
            for r in rows.values()
            if (statuses is None or r["status"] in statuses)
            and (kind is None or r["kind"] == kind)
            and (source_kind is None or r["source_kind"] == source_kind)
            and (source_ref is None or r["source_ref"] == source_ref)
        ]
        return list(reversed(out))[:limit]

    monkeypatch.setattr(itemdb, "insert_item", insert_item)
    monkeypatch.setattr(itemdb, "update_item", update_item)
    monkeypatch.setattr(itemdb, "list_items", list_items)
    monkeypatch.setattr(itemdb, "get_item", lambda _dsn, iid: rows.get(iid))
    return rows


def _propose(store, **extra):
    args = dict(
        name="weekly_digest",
        description="Summarise the week.",
        instructions="1. sessions_list --limit 10\n2. Summarise.",
        tools=["sessions_list"],
        slash="/digest",
        conversation="chat:abc",
        store=store,
    )
    args.update(extra)
    return sp.propose(_cfg(), **args)


def test_propose_writes_draft_and_item_not_live(states, items) -> None:
    store = MemStore()
    out = _propose(store)
    assert out["draft"] == "Pawn/Skills/Proposals/weekly_digest.md"
    assert "Pawn/Skills/weekly_digest.md" not in store.files
    (item,) = items.values()
    assert item["kind"] == "skill_proposal" and item["lane"] == "approvals"
    assert item["payload"]["sha256"] == out["sha256"]
    # Drafts in the sub-folder are not skills.
    assert us.overlay(_cfg(), store=store, force=True).entries == ()
    refs = sp.for_conversation(_cfg(), "chat:abc", 0)
    assert [r["slug"] for r in refs] == ["weekly_digest"]
    assert sp.for_conversation(_cfg(), "chat:other", 0) == []


def test_propose_reports_all_errors(states, items) -> None:
    with pytest.raises(sp.ProposalError) as exc:
        _propose(MemStore(), tools=["nope"], slash="/idea", description="")
    msg = str(exc.value)
    assert "unknown tools" in msg and "built-in command" in msg and "description" in msg
    with pytest.raises(sp.ProposalError):
        _propose(MemStore(), name="browse")


def test_newer_proposal_replaces_older(states, items) -> None:
    store = MemStore()
    first = _propose(store)
    second = _propose(store, instructions="1. sessions_list\n2. Shorter.")
    assert first["sha256"] != second["sha256"]
    statuses = sorted(r["status"] for r in items.values())
    assert statuses == ["dismissed", "new"]
    with pytest.raises(sp.ProposalError):
        sp.approve(_cfg(), "weekly_digest", first["sha256"], store=store)


def test_approve_copies_draft_and_activates(states, items) -> None:
    store = MemStore()
    out = _propose(store)
    done = sp.approve(_cfg(), "weekly_digest", out["sha256"], store=store)
    assert done["status"] == "active"
    assert "Pawn/Skills/weekly_digest.md" in store.files
    assert "Pawn/Skills/Proposals/weekly_digest.md" not in store.files
    entry = us.overlay(_cfg(), store=store, force=True).get("weekly_digest")
    assert (
        entry.status == "active" and entry.state.origin == "agent" and entry.autonomy == "confirm"
    )
    assert all(r["status"] == "filed" for r in items.values())


def test_change_keeps_live_skill_until_approved(states, items) -> None:
    store = MemStore()
    sp.approve(_cfg(), "weekly_digest", _propose(store)["sha256"], store=store)
    change = _propose(store, instructions="1. sessions_list\n2. Also email it.")
    assert change["change"] is True
    ov = us.overlay(_cfg(), store=store, force=True)
    assert ov.get("weekly_digest").status == "active"
    info = sp.detail(_cfg(), "weekly_digest", store=store)
    assert "+2. Also email it." in info["diff"] and "-2. Summarise." in info["diff"]
    with pytest.raises(sp.ProposalError):  # identical to the live note
        _propose(store, instructions="1. sessions_list --limit 10\n2. Summarise.")
    res = sp.reject(_cfg(), "weekly_digest", store=store)
    assert res["rejected"] is True
    assert us.overlay(_cfg(), store=store, force=True).get("weekly_digest").status == "active"


def test_inbox_actions_resolve_proposals(states, items) -> None:
    store = MemStore()
    _propose(store)
    item = next(iter(items.values()))
    msg = sp.resolve_item(_cfg(), item, "approve", store=store)
    assert "is on (/digest)" in msg
    _propose(store, name="other_skill", slash="/other")
    other = [r for r in items.values() if r["source_ref"] == "other_skill"][0]
    assert "Rejected" in sp.resolve_item(_cfg(), other, "reject", store=store)
    assert other["status"] == "dismissed"


def test_portal_proposal_routes(states, items) -> None:
    store = MemStore()
    out = _propose(store)
    listing = skills_api.list_payload(_cfg(), store=store)
    assert [p["slug"] for p in listing["proposals"]] == ["weekly_digest"]
    with pytest.raises(HTTPException) as stale:
        skills_api.approve_proposal(_cfg(), "weekly_digest", "bad", store=store)
    assert stale.value.status_code == 409
    row = skills_api.approve_proposal(_cfg(), "weekly_digest", out["sha256"], store=store)
    assert row["status"] == "active"
    with pytest.raises(HTTPException) as gone:
        skills_api.proposal_payload(_cfg(), "weekly_digest", store=store)
    assert gone.value.status_code == 404


def test_skill_builder_registered_with_its_tools() -> None:
    from pawn_agent.core.sallm_tools import CONVERSATION_TOOLS, build_pawn_clitools

    reg = build_pawn_skills()
    tools = build_pawn_clitools()
    assert set(reg.get("skill_builder").tools) <= set(tools)
    assert "skill_propose" in CONVERSATION_TOOLS
    # Web-page skills are built on workflows, so the builder can make one.
    assert {"workflows_list", "workflow_propose", "browser_open"} <= set(
        reg.get("skill_builder").tools
    )
    assert "page_agent" in reg.get("skill_builder").prompt


def test_user_skill_prompt_keeps_to_its_route() -> None:
    from pawn_agent.core.user_skills import parse_skill_note, skill_prompt

    defn = parse_skill_note(
        "Pawn/Skills/copilot.md",
        "---\npawn: skill\ndescription: Ask Copilot\nworkflows: [m365-copilot]\n---\nAsk it.\n",
    )
    text = skill_prompt(defn)
    assert "Never reach the answer another way" in text


def test_skill_cli_propose_and_list(states, items, monkeypatch, tmp_path, capsys) -> None:
    from pawn_agent.tools.cli import skills as cli

    store = MemStore()
    monkeypatch.setattr(cli, "load_agent_config", lambda _p=None: _cfg())
    monkeypatch.setattr(sp, "_store", lambda cfg, s: store)
    monkeypatch.setattr(
        us,
        "overlay",
        lambda cfg, **kw: us.build_overlay(
            us.scan_skill_notes(store, cfg), us.load_states(""), version=1
        ),
    )
    body = tmp_path / "skill.md"
    body.write_text("1. sessions_list\n2. Summarise.")
    code = cli.main([
        "propose", "--name", "weekly_digest", "--description", "Summarise the week.",
        "--instructions-file", str(body), "--tools", "sessions_list", "--conversation", "chat:x",
    ])  # fmt: skip
    assert code == 0 and "waits for the user's approval" in capsys.readouterr().out
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "Proposals waiting" in out and "weekly_digest" in out
    assert (
        cli.main(
            ["propose", "--name", "x", "--description", "d", "--instructions", "i", "--tools", "zz"]
        )
        == 1
    )
    assert "unknown tools" in capsys.readouterr().out
