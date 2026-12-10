"""Browser workflows: note format, hash, slot code, browse_flow, approvals."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi import HTTPException

from pawn_agent.utils.config import BrowseConfig, DevicesConfig
from pawn_agent.utils.db import AgentUserSkill, BrowseWorkflow, BrowseWorkflowRun, CoworkerItem
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore
from pawn_server.core import device_commands, skills_api
from pawn_server.core.browser import recipes
from pawn_server.core.browser import workflows as wf
from pawn_server.core.browser.runtime import BrowseError
from tests.test_vault_store import FakeS3Client

SPEC = {
    "params": [
        {"name": "recipient", "description": "Who", "example": "Marco"},
        {"name": "text", "description": "The message"},
    ],
    "slots": {
        "message": {"selector": "div[role=textbox]", "role": "write"},
        "sent": {"selector": "div.msg", "role": "read", "mode": "last"},
        "send": {"selector": "button.send", "role": "click"},
    },
    "run": [{"write": "message", "from": "text", "submit": True}, {"read": "sent", "new": True}],
}


def _workflow(**over: Any) -> recipes.Recipe:
    fields = wf.parse_workflow_fields("teams-send", {**SPEC, **over.pop("spec", {})})
    base = dict(
        slug="teams-send",
        name="Send a Teams message",
        start_url="https://teams.example.com/",
        script="await page.fill('#search', params.recipient); return {ok: true};",
        origins=["teams.example.com"],
        read_only=False,
        kind="workflow",
        **fields,
    )
    base.update(over)
    return recipes.Recipe(**base)


class FlowBrowse:
    """Fake Browse: counts grow by one after a submit."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.sent = False

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        self.calls.append((tool, args))
        if tool == "navigate":
            return {"tab": 7, "url": args["url"], "title": "Teams", "status": 200}
        if tool in ("fill", "type"):
            self.sent = self.sent or bool(args.get("submit"))
            return {"ok": True}
        if tool == "click":
            return {"clicked": True}
        if tool == "execute":
            code = args["code"]
            if code.startswith("const params"):
                return {"ok": True}
            if "querySelectorAll(sel[k])" in code:
                return {"message": 1, "sent": 3, "send": 1}
            if "const grab" in code:
                return {
                    "count": 4 if self.sent else 3,
                    "text": "the deck is ready",
                    "timed_out": False,
                }
            return {"ready": True}
        return {"closed": True}


# ── format and hash ───────────────────────────────────────────────────────


def test_plain_recipe_hash_matches_contract() -> None:
    data = json.loads((Path(__file__).parent.parent / "contracts/browse/hash.json").read_text())
    vec = data["vector"]
    r = recipes.Recipe(
        slug="hn",
        name="hn",
        start_url=vec["start_url"],
        script=vec["script"],
        origins=vec["origins"],
        read_only=vec["read_only"],
    )
    assert r.sha256 == vec["sha256"]


def test_workflow_hash_covers_slots_params_and_run() -> None:
    base = _workflow()
    moved = _workflow(
        spec={"slots": {**SPEC["slots"], "message": {"selector": "textarea", "role": "write"}}}
    )
    fewer = _workflow(spec={"run": [{"write": "message", "from": "text"}]})
    assert len({base.sha256, moved.sha256, fewer.sha256}) == 3
    assert wf.acts(base) and not wf.acts(fewer)


def test_workflow_note_round_trips() -> None:
    r = _workflow(steps="Open the chat, type, send.")
    again = recipes.parse_recipe(r.slug, recipes.render_recipe(r))
    assert again.is_workflow and again.sha256 == r.sha256
    assert again.slots["sent"]["mode"] == "last" and again.params[1]["required"] is True


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"slots": {"x": {"selector": "a", "role": "type"}}}, "role must be"),
        ({"slots": {"x": {"role": "read"}}}, "needs a CSS selector"),
        ({"run": [{"write": "message", "from": "nope"}]}, "from a param"),
        ({"run": [{"click": "message"}]}, "needs a click slot"),
        ({"params": [{"name": "Bad Name"}]}, "a-z0-9_"),
    ],
)
def test_bad_workflow_fields_raise(spec: dict, message: str) -> None:
    with pytest.raises(recipes.RecipeError, match=message):
        wf.parse_workflow_fields("x", {**SPEC, **spec})


def test_check_params() -> None:
    r = _workflow()
    assert wf.check_params(r, {"recipient": "Marco", "text": "hi"}) == {
        "recipient": "Marco",
        "text": "hi",
    }
    with pytest.raises(recipes.RecipeError, match="required"):
        wf.check_params(r, {"recipient": "Marco"})
    with pytest.raises(recipes.RecipeError, match="unknown params"):
        wf.check_params(r, {"recipient": "M", "text": "t", "evil": "x"})


def test_setup_code_makes_params_plain_literals() -> None:
    code = wf.setup_code("return params.text;", {"text": "'); alert(1); ('\n</script>"})
    first = code.splitlines()[0]
    assert first.startswith("const params = Object.freeze({")
    assert json.loads(first[len("const params = Object.freeze(") : -2]) == {
        "text": "'); alert(1); ('\n</script>"
    }


def test_slot_codes_quote_selectors() -> None:
    code = wf.slot_read_code('div[data-x="a"]', "stable", after_count=3, wait_ms=1000)
    assert "const AFTER = 3;" in code and "Date.now() + 1000" in code
    # The selector reaches the page only as a JSON string literal, never as code.
    assert json.dumps(json.dumps('div[data-x="a"]'))[1:-1] in code


# ── browse_flow on the browser side ───────────────────────────────────────


def _runner_for(r: recipes.Recipe, browse: FlowBrowse, approved: bool = True):
    def run(args: dict[str, Any]) -> dict[str, Any]:
        clean = device_commands.validate_args("browse_flow", args)
        return wf.run_browse_flow(
            browse, clean, load_recipe=lambda _s: r, is_approved=lambda _s, _h: approved
        )

    return run


def test_flow_run_sets_up_writes_reads_and_closes() -> None:
    r, browse = _workflow(), FlowBrowse()
    out = _runner_for(r, browse)(
        {
            "op": "run",
            "workflow": r.slug,
            "sha256": r.sha256,
            "params": {"recipient": "Marco", "text": "hi"},
        }
    )
    tools = [c[0] for c in browse.calls]
    assert tools[0] == "navigate" and browse.calls[0][1]["readOnly"] is False
    assert browse.calls[0][1]["allowedOrigins"] == ["teams.example.com"]
    assert tools[-1] == "tabs"
    fill = next(a for t, a in browse.calls if t == "fill")
    assert (
        fill["selector"] == "div[role=textbox]" and fill["value"] == "hi" and fill["submit"] is True
    )
    grab = [a["code"] for t, a in browse.calls if t == "execute" and "const grab" in a["code"]][0]
    assert "const AFTER = 3;" in grab
    assert out["slots"]["sent"] == 3 and out["steps"][1]["count"] == 4


def test_flow_refuses_unapproved_or_changed_but_dry_runs() -> None:
    r, browse = _workflow(), FlowBrowse()
    run = _runner_for(r, browse, approved=False)
    with pytest.raises(BrowseError, match="not approved"):
        run({"op": "run", "workflow": r.slug, "sha256": r.sha256, "params": {}})
    with pytest.raises(BrowseError, match="changed"):
        run({"op": "run", "workflow": r.slug, "sha256": "0" * 64, "params": {}, "dry_run": True})
    out = run({"op": "run", "workflow": r.slug, "sha256": r.sha256, "params": {}, "dry_run": True})
    assert out["dry_run"] and "steps" not in out
    assert not any(t in ("fill", "type", "click") for t, _ in browse.calls)


def test_flow_open_keeps_tab_and_slots_need_the_right_role() -> None:
    r, browse = _workflow(), FlowBrowse()
    run = _runner_for(r, browse)
    out = run(
        {
            "op": "open",
            "workflow": r.slug,
            "sha256": r.sha256,
            "params": {"recipient": "M", "text": "t"},
        }
    )
    assert out["tab"] == "7" and not any(t == "tabs" for t, _ in browse.calls)
    with pytest.raises(BrowseError, match="no write slot"):
        run(
            {
                "op": "write",
                "workflow": r.slug,
                "sha256": r.sha256,
                "tab": "7",
                "slot": "sent",
                "text": "x",
            }
        )
    run({"op": "click", "workflow": r.slug, "sha256": r.sha256, "tab": "7", "slot": "send"})
    assert ("click", {"tab": 7, "selector": "button.send", "timeout": 20000}) in browse.calls


def test_browse_flow_args_never_take_selectors() -> None:
    with pytest.raises(device_commands.CommandError, match="Unexpected"):
        device_commands.validate_args(
            "browse_flow",
            {
                "op": "write",
                "workflow": "a",
                "sha256": "0" * 64,
                "tab": "1",
                "slot": "x",
                "selector": "body",
            },
        )
    with pytest.raises(device_commands.CommandError, match="op must be"):
        device_commands.validate_args("browse_flow", {"op": "eval"})


# ── approvals and actions (SQLite) ────────────────────────────────────────


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'w.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(
        engine,
        tables=[
            BrowseWorkflow.__table__,
            BrowseWorkflowRun.__table__,
            CoworkerItem.__table__,
            AgentUserSkill.__table__,
        ],
    )
    engine.dispose()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    cfg = SimpleNamespace(
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        browse=BrowseConfig(default_device="server"),
        devices=DevicesConfig(),
    )
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    monkeypatch.setattr(
        wf, "effective_autonomy", lambda c, s: wf.workflow_state(c.db_dsn, s)["autonomy"]
    )
    r = _workflow()
    recipes.save_recipe(cfg, store, r)
    browse = FlowBrowse()
    sent: list[dict] = []

    def runner(_cfg: Any, args: dict[str, Any], wanted: str) -> dict[str, Any]:
        sent.append(args)
        try:
            result = wf.run_browse_flow(
                browse,
                device_commands.validate_args("browse_flow", args),
                load_recipe=lambda s: recipes.load_recipe(cfg, store, s),
                is_approved=lambda s, h: wf.is_approved(dsn, s, h),
            )
        except BrowseError as exc:
            return {
                "status": "error",
                "result": {"code": exc.code, "message": str(exc)},
                "device": "server",
            }
        return {"status": "ok", "result": result, "device": "server"}

    return SimpleNamespace(cfg=cfg, store=store, recipe=r, browse=browse, runner=runner, sent=sent)


def _items(env: SimpleNamespace, kind: str) -> list[dict]:
    from pawn_agent.core.coworker import db as itemdb

    return itemdb.list_items(env.cfg.db_dsn, kind=kind)


def test_unapproved_workflow_only_dry_runs(env) -> None:
    with pytest.raises(recipes.RecipeError, match="not approved"):
        wf.request(
            env.cfg,
            "run",
            env.recipe.slug,
            params={"recipient": "M", "text": "t"},
            runner=env.runner,
        )
    view = wf.request(
        env.cfg,
        "run",
        env.recipe.slug,
        params={"recipient": "M", "text": "t"},
        dry_run=True,
        runner=env.runner,
    )
    assert view["status"] == "ok" and view["result"]["slots"]["message"] == 1
    assert "Dry run" in wf.describe(view)


def test_confirm_waits_then_approve_sends(env) -> None:
    wf.approve_workflow(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)
    view = wf.request(
        env.cfg,
        "run",
        env.recipe.slug,
        params={"recipient": "Marco", "text": "the deck is ready"},
        conversation="chat:1",
        runner=env.runner,
    )
    assert view["status"] == "awaiting_approval" and not env.sent
    assert "Waiting for the user's OK" in wf.describe(view)
    (item,) = _items(env, wf.ITEM_KIND)
    assert item["lane"] == "approvals" and "the deck is ready" in item["text"]
    done = wf.approve_action(env.cfg, view["id"], runner=env.runner)
    assert done["status"] == "ok" and env.browse.sent
    assert _items(env, wf.ITEM_KIND)[0]["status"] == "filed"
    with pytest.raises(wf.ActionError, match="already ok"):
        wf.approve_action(env.cfg, view["id"], runner=env.runner)
    cards = wf.for_conversation(env.cfg, "chat:1", wf._now().replace(year=2000))
    assert [c["status"] for c in cards] == ["ok"]


def test_reject_and_changed_workflow_expire(env) -> None:
    wf.approve_workflow(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)
    params = {"recipient": "M", "text": "t"}
    one = wf.request(env.cfg, "run", env.recipe.slug, params=params, runner=env.runner)
    assert wf.reject_action(env.cfg, one["id"])["status"] == "rejected"
    two = wf.request(env.cfg, "run", env.recipe.slug, params=params, runner=env.runner)
    changed = _workflow(start_url="https://teams.example.com/v2/")
    recipes.save_recipe(env.cfg, env.store, changed)
    with pytest.raises(wf.ActionError, match="changed"):
        wf.approve_action(env.cfg, two["id"], runner=env.runner)
    assert wf.get_run(env.cfg.db_dsn, two["id"])["status"] == "expired" and not env.sent


def test_auto_runs_without_asking_and_tab_ops_follow_the_chat(env) -> None:
    wf.approve_workflow(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)
    wf.save_workflow_state(env.cfg.db_dsn, env.recipe.slug, autonomy="auto")
    with pytest.raises(recipes.RecipeError, match="workflow_open first"):
        wf.request(
            env.cfg, "read", env.recipe.slug, slot="sent", conversation="c", runner=env.runner
        )
    opened = wf.request(
        env.cfg,
        "open",
        env.recipe.slug,
        params={"recipient": "M", "text": "t"},
        conversation="c",
        runner=env.runner,
    )
    assert opened["status"] == "ok" and opened["tab"] == "7"
    wrote = wf.request(
        env.cfg,
        "write",
        env.recipe.slug,
        slot="message",
        text="hi",
        submit=True,
        conversation="c",
        runner=env.runner,
    )
    assert wrote["status"] == "ok"
    read = wf.request(
        env.cfg, "read", env.recipe.slug, slot="sent", new=True, conversation="c", runner=env.runner
    )
    assert env.sent[-1]["after_count"] == 3 and "the deck is ready" in wf.describe(read)
    wf.request(env.cfg, "close", env.recipe.slug, conversation="c", runner=env.runner)
    assert wf.open_tab_for(env.cfg.db_dsn, "c", env.recipe.slug) is None


def test_read_and_typing_without_submit_never_wait(env) -> None:
    wf.approve_workflow(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)
    wf.request(
        env.cfg,
        "open",
        env.recipe.slug,
        params={"recipient": "M", "text": "t"},
        conversation="c",
        runner=env.runner,
    )
    typed = wf.request(
        env.cfg,
        "write",
        env.recipe.slug,
        slot="message",
        text="draft",
        conversation="c",
        runner=env.runner,
    )
    sent = wf.request(
        env.cfg,
        "write",
        env.recipe.slug,
        slot="message",
        text="go",
        submit=True,
        conversation="c",
        runner=env.runner,
    )
    assert typed["status"] == "ok" and sent["status"] == "awaiting_approval"


def test_needs_human_writes_one_item(env) -> None:
    wf.approve_workflow(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)

    def walled(_cfg, args, _wanted):
        return {
            "status": "error",
            "result": {
                "code": "needs_human",
                "message": "sign-in page at https://login.example.com/x",
            },
        }

    for _ in range(2):
        view = wf.request(
            env.cfg, "open", env.recipe.slug, params={"recipient": "M", "text": "t"}, runner=walled
        )
    assert view["needs_human"] and "Browser tab" in wf.describe(view)
    (item,) = _items(env, "needs_human")
    assert item["payload"]["login_url"] == "https://login.example.com/x"


def test_proposal_item_and_inbox_approve(env) -> None:
    item = wf.proposal_item(env.cfg, env.recipe)
    assert item and item["lane"] == "approvals"
    msg = wf.resolve_item(env.cfg, item, "approve")
    assert "approved" in msg and wf.is_approved(env.cfg.db_dsn, env.recipe.slug, env.recipe.sha256)
    assert _items(env, wf.PROPOSAL_KIND)[0]["status"] == "filed"


def test_portal_routes(env) -> None:
    (row,) = wf.list_workflows(env.cfg, env.store)
    assert row["status"] == "needs_approval" and row["acts"]
    with pytest.raises(HTTPException) as err:
        skills_api.approve_workflow(env.cfg, row["slug"], "0" * 64, store=env.store)
    assert err.value.status_code == 409
    ok = skills_api.approve_workflow(env.cfg, row["slug"], row["sha256"], store=env.store)
    assert ok["status"] == "approved"
    auto = skills_api.patch_workflow(env.cfg, row["slug"], {"autonomy": "auto"}, store=env.store)
    assert auto["autonomy"] == "auto"
    back = skills_api.patch_workflow(env.cfg, row["slug"], {"approved": False}, store=env.store)
    assert back["status"] == "needs_approval"
    with pytest.raises(HTTPException):
        skills_api.patch_workflow(env.cfg, row["slug"], {"selector": "x"}, store=env.store)


def test_cli_propose_saves_and_dry_runs(env, monkeypatch, tmp_path, capsys) -> None:
    import yaml

    from pawn_agent.tools.cli import workflows as cli

    monkeypatch.setattr(cli, "load_agent_config", lambda _p=None: env.cfg)
    monkeypatch.setattr(wf, "_device_run", env.runner)
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump(SPEC))
    script = tmp_path / "setup.js"
    script.write_text("return {ok: params.recipient};")
    monkeypatch.setattr(
        "pawn_agent.tools.cli._content.read_content_file", lambda p: Path(p).read_text()
    )
    code = cli.main(
        [
            "propose",
            "--name",
            "Ask Teams",
            "--start-url",
            "teams.example.com/",
            "--spec-file",
            str(spec),
            "--script-file",
            str(script),
            "--conversation",
            "c",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Saved workflow ask-teams" in out and "Slots found on the page" in out
    assert env.sent[-1]["dry_run"] is True
    assert env.sent[-1]["params"] == {"recipient": "Marco", "text": ""}
    assert _items(env, wf.PROPOSAL_KIND)
    assert recipes.load_recipe(env.cfg, env.store, "ask-teams").is_workflow


def test_editor_save_dry_run_and_make_skill(env, monkeypatch) -> None:
    from pawn_agent.core import user_skills as us
    from pawn_server.core import workflows_api
    from pawn_server.core.browser import demonstrate as demo

    rec = json.loads(
        (Path(__file__).parent.parent / "contracts/browse/demonstrate/teams-send.json").read_text()
    )
    body = demo.draft(rec, name="Teams message")["body"]
    body["start_url"] = "https://teams.example.com/"
    with pytest.raises(HTTPException) as err:
        workflows_api.save_workflow(env.cfg, {**body, "name": "teams-send"}, store=env.store)
    assert err.value.status_code == 409
    row = workflows_api.save_workflow(env.cfg, {**body, "approve": True}, store=env.store)
    assert row["slug"] == "teams-message" and row["status"] == "approved"
    monkeypatch.setattr(wf, "_device_run", env.runner)
    view = workflows_api.dry_run(env.cfg, "teams-message", {"params": {}}, store=env.store)
    assert view["status"] == "ok" and "Dry run" in view["text"]
    assert env.sent[-1]["params"] == {"search": "Marco", "text": "the deck is ready"}
    us.reset_cache_for_tests()
    monkeypatch.setattr(us, "known_tool_names", lambda: set(us.WORKFLOW_TOOLS))
    skill = workflows_api.make_skill(env.cfg, "teams-message", {"slash": "/teams"}, store=env.store)
    assert skill["status"] == "active" and skill["workflows"] == ["teams-message"]
    assert "workflow_run --workflow teams-message --param search=" in skill["instructions"]
    entry = us.overlay(env.cfg, store=env.store, force=True).get("teams_message")
    assert "workflow_run" in us.skill_tools(entry.defn)
    edited = workflows_api.save_workflow(
        env.cfg, {**body, "run": []}, slug="teams-message", store=env.store
    )
    assert edited["status"] == "changed"
    assert workflows_api.delete_workflow(env.cfg, "teams-message", store=env.store)
    assert [w["slug"] for w in wf.list_workflows(env.cfg, env.store)] == ["teams-send"]
