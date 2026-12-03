"""Recipes and pulses (docs/BROWSE.md): hashing, browse_run checks, conditions, firing."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.utils.config import BrowseConfig, DevicesConfig
from pawn_agent.utils.db import (
    BrowsePulse,
    BrowsePulseEntry,
    BrowsePulseEvent,
    BrowsePulseRun,
    BrowsePulseSubscription,
    CoworkerDecision,
    CoworkerItem,
    EmLabel,
)
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore
from pawn_server.core import device_commands, pulses
from pawn_server.core.browser import commands as browse_commands
from pawn_server.core.browser import recipes
from pawn_server.core.browser.runtime import BrowseError
from pawn_server.core.portal_models import PORTAL_TABLES, PortalMessage
from tests.test_vault_store import FakeS3Client

SCRIPT = "return await page.$$eval('.r', rs => rs.map(r => ({id: r.id, price: r.dataset.p})));"


def _recipe(**kw: Any) -> recipes.Recipe:
    base = dict(
        slug="tv-55",
        name="TV 55",
        start_url="https://shop.example/s?q=tv",
        script=SCRIPT,
        origins=["shop.example"],
        steps="Search 55 inch TVs, read title and price.",
    )
    return recipes.Recipe(**{**base, **kw})


# ── Recipes ───────────────────────────────────────────────────────────────


def test_recipe_round_trip_and_hash() -> None:
    recipe = _recipe()
    text = recipes.render_recipe(recipe)
    parsed = recipes.parse_recipe("tv-55", text)
    assert parsed.script == SCRIPT and parsed.origins == ["shop.example"]
    assert parsed.read_only is True and parsed.steps.startswith("Search 55")
    assert parsed.sha256 == recipe.sha256
    assert f"sha256: {recipe.sha256}" in text
    # Where it may run is part of the hash, not just the script.
    assert _recipe(origins=["shop.example", "cdn.example"]).sha256 != recipe.sha256
    assert _recipe(read_only=False).sha256 != recipe.sha256
    assert _recipe(start_url="https://shop.example/other").sha256 != recipe.sha256


@pytest.mark.parametrize(
    "script, message",
    [
        ("", "empty"),
        ("await page.goto('x')", "must return"),
        ("const p = await context.newPage(); return 1", "context., newPage"),
        ("return await browse.navigate({url: 'https://evil'})", "browse."),
        ("await handoff('log in'); return 1", "handoff("),
    ],
)
def test_check_script_refuses_escapes(script: str, message: str) -> None:
    with pytest.raises(recipes.RecipeError, match=message.replace("(", r"\(")):
        recipes.check_script(script)


def test_shape_error() -> None:
    assert recipes.shape_error([{"id": 1}], "id") is None
    assert recipes.shape_error({"status": "up"}, "id") is None
    assert "empty list" in recipes.shape_error([], "id")
    assert "no 'id'" in recipes.shape_error([{"id": 1}, {"x": 2}], "id")
    assert "list or an object" in recipes.shape_error("text", "id")


def test_infer_schema_and_schema_error() -> None:
    rows = [
        {"id": "a", "title": "TV", "price": 499, "badge": None},
        {"id": "b", "title": "TV 2", "price": 599.5, "badge": "sale"},
    ]
    schema = recipes.infer_schema(rows)
    items = schema["items"]
    assert schema["type"] == "array" and items["required"] == ["id", "title", "price"]
    assert items["properties"]["price"] == {"type": "number"}
    assert items["properties"]["badge"] == {"type": ["string", "null"]}
    assert recipes.shape_error(rows, "id", schema) is None
    # The site turned prices into text: every entry breaks, so the run fails.
    text_prices = [
        {"id": "a", "title": "TV", "price": "€ 499"},
        {"id": "b", "title": "X", "price": "€ 1"},
    ]
    problem = recipes.shape_error(text_prices, "id", schema)
    assert problem and "2 of 2 entries" in problem and "'price' is string, not number" in problem
    # A renamed field is missing everywhere.
    assert "'title' is missing" in recipes.shape_error(
        [{"id": "a", "name": "TV", "price": 1}], "id", schema
    )
    # One odd entry (a sponsored row without a price) is let through.
    mixed = [*rows, {"id": "c", "title": "Ad"}]
    assert recipes.shape_error(mixed, "id", schema) is None
    # One object, and the type of the whole output.
    page = recipes.infer_schema({"status": "up", "latency": 12})
    assert recipes.shape_error({"status": "down", "latency": 40}, "id", page) is None
    assert "'latency' is missing" in recipes.shape_error({"status": "down"}, "id", page)
    assert "not array" in recipes.shape_error({"status": "x"}, "id", schema)
    assert recipes.infer_schema([]) == {} and recipes.infer_schema("x") == {}


def test_schema_is_kept_in_the_note_but_not_in_the_hash() -> None:
    recipe = _recipe()
    with_schema = _recipe(schema=recipes.infer_schema([{"id": "a", "price": "1"}]))
    assert with_schema.sha256 == recipe.sha256
    parsed = recipes.parse_recipe("tv-55", recipes.render_recipe(with_schema))
    assert parsed.schema == with_schema.schema and "schema" not in parsed.extra


# ── browse_run ────────────────────────────────────────────────────────────


class FakeBrowse:
    def __init__(self, output: Any = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.output = output if output is not None else [{"id": "a", "price": "€ 499"}]

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        self.calls.append((tool, args))
        if tool == "navigate":
            return {"tab": 7, "url": args["url"], "title": "Shop"}
        if tool == "execute":
            return self.output
        return {}


def _run_args(recipe: recipes.Recipe, **kw: Any) -> dict[str, Any]:
    return device_commands.validate_args(
        "browse_run", {"recipe": recipe.slug, "sha256": recipe.sha256, **kw}
    )


def test_browse_run_opens_a_locked_tab_and_always_closes_it() -> None:
    recipe = _recipe(origins=["shop.example", "img.shop.example"])
    browse = FakeBrowse()
    result = browse_commands.run_browse_run(
        browse, _run_args(recipe), load_recipe=lambda _: recipe, is_approved=lambda *_: True
    )
    nav = browse.calls[0][1]
    assert nav["readOnly"] is True and nav["allowedOrigins"] == ["shop.example", "img.shop.example"]
    assert browse.calls[1][0] == "execute" and browse.calls[1][1]["code"] == SCRIPT
    assert browse.calls[-1] == ("tabs", {"action": "close", "tab": 7})
    assert result["output"] == [{"id": "a", "price": "€ 499"}] and result["sha256"] == recipe.sha256

    class Boom(FakeBrowse):
        def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
            if tool == "execute":
                self.calls.append((tool, args))
                raise BrowseError("script threw")
            return super().call(tool, args, timeout=timeout)

    boom = Boom()
    with pytest.raises(BrowseError):
        browse_commands.run_browse_run(
            boom, _run_args(recipe), load_recipe=lambda _: recipe, is_approved=lambda *_: True
        )
    assert boom.calls[-1][0] == "tabs"


def test_browse_run_refuses_unapproved_or_changed_recipes() -> None:
    recipe = _recipe()
    edited = _recipe(script=SCRIPT + " // edited")
    with pytest.raises(BrowseError) as changed:
        browse_commands.run_browse_run(
            FakeBrowse(),
            _run_args(recipe),
            load_recipe=lambda _: edited,
            is_approved=lambda *_: True,
        )
    assert changed.value.code == "recipe_changed"
    with pytest.raises(BrowseError) as unapproved:
        browse_commands.run_browse_run(
            FakeBrowse(),
            _run_args(recipe),
            load_recipe=lambda _: recipe,
            is_approved=lambda *_: False,
        )
    assert unapproved.value.code == "not_approved"
    # A dry run is someone asking now: no approval needed.
    out = browse_commands.run_browse_run(
        FakeBrowse(),
        _run_args(recipe, dry_run=True),
        load_recipe=lambda _: recipe,
        is_approved=lambda *_: False,
    )
    assert out["dry_run"] is True


@pytest.mark.parametrize(
    "args, message",
    [
        ({"recipe": "TV 55!", "sha256": "a" * 64}, "slug"),
        ({"recipe": "tv", "sha256": "abc"}, "64-character"),
        ({"recipe": "tv", "sha256": "a" * 64, "code": "x"}, "Unexpected"),
        ({"recipe": "tv", "sha256": "a" * 64, "timeout_s": 999}, "timeout_s"),
    ],
)
def test_bad_browse_run_args(args: dict, message: str) -> None:
    with pytest.raises(device_commands.CommandError, match=message):
        device_commands.validate_args("browse_run", args)


# ── Conditions ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text, value",
    [
        ("€ 1.299,00", 1299.0),
        ("$1,299.99", 1299.99),
        ("499", 499.0),
        ("12,5 GB", 12.5),
        ("CHF 1'250.50", 1250.5),
        (42, 42.0),
    ],
)
def test_num(text: Any, value: float) -> None:
    assert pulses.num(text) == value


def test_code_conditions_are_restricted() -> None:
    tree = pulses.compile_condition("num(price) < 500 and contains(title, 'oled')")
    assert pulses.evaluate(tree, {"price": "€ 499", "title": "LG OLED 55"}, None)
    assert not pulses.evaluate(tree, {"price": "€ 599", "title": "LG OLED 55"}, None)
    drop = pulses.compile_condition("num(price) < num(prev.price)")
    assert pulses.evaluate(drop, {"price": "400"}, {"price": "450"})
    assert not pulses.evaluate(drop, {"price": "400"}, None)  # no previous value: no match
    for bad in (
        "__import__('os')",
        "price.__class__",
        "open('/etc/passwd')",
        "[x for x in title]",
        "lambda: 1",
        "price if True else 0",
    ):
        with pytest.raises(pulses.PulseError):
            pulses.compile_condition(bad)


def test_diff_and_state() -> None:
    first = [{"id": "a", "p": 1}, {"id": "b", "p": 2}]
    state = pulses.next_state(first, {}, "id")
    assert state["baseline"] and state["count"] == 2
    second = [{"id": "a", "p": 1}, {"id": "b", "p": 3}, {"id": "c", "p": 9}]
    new, changed = pulses.diff(second, state, "id")
    assert [e["id"] for e in new] == ["c"]
    assert changed == [({"id": "b", "p": 3}, {"id": "b", "p": 2})]
    # A single object: any change counts.
    page = pulses.next_state({"status": "up"}, {}, "id")
    assert pulses.diff({"status": "up"}, page, "id") == ([], [])
    _, moved = pulses.diff({"status": "down"}, page, "id")
    assert moved[0][0]["status"] == "down"


def test_find_matches_by_kind() -> None:
    new = [{"id": "c", "price": "90"}]
    changed = [({"id": "b", "price": "80"}, {"id": "b", "price": "120"})]
    assert [e["id"] for e, _ in pulses.find_matches(None, "new", None, new, changed, "id")] == ["c"]
    assert len(pulses.find_matches(None, "changed", None, new, changed, "id")) == 2
    got = pulses.find_matches(None, "code", "num(price) < num(prev.price)", new, changed, "id")
    assert [(e["id"], why) for e, why in got] == [("b", "changed")]


def test_llm_condition_keeps_only_real_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pawn_server.core.background_llm.complete_text",
        lambda *a, **k: '{"matches": [{"key": "c", "why": "nginx"}, {"key": "zz", "why": "x"}]}',
    )
    got = pulses.find_matches(None, "llm", "my stack", [{"id": "c"}, {"id": "d"}], [], "id")
    assert got == [({"id": "c"}, "nginx")]


# ── Pulses against SQLite ─────────────────────────────────────────────────


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'p.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(
        engine,
        tables=[
            BrowsePulse.__table__,
            CoworkerItem.__table__,
            CoworkerDecision.__table__,
            EmLabel.__table__,
            BrowsePulseEvent.__table__,
            BrowsePulseEntry.__table__,
            BrowsePulseRun.__table__,
            BrowsePulseSubscription.__table__,
            *PORTAL_TABLES,
        ],
    )
    engine.dispose()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    cfg = SimpleNamespace(
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        browse=BrowseConfig(default_device="server"),
        devices=DevicesConfig(),
        coworker=SimpleNamespace(matrix_target="matrix", notify=None),
        agent_scheduler=SimpleNamespace(default_timezone="UTC"),
        queue_producers=None,
    )
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    recipe = _recipe()
    recipes.save_recipe(cfg, store, recipe)
    notified: list[dict] = []

    async def fake_notify(_cfg: Any, **kw: Any) -> None:
        notified.append(kw)

    monkeypatch.setattr("pawn_server.core.notify.notify", fake_notify)
    return SimpleNamespace(cfg=cfg, store=store, recipe=recipe, notified=notified)


def _pulse(env: SimpleNamespace, **kw: Any) -> dict[str, Any]:
    args = dict(name="TV deals", recipe="tv-55", sha256=env.recipe.sha256, device="", every="1h")
    view = pulses.create_pulse(env.cfg.db_dsn, **{**args, **kw})
    return pulses.approve_pulse(env.cfg.db_dsn, view["id"])


class Runner:
    """Stands in for device_commands.run_command: answers browse_run."""

    def __init__(self) -> None:
        self.outputs: list[Any] = []
        self.calls: list[dict] = []

    def __call__(self, dsn: str, tool: str, args: dict, **kw: Any) -> dict[str, Any]:
        self.calls.append({"tool": tool, "args": args, **kw})
        output = self.outputs.pop(0)
        if isinstance(output, dict) and "status" in output:
            return {"tool": tool, "args": args, **output}
        return {
            "tool": tool,
            "args": args,
            "status": "ok",
            "result": {"op": "run", "url": "https://shop.example/s?q=tv", "output": output},
        }


def _fire(env: SimpleNamespace, pulse_id: str, runner: Runner) -> dict[str, Any]:
    return asyncio.run(pulses.fire_pulse(env.cfg, pulse_id, run=runner))


def _items(env: SimpleNamespace) -> list[dict]:
    from pawn_agent.core.coworker import db as itemdb

    return itemdb.list_items(env.cfg.db_dsn, limit=50) if hasattr(itemdb, "list_items") else []


def test_create_validates_and_nothing_runs_before_approval(env: SimpleNamespace) -> None:
    with pytest.raises(pulses.PulseError, match="at most every"):
        pulses.create_pulse(
            env.cfg.db_dsn, name="x", recipe="tv-55", sha256="a" * 64, device="", every="1m"
        )
    with pytest.raises(pulses.PulseError, match="exactly one"):
        pulses.create_pulse(
            env.cfg.db_dsn,
            name="x",
            recipe="tv-55",
            sha256="a" * 64,
            device="",
            every="1h",
            cron="0 8 * * *",
        )
    with pytest.raises(pulses.PulseError, match="criteria"):
        pulses.create_pulse(
            env.cfg.db_dsn,
            name="x",
            recipe="tv-55",
            sha256="a" * 64,
            device="",
            every="1h",
            condition_kind="llm",
        )
    proposed = pulses.create_pulse(
        env.cfg.db_dsn,
        name="x",
        recipe="tv-55",
        sha256=env.recipe.sha256,
        device="",
        cron="0 8 * * *",
    )
    assert proposed["status"] == "proposed"
    assert pulses.due_pulses(env.cfg.db_dsn, datetime(2100, 1, 1)) == []
    assert not pulses.is_approved(env.cfg.db_dsn, "tv-55", env.recipe.sha256)
    pulses.approve_pulse(env.cfg.db_dsn, proposed["id"][:6])
    assert pulses.is_approved(env.cfg.db_dsn, "tv-55", env.recipe.sha256)
    assert pulses.due_pulses(env.cfg.db_dsn, datetime(2100, 1, 1)) == [proposed["id"]]


def test_baseline_then_quiet_then_alert(env: SimpleNamespace) -> None:
    pulse = _pulse(env, condition_kind="code", condition="num(price) < 500", interrupt=True)
    runner = Runner()
    runner.outputs = [
        [{"id": "a", "price": "€ 699"}, {"id": "b", "price": "€ 899"}],
        [{"id": "a", "price": "€ 699"}, {"id": "b", "price": "€ 899"}],
        [
            {"id": "a", "price": "€ 499"},
            {"id": "b", "price": "€ 899"},
            {"id": "c", "price": "€ 999"},
        ],
    ]
    assert _fire(env, pulse["id"], runner)["outcome"] == "baseline"
    assert runner.calls[0]["tool"] == "browse_run" and runner.calls[0]["device"] == "server"
    assert runner.calls[0]["args"]["sha256"] == env.recipe.sha256
    assert _fire(env, pulse["id"], runner)["outcome"] == "quiet"
    outcome = _fire(env, pulse["id"], runner)
    assert outcome["outcome"] == "alert" and outcome["matches"] == 1
    assert len(env.notified) == 1 and env.notified[0]["kind"] == "pulse"
    assert "TV deals: a" in env.notified[0]["text"] and "price: € 499" in env.notified[0]["text"]
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["last_alert_at"] and view["entries"] == 3
    assert datetime.fromisoformat(view["next_run_at"]) > datetime.now(timezone.utc).replace(
        tzinfo=None
    ) + timedelta(minutes=50)


def test_offline_device_alerts_once_after_n_runs(env: SimpleNamespace) -> None:
    env.cfg.browse.pulses.offline_alert_after = 2
    pulse = _pulse(env)
    runner = Runner()
    runner.outputs = [{"status": "expired", "result": None}] * 3
    for _ in range(3):
        assert _fire(env, pulse["id"], runner)["outcome"] == "offline"
    from pawn_agent.core.coworker import db as itemdb

    texts = (
        [i["text"] for i in itemdb.list_items(env.cfg.db_dsn)]
        if hasattr(itemdb, "list_items")
        else None
    )
    if texts is not None:
        assert sum("could not reach its browser" in t for t in texts) == 1


def test_broken_recipe_repairs_then_pauses(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.cfg.browse.pulses.max_repairs = 1
    env.cfg.browse.pulses.pause_after_failures = 2
    pulse = _pulse(env)
    repaired: list[str] = []

    async def fake_repair(cfg: Any, pulse_id: str, error: str, **_: Any) -> dict:
        repaired.append(error)
        with pulses._get_session(cfg.db_dsn) as db:
            row = pulses._get(db, pulse_id)
            row.repairs += 1
        raise pulses.PulseError("model gave up")

    monkeypatch.setattr(pulses, "repair_pulse", fake_repair)
    runner = Runner()
    runner.outputs = [[], []]  # empty lists: the selectors stopped matching
    first = _fire(env, pulse["id"], runner)
    assert first["outcome"] == "failed" and "empty list" in repaired[0]
    second = _fire(env, pulse["id"], runner)
    assert second["outcome"] == "paused" and len(repaired) == 1  # no second repair
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["status"] == "paused" and "empty list" in view["paused_reason"]


def test_edited_recipe_pauses_until_approved(env: SimpleNamespace) -> None:
    pulse = _pulse(env)
    edited = _recipe(script=SCRIPT + " // user edit")
    recipes.save_recipe(env.cfg, env.store, edited)
    runner = Runner()
    runner.outputs = [
        {"status": "error", "result": {"code": "recipe_changed", "message": "changed"}}
    ]
    assert _fire(env, pulse["id"], runner)["outcome"] == "recipe_changed"
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["status"] == "paused" and view["pending_sha256"] == edited.sha256
    assert not pulses.is_approved(env.cfg.db_dsn, "tv-55", edited.sha256)
    with pytest.raises(pulses.PulseError, match="waiting for approval"):
        pulses.set_status(env.cfg.db_dsn, pulse["id"], "active")
    approved = pulses.approve_pulse(env.cfg.db_dsn, pulse["id"])
    assert approved["sha256"] == edited.sha256 and approved["status"] == "active"
    assert pulses.is_approved(env.cfg.db_dsn, "tv-55", edited.sha256)


def test_inbox_approve_and_reject(env: SimpleNamespace) -> None:
    from pawn_agent.core.coworker import actions

    proposed = pulses.create_pulse(
        env.cfg.db_dsn, name="TV", recipe="tv-55", sha256=env.recipe.sha256, device="", every="2h"
    )
    item = pulses.proposal_item(env.cfg, proposed, "Start pulse TV?", "why")
    assert item is not None and item["kind"] == "pulse_proposal"
    receipt = actions._resolve_pulse(env.cfg, item, "approve", None)
    assert "is on (every 2h)" in receipt
    assert pulses.get_pulse(env.cfg.db_dsn, proposed["id"])["status"] == "active"

    other = pulses.create_pulse(
        env.cfg.db_dsn, name="TV2", recipe="tv-55", sha256=env.recipe.sha256, device="", every="2h"
    )
    item2 = pulses.proposal_item(env.cfg, other, "Start pulse TV2?", "why")
    assert "Rejected" in actions._resolve_pulse(env.cfg, item2, "reject", None)
    assert pulses.get_pulse(env.cfg.db_dsn, other["id"])["status"] == "rejected"


def test_reproposing_from_a_chat_updates_the_waiting_proposal(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from pawn_agent.core.coworker import db as itemdb
    from pawn_agent.tools.cli import recipes as cli

    monkeypatch.setattr(cli, "load_agent_config", lambda _: env.cfg)
    key = ["--conversation", "chat:k1"]
    assert cli.main(["pulse", "--recipe", "tv-55", "--every", "1h", *key]) == 0
    [first] = pulses.list_for_conversation(env.cfg.db_dsn, "chat:k1")
    capsys.readouterr()

    # The agent edits the recipe, then proposes it again from the same chat.
    edited = _recipe(script=SCRIPT.replace("'.r'", "'.row'"))
    assert edited.sha256 != env.recipe.sha256
    recipes.save_recipe(env.cfg, env.store, edited)
    args = ["pulse", "--recipe", "tv-55", "--every", "2h", "--when", "code"]
    assert cli.main([*args, "--expr", "num(price) < 300", *key]) == 0
    assert "Updated the waiting proposal" in capsys.readouterr().out
    [again] = pulses.list_for_conversation(env.cfg.db_dsn, "chat:k1")
    assert again["id"] == first["id"] and again["sha256"] == edited.sha256
    assert again["schedule"] == "every 2h" and again["condition"] == "num(price) < 300"

    open_items = itemdb.list_items(
        env.cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), kind="pulse_proposal"
    )
    assert [i["payload"]["sha256"] for i in open_items] == [edited.sha256]

    # Same hash again: the one open item is refreshed, not duplicated.
    assert cli.main([*args, "--expr", "num(price) < 250", *key]) == 0
    open_items = itemdb.list_items(
        env.cfg.db_dsn, statuses=list(itemdb.OPEN_STATUSES), kind="pulse_proposal"
    )
    assert len(open_items) == 1 and "250" in open_items[0]["text"]

    # Another chat, or a pulse already approved, still gets a new proposal.
    other = ["--conversation", "chat:k2"]
    assert cli.main(["pulse", "--recipe", "tv-55", "--every", "1h", *other]) == 0
    pulses.approve_pulse(env.cfg.db_dsn, first["id"])
    assert cli.main(["pulse", "--recipe", "tv-55", "--every", "1h", *key]) == 0
    assert len(pulses.list_for_conversation(env.cfg.db_dsn, "chat:k1")) == 2


def test_repair_auto_approves_read_only_recipes(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulse = _pulse(env)
    monkeypatch.setattr(
        "pawn_server.core.background_llm.complete_text",
        lambda *a, **k: (
            "```js\nreturn await page.$$eval('.item', rs => rs.map(r => ({id: r.id})));\n```"
        ),
    )
    runner = Runner()
    runner.outputs = [
        {"status": "ok", "result": {"tab": "5"}},  # browse_read open
        {"status": "ok", "result": {"text": "- list ..."}},  # snapshot
        {"status": "ok", "result": {}},  # close
        [{"id": "x"}],  # dry run of the new script
    ]
    out = asyncio.run(pulses.repair_pulse(env.cfg, pulse["id"], "empty list", run=runner))
    assert out["outcome"] == "repaired"
    fixed = recipes.load_recipe(env.cfg, env.store, "tv-55")
    assert ".item" in fixed.script and fixed.extra.get("repaired")
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["sha256"] == fixed.sha256 and view["status"] == "active"
    assert runner.calls[-1]["args"]["dry_run"] is True


def test_repair_of_an_acting_recipe_waits_for_approval(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    acting = _recipe(read_only=False)
    recipes.save_recipe(env.cfg, env.store, acting)
    pulse = _pulse(env, sha256=acting.sha256)
    monkeypatch.setattr(
        "pawn_server.core.background_llm.complete_text",
        lambda *a, **k: "```js\nreturn [{id: 1}];\n```",
    )
    runner = Runner()
    runner.outputs = [{"status": "error", "result": {"message": "offline"}}, [{"id": 1}]]
    out = asyncio.run(pulses.repair_pulse(env.cfg, pulse["id"], "boom", run=runner))
    assert out["outcome"] == "repair_pending"
    view = pulses.get_pulse(env.cfg.db_dsn, pulse["id"])
    assert view["status"] == "paused" and view["pending_sha256"] != view["sha256"]


def test_repair_refuses_scripts_that_escape(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulse = _pulse(env)
    monkeypatch.setattr(
        "pawn_server.core.background_llm.complete_text",
        lambda *a, **k: "```js\nconst p = await context.newPage(); return [];\n```",
    )
    runner = Runner()
    runner.outputs = [{"status": "error", "result": {}}]
    with pytest.raises(pulses.PulseError, match="not allowed"):
        asyncio.run(pulses.repair_pulse(env.cfg, pulse["id"], "boom", run=runner))
    assert recipes.load_recipe(env.cfg, env.store, "tv-55").script == SCRIPT


# ── CliTool ───────────────────────────────────────────────────────────────


def test_recipe_propose_saves_and_dry_runs(
    env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    tmp_path: Path,
) -> None:
    from pawn_agent.tools.cli import recipes as cli

    script = tmp_path / "s.js"
    script.write_text("return [{id: 'a', title: 'TV'}];")
    seen: list[dict] = []

    def fake_run(dsn: str, tool: str, args: dict, **kw: Any) -> dict:
        seen.append(args)
        return {
            "tool": tool,
            "status": "ok",
            "args": args,
            "result": {
                "op": "run",
                "recipe": args["recipe"],
                "sha256": args["sha256"],
                "dry_run": True,
                "url": "https://shop.example/",
                "output": [{"id": "a"}],
            },
        }

    monkeypatch.setattr(device_commands, "run_command", fake_run)
    monkeypatch.setattr(cli, "load_agent_config", lambda _: env.cfg)
    code = cli.main(
        [
            "propose",
            "--name",
            "Shop TVs",
            "--start-url",
            "shop.example/tv",
            "--steps",
            "read TVs",
            "--script-file",
            str(script),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "Dry run OK" in out and "1 entries" in out
    assert "Output schema saved: id: string" in out
    saved = recipes.load_recipe(env.cfg, env.store, "shop-tvs")
    assert saved.schema["items"]["required"] == ["id"]
    assert saved.start_url == "https://shop.example/tv" and saved.origins == ["shop.example"]
    assert seen[0]["dry_run"] is True and seen[0]["sha256"] == saved.sha256

    assert (
        cli.main(
            [
                "pulse",
                "--recipe",
                "shop-tvs",
                "--every",
                "6h",
                "--when",
                "code",
                "--expr",
                "num(price) < 300",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "does not run until the user approves it" in out
    [view] = [p for p in pulses.list_pulses(env.cfg.db_dsn) if p["recipe"] == "shop-tvs"]
    assert view["status"] == "proposed" and view["condition"] == "num(price) < 300"

    bad = tmp_path / "bad.js"
    bad.write_text("const p = await context.newPage(); return 1;")
    assert (
        cli.main(
            ["propose", "--name", "Bad", "--start-url", "shop.example", "--script-file", str(bad)]
        )
        == 1
    )


def test_describe_run_errors() -> None:
    view = {
        "tool": "browse_run",
        "status": "error",
        "device": "server",
        "args": {"recipe": "tv-55"},
        "result": {"code": "not_approved", "message": "nope"},
    }
    text = device_commands.describe(view)
    assert "could not run recipe tv-55: nope." in text and "pulse_propose" in text


def test_code_alerts_fire_once_per_crossing() -> None:
    state = pulses.next_state([{"id": "a", "points": "400"}], {}, "id")
    for points, expect in (("600", ["a"]), ("650", []), ("700", []), ("450", []), ("800", ["a"])):
        output = [{"id": "a", "points": points}]
        new, changed = pulses.diff(output, state, "id")
        matches = pulses.find_matches(None, "code", "num(points) > 500", new, changed, "id")
        fresh, alerted = pulses.only_new_matches(output, state, "id", new, changed, matches)
        assert [e["id"] for e, _ in fresh] == expect, points
        state = {**pulses.next_state(output, state, "id"), "alerted": alerted}


def test_alert_text_shows_the_condition_fields() -> None:
    assert pulses.condition_fields("code", "num(points) > num(prev.points) and rank < 5") == [
        "points",
        "rank",
    ]
    label = pulses._entry_label(
        {"id": "1", "title": "Story", "points": "612 points", "url": "https://www.x.io/a"},
        ("points",),
    )
    assert label == "Story (points: 612 points)"
    assert (
        pulses._entry_label({"id": "1", "title": "S", "url": "https://www.x.io/a"}) == "S (x.io/a)"
    )


# ── Output schema on pulse runs ───────────────────────────────────────────


def test_first_good_run_learns_a_schema_and_a_break_starts_a_repair(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulse = _pulse(env)
    errors: list[str] = []

    async def fake_repair(cfg: Any, pulse_id: str, error: str, **_: Any) -> dict:
        errors.append(error)
        return {"outcome": "repaired"}

    monkeypatch.setattr(pulses, "repair_pulse", fake_repair)
    runner = Runner()
    runner.outputs = [
        [{"id": "a", "price": 699}, {"id": "b", "price": 899}],
        [{"id": "a", "price": "699 €"}, {"id": "b", "price": "899 €"}],
    ]
    assert _fire(env, pulse["id"], runner)["outcome"] == "baseline"
    learned = recipes.load_recipe(env.cfg, env.store, "tv-55")
    assert learned.schema["items"]["properties"]["price"] == {"type": "number"}
    assert learned.sha256 == env.recipe.sha256  # still approved
    assert _fire(env, pulse["id"], runner)["outcome"] == "repaired"
    assert "'price' is string, not number" in errors[0]


def test_repair_prompt_carries_the_schema() -> None:
    recipe = _recipe(schema=recipes.infer_schema([{"id": "a", "price": 1}]))
    prompt = pulses.repair_prompt(recipe, "broken", "outline")
    assert "JSON Schema" in prompt and '"price": {"type": "number"}' in prompt
    assert "JSON Schema" not in pulses.repair_prompt(_recipe(), "broken", "outline")


# ── Labels on pulse alerts ────────────────────────────────────────────────


def _alert(env: SimpleNamespace) -> tuple[dict[str, Any], dict[str, Any]]:
    pulse = _pulse(env, condition_kind="llm", condition="cheap OLED TVs")
    item = pulses.make_item(
        env.cfg,
        pulse,
        [
            ({"id": "a", "title": "OLED 55", "price": "499"}, "cheap"),
            ({"id": "b", "title": "LCD"}, "x"),
        ],
        "https://shop.example/s",
    )
    return pulse, item


def test_triage_labels_every_alert_entry_without_emergence(env: SimpleNamespace) -> None:
    from pawn_agent.core.emergence import labels

    pulse, item = _alert(env)
    labels.record_item_label(env.cfg, item, "delete", surface="inbox")
    with pulses._get_session(env.cfg.db_dsn) as db:
        rows = db.query(EmLabel).order_by(EmLabel.target_id).all()
        got = [(r.target_kind, r.type, r.verdict, r.source_ref, r.embedding) for r in rows]
        assert '"title": "OLED 55"' in rows[0].text
    assert got == [("pulse", "pulse", "reject", pulse["id"], None)] * 2
    # Re-triage replaces the verdict; mute is "not important" and undo drops it.
    labels.record_item_label(env.cfg, item, "mute", surface="inbox")
    assert pulses_labels(env) == ["background", "background"]
    labels.drop_item_label(env.cfg, item, ("background",))
    assert pulses_labels(env) == []
    # Pulse notices (repairs, pauses) have no matches and get no labels.
    pulses.info_item(env.cfg, pulse, "Pawn repaired the recipe", "why")
    [notice] = [i for i in _items(env) if not (i["payload"] or {}).get("matches")]
    labels.record_item_label(env.cfg, notice, "delete", surface="inbox")
    assert pulses_labels(env) == []


def pulses_labels(env: SimpleNamespace) -> list[str]:
    with pulses._get_session(env.cfg.db_dsn) as db:
        return [r.verdict for r in db.query(EmLabel).all()]


def test_llm_condition_sees_earlier_verdicts(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_agent.core.emergence import labels

    pulse, item = _alert(env)
    labels.record_item_label(env.cfg, item, "check", surface="inbox")
    assert {e["verdict"] for e in labels.pulse_examples(env.cfg.db_dsn, pulse["id"])} == {"accept"}
    prompts: list[str] = []

    def fake_complete(_cfg: Any, messages: list, **_: Any) -> str:
        prompts.append(messages[0]["content"])
        return '{"matches": []}'

    monkeypatch.setattr("pawn_server.core.background_llm.complete_text", fake_complete)
    pulses.find_matches(env.cfg, "llm", "cheap OLED", [{"id": "z"}], [], "id", pulse["id"])
    assert "Earlier alerts" in prompts[0] and '- kept: {"id": "a"' in prompts[0]
    pulses.find_matches(env.cfg, "llm", "cheap OLED", [{"id": "z"}], [], "id")
    assert "Earlier alerts" not in prompts[1]


def test_pulse_examples_keep_room_for_both_verdicts(env: SimpleNamespace) -> None:
    from pawn_agent.core.emergence import labels

    for i in range(6):
        labels.upsert_label(
            env.cfg.db_dsn,
            target_kind="pulse",
            target_id=f"r{i}",
            verdict="reject",
            surface="inbox",
            type="pulse",
            text=f"r{i}",
            source_ref="p1",
        )
    labels.upsert_label(
        env.cfg.db_dsn,
        target_kind="pulse",
        target_id="a0",
        verdict="accept",
        surface="inbox",
        type="pulse",
        text="a0",
        source_ref="p1",
    )
    got = [e["verdict"] for e in labels.pulse_examples(env.cfg.db_dsn, "p1", limit=4)]
    assert got == ["accept", "reject", "reject", "reject"]
    assert labels.pulse_examples(env.cfg.db_dsn, "other") == []


# ── Morning brief ─────────────────────────────────────────────────────────


def test_quiet_pulse_alerts_go_to_the_morning_note() -> None:
    from pawn_server.core.coworker_worker import pulse_alerts, render_pulses

    items = [
        {"kind": "pulse", "interrupt": True, "text": "loud", "short_id": "a1", "created_at": "2"},
        {
            "kind": "pulse",
            "interrupt": False,
            "text": "TV: OLED",
            "short_id": "b2",
            "created_at": "3",
            "payload": {"url": "https://shop.example/s"},
        },
        {
            "kind": "pulse",
            "interrupt": False,
            "text": "repaired",
            "short_id": "c3",
            "created_at": "1",
            "payload": {},
        },
        {"kind": "decision", "interrupt": False, "text": "other", "short_id": "d4"},
    ]
    quiet = pulse_alerts(items)
    assert [i["short_id"] for i in quiet] == ["c3", "b2"]
    lines = render_pulses(quiet)
    assert lines[0] == "## Pulses"
    assert "- TV: OLED `b2` — https://shop.example/s" in lines
    assert render_pulses(quiet * 6, limit=10)[-2] == "- … and 2 more in the Inbox"


# ── Pulses in chat: events, cards, edits, undo, the per-turn brief ────────


def _portal_chat(env: SimpleNamespace) -> dict[str, Any]:
    from pawn_server.core.portal_api import _chat_out, new_chat

    with pulses._get_session(env.cfg.db_dsn) as db:
        return _chat_out(new_chat(db, title="Watch TVs"))


def _chat_messages(env: SimpleNamespace, chat_id: str) -> list[PortalMessage]:
    with pulses._get_session(env.cfg.db_dsn) as db:
        rows = db.query(PortalMessage).filter_by(chat_id=chat_id).order_by(PortalMessage.seq).all()
        db.expunge_all()
        return rows


def test_update_pulse_edits_logs_and_undoes(env: SimpleNamespace) -> None:
    pulse = _pulse(env, condition_kind="code", condition="num(price) < 500")
    with pulses._get_session(env.cfg.db_dsn) as db:
        pulses._get(db, pulse["id"]).state = {"alerted": ["a"], "count": 2}
    view, event = pulses.update_pulse(
        env.cfg.db_dsn, pulse["id"], every="2h", condition="num(price) < 400"
    )
    assert view["schedule"] == "every 2h" and view["condition"] == "num(price) < 400"
    assert event is not None and event["kind"] == "edited" and event["actor"] == "agent"
    assert "schedule every 1h → every 2h" in event["text"]
    assert "num(price) < 500" in event["text"] and "num(price) < 400" in event["text"]
    assert event["delivered"] is True  # the agent did it: nothing to tell it
    with pulses._get_session(env.cfg.db_dsn) as db:
        assert pulses._get(db, pulse["id"]).state["alerted"] == []  # new condition, fresh start
    # Same values again: no event.
    assert pulses.update_pulse(env.cfg.db_dsn, pulse["id"], every="2h")[1] is None
    # Never below the minimum, never an invalid expression, never the recipe hash.
    with pytest.raises(pulses.PulseError, match="at most every"):
        pulses.update_pulse(env.cfg.db_dsn, pulse["id"], every="1m")
    with pytest.raises(pulses.PulseError):
        pulses.update_pulse(env.cfg.db_dsn, pulse["id"], condition="__import__('os')")
    with pytest.raises(pulses.PulseError, match="criteria"):
        pulses.update_pulse(env.cfg.db_dsn, pulse["id"], condition_kind="llm", condition="")
    # "new" drops the expression.
    _, plain = pulses.update_pulse(env.cfg.db_dsn, pulse["id"], condition_kind="new")
    assert pulses.get_pulse(env.cfg.db_dsn, pulse["id"])["condition"] is None
    assert plain is not None

    restored = pulses.undo_event(env.cfg.db_dsn, event["id"])
    assert restored["schedule"] == "every 1h" and restored["condition"] == "num(price) < 500"
    assert restored["sha256"] == env.recipe.sha256
    with pytest.raises(pulses.PulseError, match="already undone"):
        pulses.undo_event(env.cfg.db_dsn, event["id"])
    kinds = [e["kind"] for e in pulses.list_events(env.cfg.db_dsn, pulse_id=pulse["id"])]
    assert kinds[0] == "undone" and "approved" in kinds


def test_resume_waits_for_a_changed_recipe(env: SimpleNamespace) -> None:
    pulse = _pulse(env)
    with pulses._get_session(env.cfg.db_dsn) as db:
        row = pulses._get(db, pulse["id"])
        row.status, row.pending_sha256 = "paused", "b" * 64
    with pytest.raises(pulses.PulseError, match="waiting for approval"):
        pulses.set_status(env.cfg.db_dsn, pulse["id"], "active", actor="agent")
    with pytest.raises(pulses.PulseError, match="only active"):
        pulses.request_run(env.cfg.db_dsn, pulse["id"])


def test_alerts_post_cards_in_the_origin_chat_but_runs_do_not(
    env: SimpleNamespace,
) -> None:
    chat = _portal_chat(env)
    pulse = _pulse(
        env,
        condition_kind="code",
        condition="num(price) < 500",
        origin_conversation=chat["conversation_key"],
    )
    runner = Runner()
    runner.outputs = [
        [{"id": "a", "price": "€ 699"}],
        [{"id": "a", "price": "€ 499"}],
        [{"id": "a", "price": "€ 489"}],
    ]
    assert _fire(env, pulse["id"], runner)["outcome"] == "baseline"
    assert _chat_messages(env, chat["id"]) == []  # routine runs stay in the history
    assert _fire(env, pulse["id"], runner)["outcome"] == "alert"
    [card] = _chat_messages(env, chat["id"])
    assert card.role == "assistant" and card.content.startswith("**Pulse TV deals** · alert:")
    assert card.context["pulse"]["kind"] == "alert" and card.context["pulse"]["item_id"]
    assert card.context["pulse"]["id"] == pulse["id"]

    pulses.request_run(env.cfg.db_dsn, pulse["id"], actor="user")
    assert pulses.get_pulse(env.cfg.db_dsn, pulse["id"])["run_requested"] is True
    assert _fire(env, pulse["id"], runner)["outcome"] == "quiet"
    # The requested run shows in the chat's pulse dock, not as a message…
    assert len(_chat_messages(env, chat["id"])) == 1
    assert pulses.get_pulse(env.cfg.db_dsn, pulse["id"])["run_requested"] is False
    # …and the agent hears about it on its next turn.
    assert "run by Pawn: nothing to alert" in pulses.conversation_brief(
        env.cfg.db_dsn, chat["conversation_key"]
    )
    runs = pulses.list_events(env.cfg.db_dsn, pulse_id=pulse["id"])
    assert sum(1 for e in runs if e["kind"] == "run") == 3


def test_conversation_brief_tells_each_event_once(env: SimpleNamespace) -> None:
    key = "chat:abc"
    pulse = _pulse(env, origin_conversation=key)  # approved by the user
    pulses.update_pulse(env.cfg.db_dsn, pulse["id"], every="3h")  # the agent's own change
    pulses.info_item(env.cfg, pulse, "Pawn repaired the recipe", "it works again", kind="repaired")
    brief = pulses.conversation_brief(env.cfg.db_dsn, key)
    assert f"`{pulse['id']}` TV deals: active · every 3h" in brief
    assert "Since your last turn:" in brief
    assert "approved by the user" in brief and "repaired by Pawn" in brief
    assert "edited" not in brief.split("Since your last turn:")[1]
    again = pulses.conversation_brief(env.cfg.db_dsn, key)
    assert "TV deals" in again and "Since your last turn" not in again
    assert pulses.conversation_brief(env.cfg.db_dsn, "chat:other") == ""


def test_turn_prompt_carries_the_brief(env: SimpleNamespace) -> None:
    from pawn_agent.core.agent_runner import _with_pulse_brief

    _pulse(env, origin_conversation="chat:xyz")
    prompt = asyncio.run(_with_pulse_brief(env.cfg, "chat:xyz", "hello"))
    assert prompt.startswith("## Pulses from this chat\n") and prompt.endswith("\n\nhello")
    assert asyncio.run(_with_pulse_brief(env.cfg, "chat:none", "hello")) == "hello"


def test_tools_get_their_conversation() -> None:
    from pawn_agent.core.sallm_tools import bind_conversation, build_pawn_clitools

    tools = bind_conversation(build_pawn_clitools(), "chat:k1")
    for name in ("pulse_propose", "pulses_list", "pulse_show", "pulse_update"):
        assert tools[name].argv[-2:] == ["--conversation", "chat:k1"], name
    assert "--conversation" not in tools["recipe_run"].argv
    assert bind_conversation({}, "chat:k1") == {}


def test_chat_tools_propose_list_show_update_delete(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from pawn_agent.tools.cli import recipes as cli

    monkeypatch.setattr(cli, "load_agent_config", lambda _: env.cfg)
    key = ["--conversation", "chat:k1"]
    assert cli.main(["pulse", "--recipe", "tv-55", "--every", "1h", *key]) == 0
    [mine] = pulses.list_for_conversation(env.cfg.db_dsn, "chat:k1")
    _pulse(env, name="Elsewhere")
    capsys.readouterr()

    assert cli.main(["list", *key]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Pulses from this conversation:") and "1 more elsewhere" in out
    assert cli.main(["list", "--all", *key]) == 0
    assert "Elsewhere" in capsys.readouterr().out

    assert cli.main(["show", "--pulse", mine["id"], *key]) == 0
    out = capsys.readouterr().out
    assert "recipe tv-55 on https://shop.example/s?q=tv" in out and "proposed (agent)" in out

    # Proposed: the agent cannot resume (approve) it.
    assert cli.main(["update", "--pulse", mine["id"], "--resume", *key]) == 1
    pulses.approve_pulse(env.cfg.db_dsn, mine["id"])
    capsys.readouterr()
    args = ["update", "--pulse", mine["id"], "--every", "2h", "--when", "code"]
    assert cli.main([*args, "--expr", "num(price) < 300", "--interrupt", *key]) == 0
    out = capsys.readouterr().out
    assert "changed: schedule every 1h → every 2h" in out and "now interrupts you" in out
    assert cli.main(["update", "--pulse", mine["id"], "--pause", *key]) == 0
    assert pulses.get_pulse(env.cfg.db_dsn, mine["id"])["status"] == "paused"
    assert cli.main(["update", "--pulse", mine["id"], "--resume", "--run-now", *key]) == 0
    assert pulses.get_pulse(env.cfg.db_dsn, mine["id"])["run_requested"] is True

    assert cli.main(["update", "--pulse", mine["id"], "--delete", *key]) == 1
    captured = capsys.readouterr()
    assert "delete needs --confirm" in captured.out + captured.err
    assert cli.main(["update", "--pulse", mine["id"], "--delete", "--confirm", "nope"]) == 1
    assert cli.main(["update", "--pulse", mine["id"], "--delete", "--confirm", mine["id"]]) == 0
    assert pulses.list_for_conversation(env.cfg.db_dsn, "chat:k1") == []
    kinds = [e["kind"] for e in pulses.list_events(env.cfg.db_dsn, pulse_id=mine["id"])]
    assert kinds[0] == "deleted" and "edited" in kinds and "paused" in kinds
