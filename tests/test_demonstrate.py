"""Watch me: recordings → workflow drafts, the picker, browse_demonstrate, the API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from pawn_server.core import device_commands, workflows_api
from pawn_server.core.browser import demonstrate as demo
from pawn_server.core.browser import recipes
from pawn_server.core.browser import workflows as wf
from pawn_server.core.browser.worker import is_long

SAMPLES = Path(__file__).parent.parent / "contracts/browse/demonstrate"


def _sample(name: str) -> dict[str, Any]:
    return json.loads((SAMPLES / name).read_text())


def test_normalize_collapses_keystrokes_and_reads_submit() -> None:
    steps = demo.normalize(_sample("teams-send.json")["steps"])
    fills = [s for s in steps if s["kind"] == "fill"]
    assert [f["value"] for f in fills] == ["Marco", "the deck is ready"]
    assert fills[1]["submitted"] and not fills[0].get("submitted")


def test_passwords_never_reach_the_draft() -> None:
    out = demo.draft(_sample("form-with-login.json"))
    text = json.dumps(out)
    assert "redacted" not in text or '"secret": true' in text
    pw = [s for s in out["recorded"] if s.get("secret")]
    assert pw and pw[0]["value"] == "" and pw[0]["use"] == "skip"
    assert "Sign in once in the Browser tab" in out["body"]["script"]
    assert "pass" not in [p["name"] for p in out["body"]["params"]]


def test_teams_draft_is_a_valid_workflow() -> None:
    out = demo.draft(_sample("teams-send.json"), name="Send a Teams message")
    body = out["body"]
    assert body["start_url"] == "https://teams.example.com/v2/"
    assert body["origins"] == ["teams.example.com"]
    assert [p["name"] for p in body["params"]] == ["search", "text"]
    assert body["params"][0]["example"] == "Marco"
    assert body["slots"]["message"] == {"selector": '[data-tid="ckeditor"]', "role": "write"}
    assert body["run"] == [{"write": "message", "from": "text", "submit": True}]
    script = body["script"]
    assert 'page.locator("input[aria-label=\\"Search\\"]").fill(params.search)' in script
    assert "page.goto" not in script  # the navigation came from a click
    fields = wf.parse_workflow_fields("t", body)
    recipe = recipes.Recipe(
        slug="t", name="t", start_url=body["start_url"], script=script, origins=body["origins"],
        read_only=False, kind="workflow", **fields,
    )  # fmt: skip
    recipes.check_script(recipe.script)
    assert wf.acts(recipe)


def test_form_draft_click_slot_and_marks() -> None:
    marks = [
        {"name": "confirmation", "role": "read", "selector": "div.toast", "mode": "last"},
        {"name": "loaded", "role": "ready", "selector": "form#new"},
    ]
    out = demo.draft(_sample("form-with-login.json"), marks=marks)
    body = out["body"]
    assert body["run"][0] == {"wait": "loaded"}
    assert body["run"][1] == {"write": "message", "from": "text", "submit": False}
    assert body["run"][2] == {"click": "submit"} and body["run"][3] == {
        "read": "confirmation",
        "new": True,
    }
    script = body["script"]
    assert '.selectOption("platform")' in script and ".check()" in script
    assert "params.user" in script and "Sign in" in script
    assert out["recorded"][-1]["use"] == "skip"  # after the send


def test_editor_overrides_uses_and_param_names() -> None:
    rec = _sample("teams-send.json")
    first = demo.draft(rec)
    uses = [r["use"] for r in first["recorded"]]
    idx = next(i for i, r in enumerate(first["recorded"]) if r.get("param") == "search")
    out = demo.draft(rec, uses=uses, param_names={idx: "recipient"})
    assert [p["name"] for p in out["body"]["params"]] == ["recipient", "text"]
    assert "params.recipient" in out["body"]["script"]
    uses[-1] = "skip"
    out = demo.draft(rec, uses=uses)
    assert out["body"]["run"] == [] and "params.text" not in out["body"]["script"]


def test_marks_alone_make_a_page_agent() -> None:
    marks = [
        {"name": "input", "role": "write", "selector": "textarea#chat"},
        {"name": "answer", "role": "read", "selector": "div.reply", "mode": "stable"},
    ]
    body = demo.draft(None, url="https://copilot.example.com/", marks=marks)["body"]
    assert body["params"][0]["name"] == "text"
    assert body["run"] == [
        {"write": "input", "from": "text", "submit": True},
        {"read": "answer", "new": True},
    ]
    assert body["slots"]["answer"]["mode"] == "stable"


def test_pick_code_and_selector_choice() -> None:
    code = demo.pick_code('Click "the answer"', "read", 30)
    assert code.startswith("return await page.evaluate((opts) =>")
    assert '"timeoutMs": 30000' in code and '\\"the answer\\"' in code
    for word in recipes.FORBIDDEN:
        assert word not in code, word
    pick = {"selector": "div.msg:nth-of-type(4)", "group": "div.msg", "group_count": 4}
    assert demo.pick_selector(pick, "read", "last") == "div.msg"
    assert demo.pick_selector(pick, "write") == "div.msg:nth-of-type(4)"


class RecordBrowse:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        self.calls.append((tool, args))
        if tool == "navigate":
            return {"tab": 11, "url": args["url"], "title": "Teams"}
        if tool == "demonstrate":
            return _sample("teams-send.json")
        if tool == "execute":
            return {"selector": "#x", "group": "div.x", "group_count": 1}
        return {}


def test_record_reports_its_tab_then_returns_steps() -> None:
    browse, seen = RecordBrowse(), []
    args = device_commands.validate_args(
        "browse_demonstrate", {"op": "record", "url": "https://teams.example.com/v2/"}
    )
    out = demo.run_browse_demonstrate(browse, args, progress=seen.append)
    assert seen == [
        {
            "op": "record",
            "tab": "11",
            "url": "https://teams.example.com/v2/",
            "title": "Teams",
            "phase": "recording",
        }
    ]
    nav = browse.calls[0][1]
    assert nav["keepOpen"] is True and nav["readOnly"] is False
    assert nav["allowedOrigins"] == ["teams.example.com"]
    assert browse.calls[1][0] == "demonstrate" and browse.calls[1][1]["tab"] == 11
    assert out["phase"] == "done" and len(out["steps"]) == 10
    pick = device_commands.validate_args(
        "browse_demonstrate",
        {"op": "pick", "tab": "11", "role": "write", "prompt": "Click the box"},
    )
    assert demo.run_browse_demonstrate(browse, pick)["pick"]["selector"] == "#x"
    assert is_long({"tool": "browse_demonstrate", "args": {"op": "record"}})
    assert not is_long({"tool": "browse_demonstrate", "args": {"op": "close"}})


def test_demonstrate_args_are_checked() -> None:
    with pytest.raises(device_commands.CommandError, match="op must be"):
        device_commands.validate_args("browse_demonstrate", {"op": "eval"})
    with pytest.raises(device_commands.CommandError, match="Unexpected"):
        device_commands.validate_args("browse_demonstrate", {"op": "pick", "tab": "1", "code": "x"})
    with pytest.raises(device_commands.CommandError, match="timeout_s"):
        device_commands.validate_args(
            "browse_demonstrate", {"op": "record", "url": "https://a.example/", "timeout_s": 99999}
        )


def test_api_draft_and_body_checks() -> None:
    out = workflows_api.make_draft(
        {"recording": _sample("teams-send.json"), "param_names": {"1": "who"}}
    )
    assert out["body"]["params"][0]["name"] == "who"
    with pytest.raises(HTTPException):
        workflows_api._recipe_from_body({"name": "x", "start_url": "ftp://x"}, "x")
    with pytest.raises(HTTPException, match="unknown"):
        workflows_api._recipe_from_body(
            {"start_url": "https://x.example/", "selector": "body"}, "x"
        )
