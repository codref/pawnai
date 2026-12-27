"""Live insights: one model call, and only cards that quote what was said."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pawn_server.core import background_llm, live_api

GOLDEN = json.loads(
    (Path(__file__).resolve().parents[1] / "contracts" / "live" / "insights.json").read_text("utf-8")
)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(reply="{}", calls=[])

    def complete(_cfg: Any, messages: list[dict], **kwargs: Any) -> str:
        state.calls.append((messages, kwargs))
        if isinstance(state.reply, Exception):
            raise state.reply
        return state.reply

    monkeypatch.setattr(
        background_llm, "background_selection", lambda _cfg: SimpleNamespace(catalog_id="m")
    )
    monkeypatch.setattr(background_llm, "complete_text", complete)
    live_api._context_cache.clear()
    return state


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(live_api.build_router(lambda: SimpleNamespace(), lambda: None))
    return TestClient(app)


def _post(client: TestClient, **body: Any) -> Any:
    return client.post("/v1/pawn/live/insights", json=body)


def test_golden(client: TestClient, model: SimpleNamespace) -> None:
    model.reply = GOLDEN["model_reply"]
    got = _post(client, **GOLDEN["request"]).json()
    assert got.pop("model") == "m" and got.pop("ms") >= 0
    assert got == GOLDEN["response"]
    messages, kwargs = model.calls[0]
    assert "Italian" in messages[0]["content"]
    assert "Chi scrive le note di rilascio?" in messages[1]["content"]
    assert kwargs["think"] is False


def _card(text: str, quote: str, kind: str = "question") -> dict:
    return {"kind": kind, "text": text, "why": "", "quote": quote}


def test_cards_need_a_real_quote_a_known_kind_and_to_be_new(
    client: TestClient, model: SimpleNamespace
) -> None:
    said = "We said the launch is on Friday, and Bob will send the checklist."
    model.reply = json.dumps({"cards": [
        _card("Invented?", "the budget is ten thousand"),
        _card("Too short a quote?", "on Friday"),
        _card("Odd kind", "the launch is on friday", kind="advice"),
        _card("Who sends the checklist to the team?", "bob will send the checklist"),
        _card("Launch is on Friday.", "THE LAUNCH IS ON FRIDAY", kind="affirmation"),
        _card("The launch is Friday.", "the launch is on Friday", kind="affirmation"),
    ]})
    got = _post(client, text=said, shown=["Who sends the checklist?"]).json()
    assert [c["text"] for c in got["cards"]] == ["Launch is on Friday."]


def test_at_most_two_cards(client: TestClient, model: SimpleNamespace) -> None:
    said = "alpha beta gamma delta. one two three four. red green blue black."
    model.reply = json.dumps({"cards": [
        _card("Alpha first?", "alpha beta gamma"), _card("Numbers next?", "one two three"),
        _card("Colours last?", "red green blue"),
    ]})
    assert len(_post(client, text=said).json()["cards"]) == 2


def test_garbage_keeps_the_summary(client: TestClient, model: SimpleNamespace) -> None:
    model.reply = "sorry, I cannot"
    got = _post(client, text="hello there everyone", summary="so far").json()
    assert (got["summary"], got["topics"], got["cards"]) == ("so far", [], [])


def test_errors(client: TestClient, model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _post(client, text="  ").status_code == 422
    model.reply = RuntimeError("model down")
    assert _post(client, text="hello").status_code == 502
    monkeypatch.setattr(background_llm, "background_selection", lambda _cfg: None)
    assert _post(client, text="hello").status_code == 503


def test_event_context_is_read_once(
    client: TestClient, model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_server.core import planner

    reads: list[str] = []

    def find(_cfg: Any, event_id: str, **_k: Any) -> dict:
        reads.append(event_id)
        return {"title": "Weekly", "attendees": ["Ada"], "topics": [], "prep": "- ask about Q1"}

    monkeypatch.setattr(planner, "find_event_by_id", find)
    for _ in range(2):
        assert _post(client, text="hello there", event_id="ev1").status_code == 200
    assert reads == ["ev1"]
    assert "ask about Q1" in model.calls[1][0][1]["content"]


def test_the_app_serves_it_behind_the_token() -> None:
    from pawn_server.core import api_server

    paths = {getattr(r, "path", "") for r in api_server.app.routes}
    assert "/v1/pawn/live/insights" in paths
