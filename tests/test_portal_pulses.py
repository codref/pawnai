"""Pulses tab API (/v1/portal/pulses) and pulse cards in portal chats."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.core.agent_runner import AgentRunResult
from pawn_agent.core.coworker import actions
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.config import ApiSection, BrowseConfig, DevicesConfig, PortalConfig
from pawn_agent.utils.db import (
    AgentRun,
    BrowsePulse,
    BrowsePulseEntry,
    BrowsePulseEvent,
    BrowsePulseRun,
    BrowsePulseSubscription,
    CoworkerDecision,
    CoworkerItem,
    EmLabel,
    VaultTask,
)
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore
from pawn_server.core import api_server, pulses
from pawn_server.core.browser import recipes
from pawn_server.core.portal_models import PORTAL_TABLES
from tests.test_portal_api import AUTH, _chat, _say
from tests.test_vault_store import FakeS3Client

SCRIPT = "return await page.$$eval('.r', rs => rs.map(r => ({id: r.id, price: r.dataset.p})));"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'pp.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(
        engine,
        tables=[
            AgentRun.__table__,
            VaultTask.__table__,
            BrowsePulse.__table__,
            BrowsePulseEvent.__table__,
            BrowsePulseEntry.__table__,
            BrowsePulseRun.__table__,
            BrowsePulseSubscription.__table__,
            CoworkerItem.__table__,
            CoworkerDecision.__table__,
            EmLabel.__table__,
            *PORTAL_TABLES,
        ],
    )
    engine.dispose()
    cfg = SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=0.05, portal_dir=""),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        portal=PortalConfig(),
        browse=BrowseConfig(default_device="server"),
        devices=DevicesConfig(),
        vault_watcher=SimpleNamespace(matrix_target="matrix"),
        coworker=SimpleNamespace(
            items_dir="Pawn/Items", threads_dir="Pawn/Threads", me=[], matrix_target="matrix"
        ),
        agent_scheduler=SimpleNamespace(default_timezone="UTC"),
        queue_producers=None,
    )
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    monkeypatch.setattr(actions, "vault_store_from_config", lambda _c: store, raising=False)
    recipe = recipes.Recipe(
        slug="tv-55",
        name="TV 55",
        start_url="https://shop.example/s?q=tv",
        script=SCRIPT,
        origins=["shop.example"],
        steps="Read TVs.",
    )
    recipes.save_recipe(cfg, store, recipe)
    turns: list[dict[str, Any]] = []
    agent: dict[str, Any] = {}

    async def fake_turn(**kwargs: Any) -> AgentRunResult:
        turns.append(kwargs)
        if agent.get("edit"):
            # What pulse_update does when the user asks for a change in chat.
            pulses.update_pulse(cfg.db_dsn, agent["edit"], every="2h", actor="agent")
        return AgentRunResult(run_id="run-1", response="Done: every 2h now.")

    monkeypatch.setattr(api_server, "run_agent_turn", fake_turn)
    return SimpleNamespace(cfg=cfg, store=store, recipe=recipe, turns=turns, agent=agent)


def _proposed(env: SimpleNamespace, origin: str | None = None) -> dict[str, Any]:
    view = pulses.create_pulse(
        env.cfg.db_dsn,
        name="TV deals",
        recipe="tv-55",
        sha256=env.recipe.sha256,
        device="",
        every="1h",
        origin_conversation=origin,
    )
    pulses.proposal_item(env.cfg, view, "Start pulse TV deals?", "why")
    return view


def test_list_detail_and_quick_actions(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        chat = _chat(client, title="Watch TVs")
        pulse = _proposed(env, chat["conversation_key"])
        rows = client.get("/v1/portal/pulses", headers=AUTH).json()["data"]
        assert [r["id"] for r in rows] == [pulse["id"]]
        assert rows[0]["proposal_item_id"] and rows[0]["chat"]["id"] == chat["id"]

        # Approving from the tab goes through the Inbox item, which closes.
        resp = client.post(f"/v1/portal/pulses/{pulse['id']}/approve", headers=AUTH)
        assert resp.status_code == 200, resp.text
        assert resp.json()["pulse"]["status"] == "active"
        open_ids = [i["id"] for i in itemdb.list_items(env.cfg.db_dsn, statuses=["new"])]
        assert rows[0]["proposal_item_id"] not in open_ids

        assert (
            client.post(f"/v1/portal/pulses/{pulse['id']}/pause", headers=AUTH).json()["status"]
            == "paused"
        )
        assert client.post(f"/v1/portal/pulses/{pulse['id']}/run", headers=AUTH).status_code == 409
        client.post(f"/v1/portal/pulses/{pulse['id']}/resume", headers=AUTH)
        run = client.post(f"/v1/portal/pulses/{pulse['id']}/run", headers=AUTH)
        assert run.status_code == 202 and run.json()["run_requested"] is True

        detail = client.get(f"/v1/portal/pulses/{pulse['id']}", headers=AUTH).json()
        assert detail["recipe_info"]["approved"] is True
        assert detail["recipe_info"]["path"] == "Pawn/Recipes/tv-55.md"
        kinds = [e["kind"] for e in detail["events"]]
        assert kinds[:3] == ["resumed", "paused", "approved"] and "proposed" in kinds
        assert detail["chat"]["id"] == chat["id"]

        assert client.get("/v1/portal/pulses/nope", headers=AUTH).status_code == 404
        assert client.delete(f"/v1/portal/pulses/{pulse['id']}", headers=AUTH).status_code == 204
        assert client.get("/v1/portal/pulses", headers=AUTH).json()["data"] == []


def test_chat_turn_shows_the_agents_change_and_undo(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        chat = _chat(client, title="Watch TVs")
        pulse = _proposed(env, chat["conversation_key"])
        pulses.approve_pulse(env.cfg.db_dsn, pulse["id"])
        env.agent["edit"] = pulse["id"]
        events = _say(client, chat["id"], "check it every 2 hours")
        names = [e for e, _ in events]
        assert "pulses" in names
        [ref] = dict(events)["pulses"]["events"]
        assert ref["kind"] == "edited" and "every 1h → every 2h" in ref["text"]

        full = client.get(f"/v1/portal/chats/{chat['id']}", headers=AUTH).json()
        assert full["pulse_count"] == 1
        answer = full["messages"][-1]
        assert answer["context"]["pulse_events"][0]["id"] == ref["id"]

        undo = client.post(f"/v1/portal/pulses/events/{ref['id']}/undo", headers=AUTH)
        assert undo.status_code == 200 and undo.json()["schedule"] == "every 1h"
        again = client.post(f"/v1/portal/pulses/events/{ref['id']}/undo", headers=AUTH)
        assert again.status_code == 409


def test_cards_posted_between_turns_are_picked_up(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        chat = _chat(client, title="Watch TVs")
        pulse = _proposed(env, chat["conversation_key"])
        pulses.approve_pulse(env.cfg.db_dsn, pulse["id"])
        _say(client, chat["id"], "thanks")
        seq = client.get(f"/v1/portal/chats/{chat['id']}", headers=AUTH).json()["messages"][-1][
            "seq"
        ]
        pulses.info_item(
            env.cfg, pulse, "Pawn repaired the recipe", "it works again", kind="repaired"
        )
        url = f"/v1/portal/chats/{chat['id']}/messages?after_seq={seq}"
        [card] = client.get(url, headers=AUTH).json()["data"]
        assert card["context"]["pulse"]["kind"] == "repaired"
        assert card["content"].startswith("**Pulse TV deals** · repaired:")
        # Waiting for the agent's next turn (run_agent_turn adds the brief).
        assert "repaired by Pawn" in pulses.conversation_brief(
            env.cfg.db_dsn, chat["conversation_key"]
        )


def test_every_pulse_can_get_a_chat(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        pulse = _proposed(env)  # made from the CLI: no chat
        made = client.post(f"/v1/portal/pulses/{pulse['id']}/chat", headers=AUTH).json()
        assert made["created"] is True
        assert made["pulse"]["origin_conversation"] == f"chat:{made['chat_id']}"
        chat = client.get(f"/v1/portal/chats/{made['chat_id']}", headers=AUTH).json()
        assert chat["origin"] == {"kind": "pulse", "ref": pulse["id"], "label": "TV deals"}
        again = client.post(f"/v1/portal/pulses/{pulse['id']}/chat", headers=AUTH).json()
        assert again == {**again, "created": False, "chat_id": made["chat_id"]}
        # Its first turn is grounded in the pulse and its recipe note.
        _say(client, made["chat_id"], "why no alerts?")
        sent = env.turns[-1]["prompt"]
        assert "Pulse `" in sent and "[[Pawn/Recipes/tv-55]]" in sent


def test_feed_entries_display_and_subscriptions_api(env: SimpleNamespace) -> None:
    from pawn_server.core import pulse_feed

    with TestClient(api_server.create_app(env.cfg)) as client:
        chat = _chat(client, title="Watch TVs")
        other = _chat(client, title="Reading list")
        pulse = _proposed(env, chat["conversation_key"])
        pulses.approve_pulse(env.cfg.db_dsn, pulse["id"])
        rows = [
            {"id": "a", "title": "OLED 55", "price": "€ 649", "url": "https://shop.example/a"},
            {"id": "b", "title": "QLED 55", "price": "€ 499", "url": "https://shop.example/b"},
        ]
        pulse_feed.ingest(env.cfg.db_dsn, pulse["id"], rows, "id")
        base = f"/v1/portal/pulses/{pulse['id']}"

        feed = client.get(f"{base}/entries?status=unread", headers=AUTH).json()
        assert feed["total"] == 2 and feed["display"]["link"] == "url"
        assert {e["data"]["title"] for e in feed["entries"]} == {"OLED 55", "QLED 55"}
        assert client.get(f"{base}/entries?status=bogus", headers=AUTH).status_code == 422
        assert client.get(f"{base}/entries?q=qled", headers=AUTH).json()["total"] == 1

        marked = client.post(
            f"{base}/entries/mark", json={"action": "read", "keys": ["a"]}, headers=AUTH
        ).json()
        assert marked == {"changed": 1, "unread": 1}
        assert client.get("/v1/portal/pulses", headers=AUTH).json()["data"][0]["unread"] == 1
        assert len(client.get(f"{base}/series", headers=AUTH).json()["data"]) == 1

        shown = client.patch(
            f"{base}/display", json={"display": {"title": "title", "view": "cards"}}, headers=AUTH
        )
        assert shown.status_code == 200 and shown.json()["pulse"]["display"]["view"] == "cards"
        bad = client.patch(f"{base}/display", json={"display": {"view": "x"}}, headers=AUTH)
        assert bad.status_code in (409, 422)

        sub = client.post(
            f"{base}/subscriptions",
            json={"target_kind": "chat", "target_ref": other["id"], "react": True},
            headers=AUTH,
        )
        assert sub.status_code == 200, sub.text
        detail = client.get(base, headers=AUTH).json()
        [s] = detail["subscribers"]
        assert s["conversation"] == other["conversation_key"] and s["label"] == "Reading list"
        # The subscribed chat now has a pulse dock.
        got = client.get(f"/v1/portal/chats/{other['id']}", headers=AUTH).json()
        assert got["pulse_count"] == 1
        gone = client.delete(f"/v1/portal/pulses/subscriptions/{s['id']}", headers=AUTH)
        assert gone.status_code == 200
        assert client.get(base, headers=AUTH).json()["subscribers"] == []
