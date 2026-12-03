"""Pulse feeds (docs/BROWSE.md#feeds): ingest, display spec, reading state, edits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pawn_server.core import pulse_feed, pulses
from tests.test_pulses import Runner, _fire, _pulse, env  # noqa: F401 — fixture

HN = [
    {
        "id": "https://a.example/x",
        "title": "Prelude 9B open model",
        "score": 589,
        "url": "https://a.example/x",
    },
    {
        "id": "https://b.example/y",
        "title": "NixOS 26.11",
        "score": 216,
        "url": "https://b.example/y",
    },
]


def test_number_is_strict() -> None:
    assert pulse_feed.number(589) == 589
    assert pulse_feed.number("€ 1.299") == 1299
    assert pulse_feed.number("12%") == 12
    assert pulse_feed.number("Prelude 9B open model") is None
    assert pulse_feed.number(True) is None


def test_infer_display_hn() -> None:
    spec = pulse_feed.infer_display(None, HN, "id")
    assert spec["title"] == "title" and spec["link"] == "url"
    fields = [c["field"] for c in spec["columns"]]
    assert fields[0] == "score" and "id" not in fields and "title" not in fields
    assert spec["sort"] == {"field": "score", "desc": True}
    assert spec["view"] == "table"
    assert pulse_feed.clean_display(spec)["columns"][0]["type"] == "number"


def test_clean_display_refuses_junk() -> None:
    with pytest.raises(pulse_feed.DisplayError):
        pulse_feed.clean_display({"columns": [{"field": "x", "type": "blink"}]})
    with pytest.raises(pulse_feed.DisplayError):
        pulse_feed.clean_display("{nope")
    assert pulse_feed.clean_display({"sort": "-score"})["sort"] == {"field": "score", "desc": True}


def test_fire_fills_the_feed(env: SimpleNamespace) -> None:  # noqa: F811
    dsn = env.cfg.db_dsn
    pulse = _pulse(env, condition_kind="new", origin_conversation="chat:hn")
    runner = Runner()
    third = {
        "id": "https://c.example/z",
        "title": "Show HN",
        "score": 241,
        "url": "https://c.example/z",
    }
    runner.outputs = [
        HN,
        [{**HN[0], "score": 600}, HN[1]],
        [{**HN[0], "score": 600}, third],
    ]
    _fire(env, pulse["id"], runner)
    found = pulse_feed.list_entries(dsn, pulse["id"])
    assert found["total"] == 2 and found["totals"]["unread"] == 2
    assert found["display"]["title"] == "title"  # inferred on the first run
    assert not any(e["fresh"] for e in found["entries"])  # baseline is not "new"

    _fire(env, pulse["id"], runner)
    a = pulse_feed.list_entries(dsn, pulse["id"], keys=[HN[0]["id"]])["entries"][0]
    assert [p["score"] for p in a["history"]] == [589, 600] and a["updated"]

    out = _fire(env, pulse["id"], runner)
    assert out["outcome"] == "alert"
    found = pulse_feed.list_entries(dsn, pulse["id"], status="all")
    by_key = {e["key"]: e for e in found["entries"]}
    assert by_key[third["id"]]["fresh"] and by_key[third["id"]]["alerted_at"]
    assert by_key[HN[1]["id"]]["gone_at"]
    assert found["totals"] == {**found["totals"], "current": 2, "gone": 1, "alerted": 1, "new": 1}
    # History only grows when a number changes.
    assert len(by_key[HN[0]["id"]]["history"]) == 2

    runs = pulse_feed.series(dsn, pulse["id"])
    assert [r["new"] for r in runs] == [2, 0, 1] and runs[-1]["gone"] == 1
    assert runs[0]["metrics"]["score"]["max"] == 589

    assert pulse_feed.mark(dsn, pulse["id"], None, "read") == 2
    assert pulse_feed.unread_counts(dsn) == {}
    assert pulse_feed.mark(dsn, pulse["id"], [third["id"]], "save") == 1
    assert pulse_feed.list_entries(dsn, pulse["id"], status="saved")["total"] == 1
    assert pulse_feed.list_entries(dsn, pulse["id"], q="show hn")["total"] == 1

    text = pulse_feed.feed_text(dsn, pulse["id"], status="all")
    hit = next(e for e in text["entries"] if e["key"] == HN[0]["id"])
    assert hit["title"].startswith("Prelude") and hit["url"] == HN[0]["url"]
    assert hit["trend"] == {"score": "589 → 600"}
    line = pulse_feed.entry_line(third, found["display"])
    assert line == "Show HN — https://c.example/z (score 241)"

    alert = next(e for e in pulses.list_events(dsn, pulse_id=pulse["id"]) if e["kind"] == "alert")
    assert alert["data"]["entries"] == [third]
    brief = pulses.conversation_brief(dsn, "chat:hn")
    assert "    - Show HN — https://c.example/z (score 241)" in brief

    pulses.delete_pulse(dsn, pulse["id"])
    assert pulse_feed.series(dsn, pulse["id"]) == []


def test_display_edit_is_undoable(env: SimpleNamespace) -> None:  # noqa: F811
    dsn = env.cfg.db_dsn
    pulse = _pulse(env)
    view, event = pulses.update_pulse(
        dsn, pulse["id"], display={"title": "name", "view": "cards", "sort": "-price"}
    )
    assert view["display"]["view"] == "cards"
    assert event and "display:" in event["text"] and "shown as cards" in event["text"]
    with pytest.raises(pulses.PulseError):
        pulses.update_pulse(dsn, pulse["id"], display={"view": "hologram"})
    restored = pulses.undo_event(dsn, event["id"])
    assert restored["display"] is None


# ── Subscriptions, reactions, board wire cards ────────────────────────────

from tests.test_pulses import _chat_messages, _portal_chat  # noqa: E402


class FakeTurn:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(self, cfg, **kw):  # type: ignore[no-untyped-def]
        self.calls.append(kw)
        return SimpleNamespace(run_id=f"run{len(self.calls)}", response="Two are worth it: …")


def test_subscribers_get_alerts_reactions_and_digests(env: SimpleNamespace) -> None:  # noqa: F811
    import asyncio
    from datetime import timedelta

    from pawn_server.core import boards, pulse_subs

    dsn = env.cfg.db_dsn
    origin = _portal_chat(env)
    other = _portal_chat(env)
    pulse = _pulse(env, condition_kind="new", origin_conversation=origin["conversation_key"])
    board = boards.create_board(env.cfg, title="AI watch", kind="manual")
    runner = Runner()
    runner.outputs = [
        HN,
        [
            *HN,
            {
                "id": "https://c.example/z",
                "title": "Show HN",
                "score": 241,
                "url": "https://c.example/z",
            },
        ],
    ]
    _fire(env, pulse["id"], runner)
    _fire(env, pulse["id"], runner)  # alerts; nobody subscribes yet
    assert len(_chat_messages(env, origin["id"])) == 1  # the origin chat's alert card

    with pytest.raises(pulse_subs.SubscriptionError):
        pulse_subs.subscribe(dsn, pulse["id"], "board", "b-nope")
    sub_chat = pulse_subs.subscribe(dsn, pulse["id"], "chat", other["id"], react=True)
    assert sub_chat["target_ref"] == other["conversation_key"]  # chat id → key
    pulse_subs.subscribe(dsn, pulse["id"], "board", board["name"], react=True)
    again = pulse_subs.subscribe(dsn, pulse["id"], "chat", other["conversation_key"], react=True)
    assert again["id"] == sub_chat["id"]  # one per target

    turn = FakeTurn()
    view = pulses.get_pulse(dsn, pulse["id"])
    entry = {
        "id": "https://c.example/z",
        "title": "Show HN",
        "score": 241,
        "url": "https://c.example/z",
    }
    done = asyncio.run(
        pulse_subs.deliver_alert(env.cfg, view, [entry], item_id="i1", turn=turn, wait=True)
    )
    assert {d["react"] for d in done} == {True}
    # The other chat got the card and Pawn's take; the origin chat got neither from here.
    other_msgs = _chat_messages(env, other["id"])
    assert other_msgs[0].context["pulse"]["kind"] == "alert"
    assert other_msgs[1].content == "Two are worth it: …"
    assert other_msgs[1].context["pulse_react"]["id"] == pulse["id"]
    assert len(_chat_messages(env, origin["id"])) == 1
    chat_turn = next(c for c in turn.calls if c["session_id"] == other["conversation_key"])
    assert "Show HN — https://c.example/z (score 241)" in chat_turn["prompt"]
    assert chat_turn["source"] == "pulse"
    board_turn = next(c for c in turn.calls if c.get("voice") is not None)
    assert "board_propose" in board_turn["prompt"]

    # Reactions are rate-limited per subscription.
    turn2 = FakeTurn()
    asyncio.run(pulse_subs.deliver_alert(env.cfg, view, [entry], turn=turn2, wait=True))
    assert turn2.calls == []

    # Board: wire cards from the subscribed pulse, and strings that stay.
    g = boards.build(env.cfg, board["name"])
    wires = [n for n in g["nodes"] if n["kind"] == "wire"]
    assert len(wires) == 3 and wires[0]["meta"]["pulse_name"] == "TV deals"
    assert wires[0]["meta"]["url"]
    note = boards.add_note(dsn, board["name"], title="Open models are catching up")
    tied = boards.tie_wire(dsn, board["name"], wires[0]["id"], f"note:{note['id']}", "updates")
    g = boards.build(env.cfg, board["name"])
    assert tied["edge"]["id"] in {e["id"] for e in g["edges"]}
    assert wires[0]["id"] in boards.get_board(dsn, board["name"])["pins"]
    snap = boards.snapshot(env.cfg, board["name"])
    assert "WIRE" in snap and "pulse_name=TV deals" in snap
    boards.cut_wire(dsn, board["name"], tied["edge"]["id"])
    assert tied["edge"]["id"] not in {
        e["id"] for e in boards.build(env.cfg, board["name"])["edges"]
    }

    # Digest: unread entries batched into the chat at the cron.
    pulse_subs.subscribe(dsn, pulse["id"], "chat", other["id"], mode="digest", cron="0 8 * * *")
    later = pulse_subs._now() + timedelta(days=2)
    assert asyncio.run(pulse_subs.run_digests(env.cfg, now=later, wait=True)) == 1
    digest = _chat_messages(env, other["id"])[-1]
    assert digest.content.startswith("**Pulse TV deals** · digest: 3 unread")
    assert asyncio.run(pulse_subs.run_digests(env.cfg, now=later, wait=True)) == 0

    pulses.delete_pulse(dsn, pulse["id"])
    assert pulse_subs.list_subscriptions(dsn) == []


def test_feed_mark_subscribe_tools(
    env: SimpleNamespace,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from pawn_agent.tools.cli import recipes as cli

    monkeypatch.setattr(cli, "load_agent_config", lambda _: env.cfg)
    pulse = _pulse(env, condition_kind="new")
    runner = Runner()
    runner.outputs = [HN, [{**HN[0], "score": 650}, HN[1]]]
    _fire(env, pulse["id"], runner)
    _fire(env, pulse["id"], runner)
    capsys.readouterr()

    assert cli.main(["feed", "--pulse", pulse["id"], "--status", "unread"]) == 0
    out = capsys.readouterr().out
    assert "2 matching" in out and "Prelude 9B open model" in out
    assert "trend score 589 → 650" in out and "unread" in out
    assert cli.main(["feed", "--pulse", pulse["id"], "--json"]) == 0
    assert '"title": "Prelude 9B open model"' in capsys.readouterr().out

    key = HN[0]["id"]
    assert cli.main(["mark", "--pulse", pulse["id"], "--keys", key, "--read"]) == 0
    assert "Marked 1 read; 1 unread left" in capsys.readouterr().out
    assert cli.main(["mark", "--pulse", pulse["id"], "--read"]) == 1  # needs keys or --all
    assert cli.main(["mark", "--pulse", pulse["id"], "--all", "--read"]) == 0
    capsys.readouterr()

    assert cli.main(["show", "--pulse", pulse["id"]]) == 0
    out = capsys.readouterr().out
    assert (
        "Feed: 2 entries (0 unread" in out
        and "- Prelude 9B open model — https://a.example/x" in out
    )

    assert (
        cli.main(["subscribe", "--pulse", pulse["id"], "--conversation", "chat:k9", "--react"]) == 0
    )
    assert "chat chat:k9: every alert, Pawn reacts" in capsys.readouterr().out
    assert (
        cli.main(
            ["subscribe", "--pulse", pulse["id"], "--conversation", "chat:k9", "--unsubscribe"]
        )
        == 0
    )
    assert "Removed 1" in capsys.readouterr().out

    assert cli.main(["update", "--pulse", pulse["id"], "--display", '{"view": "cards"}']) == 0
    assert "shown as cards" in capsys.readouterr().out
