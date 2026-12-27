"""Call alerts: prep and one ping before each timed event."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.utils.config import CoworkerConfig, PlannerConfig
from pawn_core.database import Base, _get_session
from pawn_server.core import assistant_delivery as delivery
from pawn_server.core import device_commands as dc
from pawn_server.core import event_alerts, planner
from pawn_server.core.portal_models import PORTAL_TABLES, EventAlert

# 14:00 in Rome.
NOW = datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc)


def _event(**extra: Any) -> dict[str, Any]:
    return {
        "id": "ev1", "title": "Product weekly", "start": "2026-12-17T14:10", "end": "2026-12-17T15:00",
        "attendees": ["Ada", "Bob"], "topics": ["Q1"], "meeting_url": "https://meet.example/x",
        "prep": "", "has_prep": False, "focus": False, "focus_before": 0, "path": "Pawn/Events/a.md",
        **extra,
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'a.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg = SimpleNamespace(
        db_dsn=dsn, planner=PlannerConfig(), coworker=CoworkerConfig(timezone="Europe/Rome"),
        queue_producers={},
    )
    e = SimpleNamespace(cfg=cfg, events=[_event()], sent=[], phone=[], prep=[], devices={"call_brief"}, takes=True)
    monkeypatch.setattr(planner, "list_events", lambda _cfg, **_k: e.events)
    monkeypatch.setattr(
        delivery, "pick_assistant",
        lambda _cfg, tool, **_k: SimpleNamespace(id="desk") if tool in e.devices else None,
    )

    def send(_cfg: Any, _target: Any, tool: str, args: dict, **_k: Any) -> bool:
        e.sent.append((tool, dc.validate_args(tool, args)))
        return e.takes

    monkeypatch.setattr(delivery, "send_to_assistant", send)
    return e


def _run(env: SimpleNamespace, now: datetime = NOW, phone: Any = None) -> dict[str, int]:
    take = phone or (lambda _cfg, **k: env.phone.append(k))
    return event_alerts.alerts_pass(env.cfg, env.prep.append, now=now, phone=take)


def _alerts(env: SimpleNamespace) -> dict[str, str]:
    with _get_session(env.cfg.db_dsn) as db:
        return {r.kind: r.state for r in db.query(EventAlert)}


def test_ping_carries_the_briefing_and_is_sent_once(env: SimpleNamespace) -> None:
    env.events = [_event(prep="- ask about Q1", has_prep=True)]
    assert _run(env)["assistant"] == 1
    tool, args = env.sent[0]
    assert tool == "call_brief"
    assert args["minutes"] == 10 and args["start"] == "2026-12-17T14:10:00+01:00"
    assert args["attendees"] == ["Ada", "Bob"] and args["prep"] == "- ask about Q1"
    assert args["join_url"] == "https://meet.example/x"
    for later in (1, 5, 11):
        _run(env, NOW + timedelta(minutes=later))
    assert len(env.sent) == 1 and env.phone == []


def test_prep_is_queued_once_half_an_hour_before(env: SimpleNamespace) -> None:
    _run(env, NOW - timedelta(minutes=25))
    assert env.prep == []
    _run(env, NOW - timedelta(minutes=20))
    _run(env, NOW - timedelta(minutes=19))
    assert [e["id"] for e in env.prep] == ["ev1"] and env.sent == []


def test_existing_prep_is_kept(env: SimpleNamespace) -> None:
    env.events = [_event(has_prep=True)]
    _run(env, NOW - timedelta(minutes=20))
    assert env.prep == []


def test_late_prep_does_not_hold_the_ping(env: SimpleNamespace) -> None:
    """An event that appears five minutes before: both happen, with what there is."""
    stats = _run(env, NOW + timedelta(minutes=5))
    assert (stats["prep"], stats["assistant"]) == (1, 1)
    assert env.sent[0][1]["minutes"] == 5 and "prep" not in env.sent[0][1]


def test_moved_event_is_announced_again(env: SimpleNamespace) -> None:
    _run(env)
    env.events = [_event(start="2026-12-17T16:00", end="2026-12-17T17:00")]
    _run(env, NOW + timedelta(minutes=1))
    assert len(env.sent) == 1
    _run(env, NOW + timedelta(hours=1, minutes=50))
    assert len(env.sent) == 2


@pytest.mark.parametrize(
    "extra",
    [
        {"start": "2026-12-17"}, {"start": ""}, {"all_day": True},
        {"start": "2026-12-17T14:10", "end": "2026-12-18T14:10"},
        {"cancelled": True}, {"my_response": "declined"},
    ],
)
def test_untimed_all_day_and_dead_events_are_skipped(env: SimpleNamespace, extra: dict) -> None:
    env.events = [_event(**extra)]
    assert not any(_run(env).values())


def test_starred_event_uses_its_own_lead(env: SimpleNamespace) -> None:
    env.events = [_event(focus=True, focus_before=25, has_prep=True)]
    _run(env, NOW - timedelta(minutes=15))
    assert env.sent[0][1]["minutes"] == 25


@pytest.mark.parametrize("only, extra, pinged", [
    ("people", {}, True), ("people", {"attendees": []}, False),
    ("starred", {}, False), ("starred", {"focus": True}, True),
])
def test_only(env: SimpleNamespace, only: str, extra: dict, pinged: bool) -> None:
    env.cfg.planner.alerts.only = only
    env.events = [_event(**extra)]
    _run(env)
    assert bool(env.sent) is pinged


def test_assistant_without_the_tool_gets_a_notification(env: SimpleNamespace) -> None:
    env.devices = {"notify"}
    _run(env)
    tool, args = env.sent[0]
    assert tool == "notify" and args["text"].startswith("14:10 · Product weekly · Ada, Bob")


def test_phone_when_the_desk_is_away_or_does_not_answer(env: SimpleNamespace) -> None:
    env.takes = False
    assert _run(env)["phone"] == 1
    assert env.phone[0]["kind"] == "call" and "Product weekly" in env.phone[0]["text"]
    assert len(env.sent) == 1  # no second wait on the same desk


def test_waits_when_nobody_can_be_told_and_retries(env: SimpleNamespace) -> None:
    env.devices = set()
    stats = event_alerts.alerts_pass(env.cfg, env.prep.append, now=NOW)  # no phone configured
    assert stats["waiting"] == 1 and _alerts(env)["ping"] == "pending"
    env.devices = {"call_brief"}
    _run(env, NOW + timedelta(minutes=1))
    assert _alerts(env)["ping"] == "done" and len(env.sent) == 1


def test_broken_phone_gives_up_after_three_tries(env: SimpleNamespace) -> None:
    env.devices = set()

    def broken(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("ntfy down")

    for minute in range(5):
        _run(env, NOW + timedelta(minutes=minute), phone=broken)
    assert _alerts(env)["ping"] == "failed"


def test_two_processes_and_a_crash(env: SimpleNamespace) -> None:
    first = event_alerts.claim(env.cfg, "ev1", "s", "ping", NOW)
    assert first and event_alerts.claim(env.cfg, "ev1", "s", "ping", NOW) is None
    # The first one died: after a while somebody else takes over, once.
    later = NOW + timedelta(minutes=6)
    assert event_alerts.claim(env.cfg, "ev1", "s", "ping", later) == first
    assert event_alerts.claim(env.cfg, "ev1", "s", "ping", later) is None


def test_call_brief_args_are_cut_not_refused() -> None:
    args = dc.validate_args("call_brief", {
        "title": "T", "start": "2026-12-17T14:10:00+01:00", "prep": "x" * 9000,
        "attendees": ["a"] * 60, "join_url": "javascript:alert(1)",
    })
    assert len(args["prep"]) == 6000 and len(args["attendees"]) == 40 and "join_url" not in args
    with pytest.raises(dc.CommandError):
        dc.validate_args("call_brief", {"title": "T"})


def test_migration_matches_the_model(tmp_path: Path) -> None:
    import importlib.util

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    path = Path(__file__).resolve().parents[1] / "migrations/versions/0065_event_alerts.py"
    spec = importlib.util.spec_from_file_location("m0065", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        module.upgrade()
        module.upgrade()  # safe to repeat
        have = {c["name"] for c in sa.inspect(conn).get_columns("event_alerts")}
        assert have == {c.name for c in EventAlert.__table__.columns}
        module.downgrade()
        assert "event_alerts" not in sa.inspect(conn).get_table_names()
