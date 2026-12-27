"""Reminders and call briefings a phone rings by itself (docs/PHONE_BRIDGE.md#alerts)."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import PlannerConfig
from pawn_agent.utils.db import Device, DeviceCommand
from pawn_core.database import Base
from pawn_server.core import (
    api_server,
    device_alerts,
    device_commands,
    devices,
    drops,
    event_alerts,
    planner,
)
from tests.test_drop_reminders import NOW, _reminder, _row
from tests.test_drop_reminders import env as drops_env  # noqa: F401  (fixture)
from tests.test_event_alerts import _event


@pytest.fixture
def env(drops_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:  # noqa: F811
    engine = sa.create_engine(drops_env.cfg.db_dsn)
    Base.metadata.create_all(engine, tables=[Device.__table__, DeviceCommand.__table__])
    engine.dispose()
    drops_env.cfg.planner = PlannerConfig()
    drops_env.events = [_event()]
    monkeypatch.setattr(planner, "list_events", lambda _cfg, **_k: drops_env.events)
    drops_env.phone = _device(drops_env, "Phone", "phone", ["local_alerts"])
    drops_env.rung = []
    return drops_env


def _device(env: SimpleNamespace, name: str, kind: str, caps: list[str]) -> str:
    made = devices.register_device(env.cfg.db_dsn, name, kind=kind)
    devices.update_device(env.cfg.db_dsn, made["device_id"], capabilities=caps)
    return str(made["device_id"])


def _loop(env: SimpleNamespace, now: Any) -> dict[str, int]:
    return drops.reminders_pass(
        env.cfg, env.store, now=now, sleep=lambda _s: None,
        phone=lambda _cfg, **k: env.rung.append(k),
    )  # fmt: skip


def test_only_known_flags_are_kept(env: SimpleNamespace) -> None:
    view, _ = devices.update_device(
        env.cfg.db_dsn, env.phone, capabilities=["local_alerts", "notify", "made_up"]
    )
    assert view["capabilities"] == ["local_alerts", "notify"]
    assert "local_alerts" not in device_commands.TOOLS


def test_upcoming_lists_reminders_and_calls(env: SimpleNamespace) -> None:
    receipt = _reminder(env)
    got = device_alerts.upcoming(env.cfg, env.store, now=NOW)
    assert got["errors"] == []
    assert [(r["id"], r["text"], r["state"]) for r in got["reminders"]] == [
        (receipt["id"], "chiamare Anna", "pending")
    ]
    call = got["calls"][0]
    assert call["at"] == "2026-12-17T13:00:00Z"  # ten minutes before 14:10 in Rome
    assert call["brief"]["title"] == "Product weekly" and call["brief"]["minutes"] == 10
    env.events = [_event(all_day=True), _event(my_response="declined")]
    assert device_alerts.calls(env.cfg, now=NOW) == []
    env.cfg.planner.alerts.enabled = False
    assert device_alerts.calls(env.cfg, now=NOW) == []


def test_the_phone_goes_first_then_the_server(env: SimpleNamespace) -> None:
    receipt = _reminder(env)
    due = NOW + timedelta(hours=2)
    assert _loop(env, due + timedelta(seconds=10))["due"] == 0  # head start
    ring = device_alerts.claim(
        env.cfg, env.store, env.phone, kind="reminder", alert_id=receipt["id"], now=due
    )
    assert ring == {"ring": True} and _row(env, receipt["id"]).remind_state == "fired"
    assert _loop(env, due + timedelta(minutes=2))["due"] == 0 and env.rung == []

    silent = _reminder(env, "comprare il latte")
    assert _loop(env, due + timedelta(minutes=2))["phone"] == 1  # it never claimed
    assert "comprare il latte" in env.rung[0]["text"]
    late = device_alerts.claim(
        env.cfg, env.store, env.phone, kind="reminder", alert_id=silent["id"], now=due
    )
    assert late == {"ring": True}  # better twice than never


def test_a_snoozed_or_done_reminder_stays_quiet(env: SimpleNamespace) -> None:
    receipt = _reminder(env)

    def claim(now: Any) -> bool:
        return bool(
            device_alerts.claim_reminder(env.cfg, env.store, env.phone, receipt["id"], now=now)
        )

    assert not claim(NOW)  # two hours early: the phone has an old time
    drops.complete_reminder(env.cfg, env.store, receipt["id"])
    assert not claim(NOW + timedelta(hours=2))


def test_a_desktop_that_is_there_takes_it(env: SimpleNamespace) -> None:
    desk = _device(env, "Desk", "desktop", ["notify", "call_brief"])
    devices.update_presence(env.cfg.db_dsn, desk, {"state": "active"})
    receipt = _reminder(env)
    due = NOW + timedelta(hours=2)
    assert not device_alerts.claim_reminder(env.cfg, env.store, env.phone, receipt["id"], now=due)
    assert _row(env, receipt["id"]).remind_state == "pending"
    assert drops.claim_due(env.cfg, now=due) == [receipt["id"]]  # no head start either
    assert not device_alerts.claim_call(env.cfg, env.phone, "ev1", "2026-12-17T14:10", now=NOW)


def test_calls_ring_once(env: SimpleNamespace) -> None:
    def server(now: Any) -> dict[str, int]:
        return event_alerts.alerts_pass(
            env.cfg, lambda _ev: None, now=now, phone=lambda _cfg, **k: env.rung.append(k)
        )

    assert server(NOW)["phone"] == 0  # head start
    assert device_alerts.claim_call(env.cfg, env.phone, "ev1", "2026-12-17T14:10", now=NOW)
    assert server(NOW + timedelta(minutes=1))["phone"] == 0 and env.rung == []

    env.events = [_event(id="ev2")]
    assert server(NOW + timedelta(minutes=1))["phone"] == 1


def test_routes(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    made = devices.register_device(env.cfg.db_dsn, "Pocket", kind="phone")
    auth = {"Authorization": f"Bearer {made['device_token']}"}
    base = f"/v1/devices/{made['device_id']}"
    receipt = _reminder(env)
    with TestClient(api_server.create_app(env.cfg)) as client:
        assert "reminders" in client.get(f"{base}/alerts", headers=auth).json()
        path = f"{base}/reminders/{receipt['id']}"
        assert client.post(f"{path}/snooze", json={"minutes": 5}, headers=auth).json()["at"]
        assert client.post(f"{path}/done", headers=auth).json()["state"] == "done"
        claim = client.post(
            f"{base}/alerts/claim", json={"kind": "reminder", "id": receipt["id"]}, headers=auth
        )
        assert claim.json() == {"ring": False}
        bad = client.post(f"{base}/alerts/claim", json={"kind": "x", "id": "y"}, headers=auth)
        assert bad.status_code == 422
        assert client.get(f"{base}/alerts").status_code == 401
