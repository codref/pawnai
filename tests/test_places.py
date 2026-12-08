"""Places: trace / place events → map data, the phone_places tool and its map block."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.tools.phone_impl import phone_places_impl
from pawn_agent.utils.config import ApiSection, DevicesConfig
from pawn_agent.utils.db import Device, DeviceCommand, PhoneEvent
from pawn_core.database import Base
from pawn_server.core import api_server, devices, places

AUTH = {"Authorization": "Bearer tok"}


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'places.db'}"
    engine = sa.create_engine(dsn)
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE knowledge_chunks (id TEXT PRIMARY KEY, source_ref TEXT)"))
    Base.metadata.create_all(engine, tables=[Device.__table__, PhoneEvent.__table__, DeviceCommand.__table__])
    engine.dispose()
    return SimpleNamespace(
        api=ApiSection(token="tok"),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        devices=DevicesConfig(retention_days=0, index_kinds=[]),
        coworker=SimpleNamespace(timezone="Europe/Rome"),
    )


def _window(start: datetime, i: int, path: list[list[float]], **extra) -> dict:
    ts = start + timedelta(minutes=15 * i)
    return {
        "kind": "trace",
        "ts": ts.isoformat(),
        "dedup_key": f"trace:{i}",
        "payload": {"window_s": 900, "path": path, "motion": {"walking": 600, "still": 300}, "distance_m": 500, "steps": 700, **extra},
    }


def _seed(cfg: SimpleNamespace, share: list[str] | None = None) -> str:
    device_id = devices.register_device(cfg.db_dsn, "Pixel")["device_id"]
    devices.update_device(cfg.db_dsn, device_id, enabled_categories=share or ["trace", "place"])
    now = datetime.utcnow().replace(microsecond=0)
    start = now - timedelta(hours=3)
    events = [
        _window(start, 0, [[45.0700, 7.6800], [45.0710, 7.6800]]),
        _window(start, 1, [[45.0710, 7.6800], [45.0720, 7.6810]]),
        # 2 hours later: a new segment
        _window(start, 9, [[45.0750, 7.6900]]),
        {
            "kind": "place",
            "ts": (now - timedelta(hours=1)).isoformat(),
            "dedup_key": "place:1",
            "payload": {"kind": "parking", "lat": 45.07549, "lon": 7.67823, "address": "Via San Domenico 15f, Torino", "auto": False, "mark_id": 1, "accuracy_m": 15},
        },
        {
            "kind": "place",
            "ts": (now - timedelta(days=5)).isoformat(),
            "dedup_key": "place:2",
            "payload": {"kind": "place", "label": "palestra", "lat": 45.08, "lon": 7.69, "mark_id": 2},
        },
    ]
    devices.ingest_events(cfg.db_dsn, device_id, events)
    return device_id


def test_places_view_segments_heat_totals(cfg: SimpleNamespace) -> None:
    device_id = _seed(cfg)
    since = datetime.utcnow() - timedelta(hours=6)
    view = places.places_view(cfg, device_id, since, None)
    assert [len(s) for s in view["path"]] == [4, 1]
    assert view["totals"]["windows"] == 3 and view["totals"]["steps"] == 2100
    assert view["totals"]["distance_m"] == 1500 and view["totals"]["walking_s"] == 1800
    assert sum(c["minutes"] for c in view["heat"]) == pytest.approx(45.0)
    assert [m["kind"] for m in view["marks"]] == ["parking"]  # the gym is older than the range
    assert view["tiles"]["url"].startswith("https://tile.openstreetmap.org/")
    # No range: the latest marks, no trace.
    latest = places.places_view(cfg, device_id, None, None)
    assert len(latest["marks"]) == 2 and latest["path"] == []


def test_places_endpoint_auth(cfg: SimpleNamespace) -> None:
    device_id = _seed(cfg)
    with TestClient(api_server.create_app(cfg)) as client:
        res = client.get(f"/v1/devices/{device_id}/places", params={"from": "6h"}, headers=AUTH)
        assert res.status_code == 422
        since = (datetime.utcnow() - timedelta(hours=6)).isoformat()
        res = client.get(f"/v1/devices/{device_id}/places", params={"from": since}, headers=AUTH)
        assert res.status_code == 200 and res.json()["totals"]["windows"] == 3
        assert client.get(f"/v1/devices/{device_id}/places", headers={"Authorization": "Bearer nope"}).status_code == 401


def _block(text: str) -> dict:
    m = re.search(r"```pawn-block\n(.*?)\n```", text, re.S)
    assert m, text
    return json.loads(m.group(1))


def test_phone_places_parking(cfg: SimpleNamespace) -> None:
    device_id = _seed(cfg)
    out = phone_places_impl(cfg, kind="parking")
    assert "parking at Via San Domenico 15f, Torino (45.07549,7.67823) ±15 m" in out
    spec = _block(out)
    assert spec["type"] == "map" and spec["device"] == device_id and "trace" not in spec
    assert spec["points"] == [{"lat": 45.07549, "lon": 7.67823, "label": "Parking", "kind": "parking"}]


def test_phone_places_named_and_movement(cfg: SimpleNamespace) -> None:
    _seed(cfg)
    out = phone_places_impl(cfg, kind="place", label="pale")
    assert "place palestra" in out and _block(out)["points"][0]["label"] == "palestra"
    out = phone_places_impl(cfg, kind="trace", since="6h")
    assert "3 quarter-hours recorded, 1.5 km, 2100 steps" in out
    spec = _block(out)
    assert spec["trace"]["from"].endswith("Z") and spec["trace"]["to"] is None


def test_phone_skill_has_places() -> None:
    from pawn_agent.core.sallm_skills import build_pawn_skills

    assert "phone_places" in build_pawn_skills().get("phone").tools


def test_phone_places_not_shared(cfg: SimpleNamespace) -> None:
    _seed(cfg, share=["sms"])
    assert "No phone shares movement or places" in phone_places_impl(cfg)
