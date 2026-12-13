"""Browsing history (Trail): /v1/web/visits, /pages/text, /search, /forget."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from pawn_agent.utils.config import WebTrailConfig
from pawn_server.core import api_server, web_trail
from tests.test_portal_api import AUTH, env  # noqa: F401 — shared fixture

ARTICLE = (
    "<html><head><title>Vector DB pricing</title></head><body><article>"
    + "".join(
        f"<p>Paragraph {i}: pgvector, Qdrant and Weaviate compared on price per million vectors "
        f"and on how they scale when the index no longer fits in memory.</p>"
        for i in range(12)
    )
    + "</article></body></html>"
)


@pytest.fixture
def trail(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:  # noqa: F811
    env.cfg.web_trail = WebTrailConfig(denylist=["*.bank.example", "mail.example.com"])
    indexed: list[str] = []
    monkeypatch.setattr(web_trail, "index_page", lambda cfg, pid: indexed.append(pid) or 1)
    monkeypatch.setattr(web_trail, "_semantic", lambda cfg, q, limit: [])
    monkeypatch.setattr(web_trail, "_last_prune", float("inf"))
    env.indexed = indexed
    return env


def _visit(vid: str, url: str, at: str, dwell: int = 5, title: str = "") -> dict:
    return {"id": vid, "url": url, "title": title, "visited_at": at, "dwell_s": dwell}


def test_host_denied_patterns() -> None:
    deny = ["*.bank.example", "mail.example.com", "*paypal*"]
    assert web_trail.host_denied("bank.example", deny)
    assert web_trail.host_denied("www.bank.example", deny)
    assert web_trail.host_denied("mail.example.com", deny)
    assert web_trail.host_denied("www.paypal.com", deny)
    assert not web_trail.host_denied("example.com", deny)
    assert not web_trail.host_denied("notbank.example", deny)


def test_visits_are_idempotent_and_denylist_skipped(trail: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(trail.cfg)) as client:
        assert client.post("/v1/web/visits", json={"visits": []}).status_code == 401
        batch = [
            _visit("v1", "https://example.com/a?utm_source=x#top", "2026-12-01T10:00:00Z", 5, "A"),
            _visit("v2", "https://www.bank.example/login", "2026-12-01T10:01:00Z"),
            _visit("v3", "chrome://settings", "2026-12-01T10:02:00Z"),
        ]
        got = client.post("/v1/web/visits", headers=AUTH, json={"visits": batch}).json()
        assert got == {"stored": 1, "updated": 0, "skipped": 2}

        # The same visit again, longer: only dwell / left_at move.
        again = [{**batch[0], "dwell_s": 40, "left_at": "2026-12-01T10:00:40Z"}]
        got = client.post("/v1/web/visits", headers=AUTH, json={"visits": again}).json()
        assert got == {"stored": 0, "updated": 1, "skipped": 0}
        client.post(
            "/v1/web/visits",
            headers=AUTH,
            json={"visits": [_visit("v4", "https://example.com/a", "2026-12-02T09:00:00Z", 10)]},
        )

        rows = client.get("/v1/web/visits", headers=AUTH).json()["visits"]
        assert [r["id"] for r in rows] == ["v4", "v1"]
        page = rows[0]["page"]
        assert page["url"] == "https://example.com/a"
        assert page["visit_count"] == 2
        assert page["dwell_total_s"] == 50
        assert page["title"] == "A"

        day = client.get(
            "/v1/web/visits",
            headers=AUTH,
            params={"from": "2026-12-01T00:00:00Z", "to": "2026-12-02T00:00:00Z"},
        ).json()["visits"]
        assert [r["id"] for r in day] == ["v1"]

        # The rail's "This page" carries the Trail line.
        summary = client.get("/v1/web/page", headers=AUTH, params={"url": "https://example.com/a"}).json()
        assert summary["trail"]["visit_count"] == 2


def test_page_text_once_per_change_and_search(trail: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(trail.cfg)) as client:
        client.post(
            "/v1/web/visits",
            headers=AUTH,
            json={"visits": [_visit("v1", "https://blog.example.com/db", "2026-11-03T10:00:00Z", 90)]},
        )
        body = {"url": "https://blog.example.com/db", "title": "Vector DB pricing", "html": ARTICLE}
        first = client.post("/v1/web/pages/text", headers=AUTH, json=body).json()
        assert first["changed"] is True and first["chars"] > 200
        assert trail.indexed == [first["page_id"]]
        second = client.post("/v1/web/pages/text", headers=AUTH, json=body).json()
        assert second["changed"] is False
        assert trail.indexed == [first["page_id"]]

        denied = client.post(
            "/v1/web/pages/text",
            headers=AUTH,
            json={"url": "https://mail.example.com/inbox", "text": "secret"},
        )
        assert denied.status_code == 403

        hits = client.get("/v1/web/search", headers=AUTH, params={"q": "qdrant pricing"}).json()["pages"]
        assert [h["id"] for h in hits] == [first["page_id"]]
        assert "qdrant" in hits[0]["snippet"].lower()
        assert hits[0]["has_text"] is True

        none = client.get(
            "/v1/web/search", headers=AUTH, params={"q": "qdrant", "domain": "other.org"}
        ).json()["pages"]
        assert none == []
        dated = client.get(
            "/v1/web/search",
            headers=AUTH,
            params={"q": "qdrant", "from": "2026-12-01T00:00:00Z"},
        ).json()["pages"]
        assert dated == []

        shown = client.get(f"/v1/web/pages/{first['page_id']}", headers=AUTH).json()
        assert "Weaviate" in shown["text"]
        assert shown["visits"][0]["dwell_s"] == 90


def test_semantic_hits_merge(trail: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(api_server.create_app(trail.cfg)) as client:
        got = client.post(
            "/v1/web/pages/text",
            headers=AUTH,
            json={"url": "https://docs.example.org/ann", "title": "ANN indexes", "text": "HNSW graphs " * 20},
        ).json()
        monkeypatch.setattr(
            web_trail,
            "_semantic",
            lambda cfg, q, limit: [
                {"source_ref": f"web:{got['page_id']}", "text": "HNSW graphs trade memory", "distance": 0.3}
            ],
        )
        hits = client.get("/v1/web/search", headers=AUTH, params={"q": "nearest neighbour"}).json()["pages"]
        assert [h["id"] for h in hits] == [got["page_id"]]
        assert hits[0]["score"] == pytest.approx(0.7)


def test_forget_domain_and_range(trail: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(trail.cfg)) as client:
        client.post(
            "/v1/web/visits",
            headers=AUTH,
            json={
                "visits": [
                    _visit("a1", "https://news.example.com/1", "2026-12-01T10:00:00Z"),
                    _visit("a2", "https://example.com/2", "2026-12-01T11:00:00Z"),
                    _visit("b1", "https://other.org/x", "2026-12-01T12:00:00Z"),
                    _visit("b2", "https://other.org/x", "2026-12-05T12:00:00Z"),
                ]
            },
        )
        assert client.post("/v1/web/forget", headers=AUTH, json={}).status_code == 422

        got = client.post("/v1/web/forget", headers=AUTH, json={"domain": "example.com"}).json()
        assert got == {"visits": 2, "pages": 2}

        got = client.post(
            "/v1/web/forget",
            headers=AUTH,
            json={"from": "2026-12-01T00:00:00Z", "to": "2026-12-02T00:00:00Z"},
        ).json()
        assert got == {"visits": 1, "pages": 0}
        rows = client.get("/v1/web/visits", headers=AUTH).json()["visits"]
        assert [r["id"] for r in rows] == ["b2"]
        assert rows[0]["page"]["visit_count"] == 1
        assert rows[0]["page"]["first_seen"].startswith("2026-12-05")

        assert client.delete(f"/v1/web/pages/{rows[0]['page']['id']}", headers=AUTH).status_code == 204
        assert client.get("/v1/web/visits", headers=AUTH).json()["visits"] == []


def test_disabled_refuses_recording(trail: SimpleNamespace) -> None:
    trail.cfg.web_trail = WebTrailConfig(enabled=False)
    with TestClient(api_server.create_app(trail.cfg)) as client:
        assert client.get("/v1/web/trail/config", headers=AUTH).json()["enabled"] is False
        resp = client.post(
            "/v1/web/visits",
            headers=AUTH,
            json={"visits": [_visit("v1", "https://example.com/", "2026-12-01T10:00:00Z")]},
        )
        assert resp.status_code == 409


def test_retention_prunes_old_visits(trail: SimpleNamespace) -> None:
    trail.cfg.web_trail = WebTrailConfig(retention_days=30)
    web_trail.record_visits(
        trail.cfg,
        [
            _visit("old", "https://example.com/old", "2020-01-01T00:00:00Z"),
            _visit("new", "https://example.com/new", web_trail._now().isoformat()),
        ],
    )
    assert web_trail.prune(trail.cfg) == {"visits": 1, "pages": 1}
    assert [v["id"] for v in web_trail.list_visits(trail.cfg)] == ["new"]
