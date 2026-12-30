"""Notification links: the portal, and a dead drop for each message (docs/SHARING.md)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.utils.config import SharingConfig
from pawn_agent.utils.db import CoworkerItem, _get_session
from pawn_server.core import notify as notify_mod
from pawn_server.core import notify_links, shares, vault_tasks
from tests.test_portal_api import AUTH, env  # noqa: F401 - fixture
from tests.test_shares import _open, sh  # noqa: F401 - fixture

BASE = "https://pawn.test:4000"


@pytest.fixture
def nt(sh: SimpleNamespace, monkeypatch: Any) -> SimpleNamespace:  # noqa: F811
    engine = sa.create_engine(sh.cfg.db_dsn)
    CoworkerItem.__table__.create(engine, checkfirst=True)
    engine.dispose()
    sh.cfg.sharing = SharingConfig(enabled=True, public_url=f"{BASE}/portal/", notify_drops=True)
    sh.cfg.queue_producers = {"matrix": SimpleNamespace()}
    sh.cfg.coworker = SimpleNamespace(
        matrix_target="matrix",
        notify=SimpleNamespace(ntfy_url="https://ntfy.example", topic="pawn", token=""),
    )
    sh.cfg.vault_watcher = SimpleNamespace(matrix_target="matrix")
    sh.sent, sh.ntfy, sh.receipt = [], [], "ok"

    async def push(_cfg: Any, *, target: str, command: str, payload: dict) -> str:
        sh.sent.append(payload["text"])
        return sh.receipt

    monkeypatch.setattr("pawn_agent.tools.push_queue_message.push_queue_message_impl", push)
    monkeypatch.setattr(vault_tasks, "push_queue_message_impl", push)
    monkeypatch.setattr(
        notify_mod, "_ntfy", lambda _cfg, *, text, link: sh.ntfy.append((text, link))
    )
    monkeypatch.setattr(itemdb, "record_decision", lambda *_a, **_k: "id")
    return sh


def _item(nt: SimpleNamespace, **fields: Any) -> dict[str, Any]:
    base = {
        "source_kind": "note",
        "source_ref": "Private/Folder/Kickoff.md",
        "kind": "commitment",
        "text": "Send the offer to [[People/Marta|Marta]]",
        "context": "Agreed at the end.",
        "quote": "I will send it by Friday",
        "reason": "On your Hiring goal",
        "fingerprint": "FINGERPRINT",
        "payload": {"secret": "PAYLOAD"},
        "note_key": "Pawn/Items/NOTEKEY.md",
        "status": "new",
        "lane": "inbox",
    }
    return itemdb.insert_item(nt.cfg.db_dsn, **{**base, **fields})


def _notify(nt: SimpleNamespace, **kwargs: Any) -> bool:
    return asyncio.run(
        notify_mod.notify(nt.cfg, **{"kind": "coworker_item", "text": "Hi", **kwargs})
    )


def _drop(nt: SimpleNamespace) -> dict[str, Any]:
    path = nt.sent[-1].split(f"(<{BASE}", 1)[1].split(">", 1)[0]
    return {"path": path, "password": None}


def test_item_message_has_a_drop_and_the_portal(nt: SimpleNamespace) -> None:
    item = _item(nt)
    assert _notify(nt, link=item["note_key"], item_id=item["id"])
    text = nt.sent[0]
    assert text.startswith(f"Hi\n[Read (30 days)](<{BASE}/s#")
    assert f"[Open in Pawn](<{BASE}/portal/#/inbox?item={item['id']}>)" in text
    assert "obsidian" not in text

    page = _open(nt, _drop(nt))
    assert page.status_code == 200
    for shown in ("Send the offer to Marta", "Agreed at the end", "by Friday", "Hiring", "Kickoff"):
        assert shown in page.text
    for hidden in ("PAYLOAD", "FINGERPRINT", "NOTEKEY", "Private/", "People/", item["id"]):
        assert hidden not in page.text

    (share,) = shares.list_shares(nt.cfg)
    assert share["options"] == {"origin": "notify"} and not share["has_password"]
    assert share["expires_at"][:10] == (shares._now() + shares.parse_ttl("30d")).isoformat()[:10]


def test_ntfy_never_gets_the_drop(nt: SimpleNamespace) -> None:
    item = _item(nt)
    _notify(nt, item_id=item["id"])
    ((text, link),) = nt.ntfy
    assert link == f"{BASE}/portal/#/inbox?item={item['id']}"
    assert "/s#" not in text + link


def test_note_message_opens_the_note(nt: SimpleNamespace) -> None:
    _notify(nt, kind="coworker_briefing", link="Pawn/Notes/plan.md")
    assert "/portal/#/file?key=Pawn%2FNotes%2Fplan.md>" in nt.sent[0]
    page = _open(nt, _drop(nt))
    assert "Plan" in page.text and "FRONTMATTER" not in page.text


def test_pulse_keeps_its_page(nt: SimpleNamespace) -> None:
    item = _item(nt, source_kind="pulse", source_ref="p1", reason="Pulse on https://x.test/?k=PRIV")
    _notify(nt, kind="pulse", link="https://x.test/list", item_id=item["id"])
    assert "[Page](<https://x.test/list>)" in nt.sent[0]
    assert "PRIV" not in _open(nt, _drop(nt)).text


@pytest.mark.parametrize("kind", ["call", "reminder"])
def test_short_lived_messages_get_only_the_portal(nt: SimpleNamespace, kind: str) -> None:
    _notify(nt, kind=kind, link="Pawn/Notes/plan.md")
    assert "Open in Pawn" in nt.sent[0] and "/s#" not in nt.sent[0]
    assert shares.list_shares(nt.cfg) == []


@pytest.mark.parametrize("why", ["off", "sharing off", "credential", "missing"])
def test_without_a_drop_the_portal_link_remains(nt: SimpleNamespace, why: str) -> None:
    item = _item(nt, context="password: hunter2hunter2" if why == "credential" else "ok")
    if why == "off":
        nt.cfg.sharing.notify_drops = False
    if why == "sharing off":
        nt.cfg.sharing.enabled = False
    item_id = "gone" if why == "missing" else item["id"]
    assert _notify(nt, item_id=item_id)
    assert nt.sent[0] == f"Hi\n[Open in Pawn](<{BASE}/portal/#/inbox?item={item_id}>)"


def test_no_public_address_means_no_link(nt: SimpleNamespace) -> None:
    nt.cfg.sharing.public_url = ""
    _notify(nt, link="Pawn/Notes/plan.md", item_id=_item(nt)["id"])
    assert nt.sent == ["Hi"] and nt.ntfy == [("Hi", "")]


def test_undelivered_drop_is_revoked(nt: SimpleNamespace) -> None:
    nt.receipt = "Error: queue down"
    _notify(nt, item_id=_item(nt)["id"])
    (share,) = shares.list_shares(nt.cfg)
    assert share["state"] == "revoked"


def test_lifetime_respects_the_maximum(nt: SimpleNamespace) -> None:
    nt.cfg.sharing.max_ttl = "24h"
    _notify(nt, item_id=_item(nt)["id"])
    assert "Read (24 hours)" in nt.sent[0]


def test_filing_keeps_the_drop_and_deleting_ends_it(nt: SimpleNamespace, monkeypatch: Any) -> None:
    item = _item(nt, source_kind="session", source_ref="s1")
    _notify(nt, item_id=item["id"])
    itemdb.update_item(nt.cfg.db_dsn, item["id"], status="filed")
    assert _open(nt, _drop(nt)).status_code == 200
    itemdb.update_item(nt.cfg.db_dsn, item["id"], status="dismissed")
    assert _open(nt, _drop(nt)).status_code == 410

    other = _item(nt, source_kind="session", source_ref="s2", fingerprint="f2")
    _notify(nt, item_id=other["id"])
    monkeypatch.setattr("pawn_agent.core.session_lifecycle.trashed_ids", lambda _dsn: {"s2"})
    assert _open(nt, _drop(nt)).status_code == 410


def test_vault_result_uses_the_same_links(nt: SimpleNamespace) -> None:
    asyncio.run(
        vault_tasks._notify_matrix(
            nt.cfg, task_id="t1", task_key="Pawn/Notes/plan.md", title="Plan it"
        )
    )
    assert "Plan it\nTask: t1\n[Read (30 days)](<" in nt.sent[0]
    assert "/portal/#/file?key=" in nt.sent[0]


def test_matrix_html_keeps_the_whole_token() -> None:
    from pawn_server.core.matrix_bot import build_text_content

    links = notify_links.Links(drop=f"{BASE}/s#_a_b__c_", lifetime="30 days", portal=BASE)
    html = build_text_content(f"Hi\n{links.markdown()}")["formatted_body"]
    assert f'<a href="{BASE}/s#_a_b__c_">Read (30 days)</a>' in html


def test_item_route_finds_closed_items(nt: SimpleNamespace) -> None:
    item = _item(nt, status="filed")
    for ref in (item["id"], item["short_id"]):
        resp = nt.client.get(f"/v1/items/{ref}", headers=AUTH)
        assert resp.status_code == 200 and resp.json()["id"] == item["id"]
    assert nt.client.get("/v1/items/nope", headers=AUTH).status_code == 404
    assert nt.client.get(f"/v1/items/{item['id']}").status_code == 401


def test_row_stores_no_token(nt: SimpleNamespace) -> None:
    _notify(nt, item_id=_item(nt)["id"])
    token = _drop(nt)["path"].split("#", 1)[1]
    with _get_session(nt.cfg.db_dsn) as db:
        row = db.scalars(sa.select(shares.PortalShare)).one()
        assert token not in f"{row.token_hash} {row.snapshot} {row.options}"
