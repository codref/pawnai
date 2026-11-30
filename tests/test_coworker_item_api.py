"""Coworker item list filters, check/done/delete actions, and bulk delete."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from pawn_agent.core.coworker import actions
from pawn_agent.core.coworker import db as itemdb


def _cfg(dsn: str = "postgresql://unused") -> Any:
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        tasknotes=SimpleNamespace(
            external_tasks_dir="TaskNotes/Tasks",
            tasks_dir="",
            views_dir="",
            projects_dir="",
            proposals_dir="",
            ident_tag="task",
            week_starts_on=1,
            me=[],
            display_name="",
            timezone="",
        ),
        coworker=SimpleNamespace(items_dir="Pawn/Items", threads_dir="Pawn/Threads", me=[]),
        agent_scheduler=SimpleNamespace(default_timezone="UTC"),
    )


def test_list_items_filters_and_count(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "id": "1",
            "short_id": "aaa",
            "kind": "decision",
            "text": "Ship",
            "thread": "X",
            "status": "new",
        },
        {
            "id": "2",
            "short_id": "bbb",
            "kind": "commitment",
            "text": "Call John",
            "thread": "Y",
            "status": "notified",
        },
    ]
    captured: dict[str, Any] = {}

    def _list(dsn, **kwargs):  # noqa: ARG001
        captured.update(kwargs)
        return rows[: kwargs.get("limit", 100)]

    def _count(dsn, **kwargs):  # noqa: ARG001
        return 2

    monkeypatch.setattr(itemdb, "list_items", _list)
    monkeypatch.setattr(itemdb, "count_items", _count)

    listed = itemdb.list_items(
        "dsn",
        statuses=list(itemdb.OPEN_STATUSES),
        kind="decision",
        q="Ship",
        limit=50,
        offset=0,
    )
    assert listed == rows
    assert captured["kind"] == "decision"
    assert captured["q"] == "Ship"
    assert itemdb.count_items("dsn", statuses=list(itemdb.OPEN_STATUSES)) == 2


def _check_item(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, dict[str, Any]]:
    store = MagicMock()
    store.read.side_effect = Exception("missing")
    item = {
        "id": "uuid-1",
        "short_id": "abcd1234",
        "kind": "commitment",
        "text": "Involve John Martinez",
        "thread": "Project",
        "fingerprint": "fp1",
        "payload": {"start_sec": 12.0},
        "note_key": "Pawn/Items/x.md",
        "quote": "",
        "reason": "",
        "interrupt": False,
    }
    updated: dict[str, Any] = {}

    def _update(dsn, iid, **fields):  # noqa: ANN001,ARG001
        updated.update(fields)
        return {**item, **fields}

    monkeypatch.setattr(itemdb, "get_item", lambda dsn, iid: item)
    monkeypatch.setattr(itemdb, "update_item", _update)
    return store, updated


def test_todo_is_now_a_check_on_the_next_working_day(monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.core.coworker import checks

    cfg = _cfg()
    store, updated = _check_item(monkeypatch)
    monkeypatch.setattr(checks, "today_local", lambda _c: "2026-12-04")  # a Friday

    receipt = asyncio.run(actions.apply_action(cfg, "abcd1234", "todo", "Hiring", store=store))

    assert receipt == "Check abcd1234 on 2026-12-07."
    assert updated["status"] == "planned"
    assert updated["payload"] == {"start_sec": 12.0, "check_day": "2026-12-07"}
    # No TaskNotes note any more: only the item note is rewritten.
    assert [c.args[0] for c in store.write.call_args_list] == ["Pawn/Items/x.md"]


def test_check_with_date_then_done(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    store, updated = _check_item(monkeypatch)

    receipt = asyncio.run(actions.apply_action(cfg, "abcd1234", "check", "2026-12-10", store=store))
    assert receipt == "Check abcd1234 on 2026-12-10."
    assert updated["payload"]["check_day"] == "2026-12-10"

    receipt = asyncio.run(actions.apply_action(cfg, "abcd1234", "done", store=store))
    assert receipt == "Done abcd1234."
    assert updated["status"] == "done"
    assert "done_at" in updated["payload"]


def test_apply_delete_suppresses_and_removes_note(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    store = MagicMock()
    item = {
        "id": "uuid-1",
        "short_id": "abcd1234",
        "kind": "decision",
        "text": "Noise",
        "thread": "",
        "fingerprint": "fp-noise",
        "payload": {},
        "note_key": "Pawn/Items/noise.md",
        "quote": "",
        "reason": "",
        "interrupt": False,
    }
    suppressed: list[str] = []
    monkeypatch.setattr(itemdb, "get_item", lambda dsn, iid: item)
    monkeypatch.setattr(
        itemdb,
        "update_item",
        lambda dsn, iid, **fields: {**item, **fields},
    )
    monkeypatch.setattr(itemdb, "add_suppression", lambda dsn, fp: suppressed.append(fp))

    receipt = asyncio.run(actions.apply_action(cfg, "abcd1234", "delete", store=store))
    assert "Deleted" in receipt
    assert suppressed == ["fp-noise"]
    store.delete.assert_called_once_with("Pawn/Items/noise.md")


def test_bulk_delete_all_open(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(itemdb, "list_item_ids", lambda dsn, **kwargs: ["id1", "id2"])
    called: list[str] = []

    def _blocking(cfg, target_ids, store=None, surface="inbox"):  # noqa: ANN001,ARG001
        assert surface == "bulk"
        for item_id in target_ids:
            called.append(f"delete:{item_id}")
        return [f"Deleted {item_id}." for item_id in target_ids]

    monkeypatch.setattr(actions, "_delete_items_blocking", _blocking)
    result = asyncio.run(actions.delete_items(cfg, all_open=True))
    assert result["deleted"] == 2
    assert called == ["delete:id1", "delete:id2"]
