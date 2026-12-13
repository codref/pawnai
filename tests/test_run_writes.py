"""Vault write journal (``agent_run_writes``) and a chat's Resources."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core import run_writes
from pawn_agent.utils.db import AgentRun, AgentRunWrite
from pawn_core import vault as vault_mod
from pawn_core.database import Base
from pawn_core.vault import VaultStore
from pawn_server.core.chat_resources import chat_resources, resource_count
from pawn_server.core.portal_models import PORTAL_TABLES, PortalChat, PortalMessage
from tests.test_vault_store import FakeS3Client


@pytest.fixture
def dsn(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'w.db'}"
    engine = sa.create_engine(url)
    Base.metadata.create_all(
        engine, tables=[AgentRun.__table__, AgentRunWrite.__table__, *PORTAL_TABLES]
    )
    engine.dispose()
    return url


@pytest.fixture
def journal(dsn: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(run_writes, "_state", run_writes._State())
    monkeypatch.delenv("PAWN_PARENT_RUN_ID", raising=False)
    run_writes.install(SimpleNamespace(db_dsn=dsn))
    yield dsn
    vault_mod.remove_write_listener(run_writes._on_write)


def _store() -> VaultStore:
    return VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())


def _rows(dsn: str) -> list[tuple[str, str, str, Any]]:
    engine = sa.create_engine(dsn)
    with engine.connect() as c:
        out = c.execute(
            sa.text("select run_id, op, key, dst_key from agent_run_writes order by created_at, id")
        ).all()
    engine.dispose()
    return [tuple(r) for r in out]


def test_no_scope_records_nothing(journal: str) -> None:
    _store().write("Pawn/A.md", "a")
    assert _rows(journal) == []


def test_scope_records_writes_moves_deletes(journal: str) -> None:
    store = _store()
    with run_writes.run_writes_scope("run-1", "chat:1"):
        store.write("Pawn/A.md", "a")
        store.append("Pawn/A.md", "more")
        store.move("Pawn/A.md", "Pawn/B.md")
        store.write("Pawn/C.md", "c")
        store.delete("Pawn/C.md")
    rows = _rows(journal)
    # move is one row (its inner write + delete are not journaled)
    assert [(op, key, dst) for _r, op, key, dst in rows] == [
        ("write", "Pawn/A.md", None),
        ("write", "Pawn/A.md", None),
        ("move", "Pawn/A.md", "Pawn/B.md"),
        ("write", "Pawn/C.md", None),
        ("delete", "Pawn/C.md", None),
    ]
    assert run_writes.keys_for_run(journal, "run-1") == ["Pawn/B.md"]


def test_scope_crosses_to_thread(journal: str) -> None:
    store = _store()

    async def turn() -> None:
        with run_writes.run_writes_scope("run-2", "chat:2"):
            await asyncio.to_thread(store.write, "Pawn/T.md", "t")

    asyncio.run(turn())
    assert run_writes.keys_for_run(journal, "run-2") == ["Pawn/T.md"]


def test_env_fallback_only_when_enabled(journal: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAWN_PARENT_RUN_ID", "run-env")
    _store().write("Pawn/E.md", "e")
    assert _rows(journal) == []  # server process: env is ignored
    run_writes.install(SimpleNamespace(db_dsn=journal), env_fallback=True)
    _store().write("Pawn/E.md", "e")
    assert run_writes.keys_for_run(journal, "run-env") == ["Pawn/E.md"]


def test_listener_error_never_fails_write(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any) -> None:
        raise RuntimeError("x")

    vault_mod.add_write_listener(boom)
    try:
        assert _store().write("Pawn/X.md", "x").key == "Pawn/X.md"
    finally:
        vault_mod.remove_write_listener(boom)


def test_fold_follows_moves_and_marks_deletes() -> None:
    t = datetime(2026, 12, 1)
    rows = [
        {"op": "write", "key": "Pawn/A.md", "run_id": "r1", "created_at": t},
        {"op": "move", "key": "Pawn/A.md", "dst_key": "Pawn/Z.md", "run_id": "r2", "created_at": t},
        {"op": "write", "key": "Pawn/D.md", "run_id": "r1", "created_at": t},
        {"op": "delete", "key": "Pawn/D.md", "run_id": "r3", "created_at": t},
    ]
    out = run_writes.fold_writes(rows)
    assert set(out) == {"Pawn/Z.md", "Pawn/D.md"}
    assert out["Pawn/Z.md"]["run_ids"] == ["r1", "r2"]
    assert out["Pawn/D.md"]["deleted"] is True


def test_chat_resources_merge_journal_and_legacy(journal: str) -> None:
    t0 = datetime(2026, 12, 1, 10)
    engine = sa.create_engine(journal)
    from sqlalchemy.orm import Session

    with Session(engine) as db:
        chat = PortalChat(id="c1", conversation_key="chat:c1", title="t")
        db.add(chat)
        db.add_all(
            [
                PortalMessage(
                    id="m1",
                    chat_id="c1",
                    seq=1,
                    role="assistant",
                    content="old",
                    context={"written_files": ["Pawn/Old.md"]},
                    run_id="r-old",
                    created_at=t0,
                ),
                PortalMessage(
                    id="m2",
                    chat_id="c1",
                    seq=2,
                    role="assistant",
                    content="new",
                    context={},
                    run_id="r-new",
                    created_at=t0 + timedelta(hours=1),
                ),
            ]
        )
        db.commit()
        for op, key, at in [
            ("write", "People/Ann.md", t0 + timedelta(hours=1)),
            ("write", "Pawn/Gone.md", t0 + timedelta(hours=1)),
            ("delete", "Pawn/Gone.md", t0 + timedelta(hours=2)),
        ]:
            db.add(
                AgentRunWrite(
                    id=f"{op}-{key}",
                    run_id="r-new",
                    conversation=None,  # subprocess could not resolve it: run id still joins
                    key=key,
                    op=op,
                    created_at=at,
                )
            )
        db.commit()

        rows = chat_resources(db, journal, db.get(PortalChat, "c1"))
        by_key = {r["key"]: r for r in rows}
        assert set(by_key) == {"Pawn/Old.md", "People/Ann.md", "Pawn/Gone.md"}
        assert by_key["People/Ann.md"]["message_id"] == "m2"
        assert by_key["People/Ann.md"]["title"] == "Ann"
        assert by_key["Pawn/Old.md"]["message_id"] == "m1"
        assert by_key["Pawn/Gone.md"]["deleted"] is True
        assert rows[0]["key"] == "Pawn/Gone.md"  # newest first
        assert resource_count(db, journal, db.get(PortalChat, "c1")) == 2
    engine.dispose()
