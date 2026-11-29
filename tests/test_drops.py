"""Quick drops: note + timeline row written by ``ingest_drop``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from pawn_agent.tools import drops_impl
from pawn_agent.utils.config import CoworkerConfig
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore, parse_frontmatter
from pawn_server.core.portal_models import PORTAL_TABLES, PortalDrop
from tests.test_vault_store import FakeS3Client

NOW = datetime(2026, 11, 29, 9, 30, 15, tzinfo=timezone.utc)


@pytest.fixture
def env(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'drops.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg = SimpleNamespace(
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        coworker=CoworkerConfig(),
    )
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    return SimpleNamespace(cfg=cfg, store=store)


def _rows(env: SimpleNamespace) -> list[PortalDrop]:
    from pawn_core.database import _get_session

    with _get_session(env.cfg.db_dsn) as db:
        rows = db.query(PortalDrop).all()
        db.expunge_all()
        return rows


def test_ingest_writes_note_and_row(env: SimpleNamespace) -> None:
    out = drops_impl.ingest_drop(
        env.cfg,
        "Call Anna about the quote",
        source="voice",
        device="desk",
        store=env.store,
        now=NOW,
    )
    assert out["duplicate"] is False
    assert out["note_key"] == "Pawn/Drops/2026-11-29/093015 Call Anna about the quote.md"
    meta, body = parse_frontmatter(env.store.read(out["note_key"]))
    assert meta["pawn"] == "drop"
    assert meta["source"] == "voice"
    assert meta["device"] == "desk"
    assert body.strip() == "Call Anna about the quote"
    (row,) = _rows(env)
    assert row.id == out["id"]
    assert row.status == "raw"
    assert row.extract is False


def test_task_prefix_sets_extract_and_is_stripped(env: SimpleNamespace) -> None:
    out = drops_impl.ingest_drop(env.cfg, "!task send invoice", store=env.store, now=NOW)
    _, body = parse_frontmatter(env.store.read(out["note_key"]))
    assert body.strip() == "send invoice"
    assert _rows(env)[0].extract is True


def test_duplicate_inside_window_is_not_written_twice(env: SimpleNamespace) -> None:
    first = drops_impl.ingest_drop(env.cfg, "same thought", store=env.store, now=NOW)
    again = drops_impl.ingest_drop(
        env.cfg, "same   thought", store=env.store, now=NOW + timedelta(seconds=30)
    )
    assert again["duplicate"] is True and again["id"] == first["id"]
    later = drops_impl.ingest_drop(
        env.cfg, "same thought", store=env.store, now=NOW + timedelta(minutes=10)
    )
    assert later["duplicate"] is False
    assert len(_rows(env)) == 2


def test_empty_text_and_unknown_source(env: SimpleNamespace) -> None:
    with pytest.raises(ValueError):
        drops_impl.ingest_drop(env.cfg, "  !task  ", store=env.store, now=NOW)
    out = drops_impl.ingest_drop(env.cfg, "x", source="bogus", store=env.store, now=NOW)
    assert _rows(env)[0].source == "portal"
    assert out["note_key"].startswith("Pawn/Drops/2026-11-29/")


def test_drop_slash_command(env: SimpleNamespace) -> None:
    import asyncio

    from pawn_agent.core.coworker import slash

    assert slash.classify_chat_text("/drop").kind == "usage"
    assert slash.classify_chat_text("/note hi").command == "drop"
    res = asyncio.run(slash.resolve_chat_message(env.cfg, "/drop buy milk", store=env.store))
    assert res.mode == "reply" and res.text.startswith("Dropped Pawn/Drops/")
    again = asyncio.run(slash.resolve_chat_message(env.cfg, "/note buy milk", store=env.store))
    assert again.text.startswith("Already dropped")
