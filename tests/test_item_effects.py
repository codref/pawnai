"""Triage outbox: deferred effects, collapse, batch embeddings, retries, bulk,
``coworker.item_notes`` and the vault watcher's changed-notes scan."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.core.coworker import actions
from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker import effects
from pawn_agent.core.emergence import labels
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerItemEffect,
    CoworkerSuppression,
    EmLabel,
    _get_session,
)
from pawn_core.database import Base
from pawn_core.vault import VaultStat
from pawn_server.core import vault_watcher

TABLES = [t.__table__ for t in (CoworkerItem, CoworkerItemEffect, CoworkerSuppression, EmLabel)]


class MemStore:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.writes: list[str] = []
        self.fail = False

    def read(self, key: str) -> str:
        if key not in self.files:
            raise KeyError(key)
        return self.files[key]

    def write(self, key: str, text: str) -> None:
        if self.fail:
            raise OSError("s3 down")
        self.writes.append(key)
        self.files[key] = text

    def delete(self, key: str) -> None:
        self.files.pop(key, None)


def _cfg(tmp_path: Path, *, item_notes: str = "all", emergence: bool = False) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'fx.db'}"
    Base.metadata.create_all(sa.create_engine(dsn), tables=TABLES)
    return SimpleNamespace(
        db_dsn=dsn,
        vault=SimpleNamespace(agent_root="Pawn"),
        coworker=SimpleNamespace(
            enabled=True,
            items_dir="Pawn/Items",
            threads_dir="Pawn/Threads",
            me=[],
            item_notes=item_notes,
        ),
        emergence=SimpleNamespace(enabled=emergence),
    )


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    return _cfg(tmp_path)


@pytest.fixture
def deferred(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the serve worker runs in this process."""
    monkeypatch.setitem(effects._state, "active", True)


def _item(cfg: Any, text: str = "Ship v2", status: str = "new") -> dict[str, Any]:
    return itemdb.insert_item(
        cfg.db_dsn,
        source_kind="session",
        source_ref="s1",
        kind="decision",
        text=text,
        fingerprint=f"fp-{text}",
        status=status,
        note_key=f"Pawn/Items/{text}.md",
    )


def _queued(cfg: Any) -> list[CoworkerItemEffect]:
    with _get_session(cfg.db_dsn) as db:
        rows = db.scalars(sa.select(CoworkerItemEffect).order_by(CoworkerItemEffect.id)).all()
        for r in rows:
            db.expunge(r)
        return list(rows)


def test_deferred_action_returns_before_the_note(cfg: Any, deferred: None) -> None:
    store = MemStore()
    it = _item(cfg)

    receipt = asyncio.run(actions.apply_action(cfg, it["id"], "file", store=store))

    assert receipt.startswith("Filed")
    assert itemdb.get_item(cfg.db_dsn, it["id"])["status"] == "filed"
    assert store.writes == []  # nothing touched S3 in the request
    assert [q.effect for q in _queued(cfg)] == ["thread_append", "note"]

    assert effects.drain(cfg, store=store) == 2
    assert "status: filed" in store.files[it["note_key"]]
    assert "Ship v2" in store.files["Pawn/Threads/inbox.md"]
    assert all(q.done_at is not None for q in _queued(cfg))
    assert effects.drain(cfg, store=store) == 0


def test_note_effects_collapse_per_item(cfg: Any, deferred: None) -> None:
    store = MemStore()
    it = _item(cfg)
    asyncio.run(actions.apply_action(cfg, it["id"], "mute", store=store))
    asyncio.run(actions.apply_action(cfg, it["id"], "unmute", store=store))
    asyncio.run(actions.apply_action(cfg, it["id"], "mute", store=store))

    effects.drain(cfg, store=store)

    assert store.writes == [it["note_key"]]  # one write, the latest state
    assert "status: muted" in store.files[it["note_key"]]


def test_failed_effect_is_retried_later(cfg: Any, deferred: None) -> None:
    store = MemStore()
    store.fail = True
    it = _item(cfg)
    asyncio.run(actions.apply_action(cfg, it["id"], "mute", store=store))

    effects.drain(cfg, store=store)
    (row,) = _queued(cfg)
    assert row.done_at is None and row.attempts == 1 and "s3 down" in (row.last_error or "")
    # Backed off: not due yet.
    assert effects.drain(cfg, store=store) == 0
    assert effects.backlog(cfg.db_dsn) == 1


def test_inline_without_worker(cfg: Any) -> None:
    store = MemStore()
    it = _item(cfg)
    asyncio.run(actions.apply_action(cfg, it["id"], "mute", store=store))
    assert "status: muted" in store.files[it["note_key"]]
    assert _queued(cfg) == []


def test_bulk_is_one_update_and_batches_embeddings(
    tmp_path: Path, deferred: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path, emergence=True)
    store = MemStore()
    a, b, c = _item(cfg, "a"), _item(cfg, "b"), _item(cfg, "c")
    calls: list[list[str]] = []

    def fake_embed(_cfg: Any, texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        return [[0.1] * 1024 for _ in texts]

    monkeypatch.setattr(labels, "embed_many", fake_embed)

    res = asyncio.run(
        actions.apply_bulk(cfg, [a["id"], b["short_id"], "missing", c["id"]], "mute", store=store)
    )

    assert res["count"] == 4
    assert res["receipts"][2] == "No item missing."
    assert {itemdb.get_item(cfg.db_dsn, i["id"])["status"] for i in (a, b, c)} == {"muted"}
    assert calls == []  # no embedding during the request
    with _get_session(cfg.db_dsn) as db:
        verdicts = db.scalars(sa.select(EmLabel.verdict)).all()
    assert sorted(verdicts) == ["background"] * 3

    effects.drain(cfg, store=store)
    assert len(calls) == 1 and len(calls[0]) == 3  # one batch
    with _get_session(cfg.db_dsn) as db:
        assert db.scalar(sa.select(sa.func.count()).where(EmLabel.embedding.is_(None))) == 0


def test_bulk_ignore_suppresses_every_fingerprint(cfg: Any) -> None:
    store = MemStore()
    a, b = _item(cfg, "a"), _item(cfg, "b")
    asyncio.run(actions.apply_bulk(cfg, [a["id"], b["id"]], "ignore", store=store))
    assert itemdb.suppressed_fingerprints(cfg.db_dsn) == {"fp-a", "fp-b"}


def test_item_notes_open_prunes_and_restores(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, item_notes="open")
    store = MemStore()
    it = _item(cfg)
    store.files[it["note_key"]] = "old"

    asyncio.run(actions.apply_action(cfg, it["id"], "mute", store=store))
    row = itemdb.get_item(cfg.db_dsn, it["id"])
    assert it["note_key"] not in store.files
    assert row["note_key"] is None and row["payload"]["note_pruned"] is True

    asyncio.run(actions.apply_action(cfg, it["id"], "unmute", store=store))
    row = itemdb.get_item(cfg.db_dsn, it["id"])
    assert row["note_key"] and row["note_key"].startswith("Pawn/Items/")
    assert "status: new" in store.files[row["note_key"]]
    assert "note_pruned" not in row["payload"]


def test_reconcile_queues_closed_notes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, item_notes="open")
    _item(cfg, "open")
    closed = _item(cfg, "closed", status="filed")
    assert effects.queue_note_reconcile(cfg) == 1
    assert [(q.effect, q.item_id) for q in _queued(cfg)] == [("note", closed["id"])]

    cfg.coworker.item_notes = "all"
    assert effects.queue_note_reconcile(cfg) == 0


def test_keeps_note_modes(tmp_path: Path) -> None:
    for mode, new, filed in (("all", True, True), ("open", True, False), ("none", False, False)):
        cfg = _cfg(tmp_path, item_notes=mode)
        assert effects.keeps_note(cfg, "new") is new
        assert effects.keeps_note(cfg, "filed") is filed


class MetaStore:
    def __init__(self, etags: dict[str, str]) -> None:
        self.etags = etags

    def list_meta(self, prefix: str, *, suffix: str = "") -> list[VaultStat]:
        return [VaultStat(key=k, etag=e, size=1) for k, e in sorted(self.etags.items())]


def test_watcher_reads_only_changed_open_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault_watcher, "_item_etags", {})
    store = MetaStore({"Pawn/Items/a.md": "1", "Pawn/Items/b.md": "1", "Pawn/Items/x.md": "1"})
    open_keys = {"Pawn/Items/a.md", "Pawn/Items/b.md"}  # x.md belongs to a closed item

    assert vault_watcher._changed_item_notes(store, "Pawn/Items", open_keys) == [
        "Pawn/Items/a.md",
        "Pawn/Items/b.md",
    ]
    assert vault_watcher._changed_item_notes(store, "Pawn/Items", open_keys) == []
    store.etags["Pawn/Items/b.md"] = "2"
    assert vault_watcher._changed_item_notes(store, "Pawn/Items", open_keys) == ["Pawn/Items/b.md"]
    del store.etags["Pawn/Items/a.md"]
    vault_watcher._changed_item_notes(store, "Pawn/Items", open_keys)
    assert "Pawn/Items/a.md" not in vault_watcher._item_etags
