"""Session rename, trash (soft delete), restore and purge."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from pawn_agent.core import session_lifecycle as lc
from pawn_agent.utils.config import ApiSection
from pawn_agent.utils.db import (
    CoworkerItem,
    CoworkerItemEffect,
    CoworkerSourceMute,
    EmLink,
    EmObservation,
    EmSource,
    EmSubject,
    EmWindow,
    get_engine,
)
from pawn_core.config import SpeakersConfig, VaultConfig
from pawn_core.database import (
    GraphTriple,
    SessionAnalysis,
    SessionCapture,
    SessionMeta,
    SessionSpeakerMap,
    Speaker,
    TranscriptionSegment,
    VaultNote,
)
from pawn_diarize.core.database import SessionState
from pawn_server.core import api_server, sessions_api

AUTH = {"Authorization": "Bearer tok"}
DAY = datetime(2026, 11, 27, 10, 0, tzinfo=timezone.utc)


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # noqa: ANN001
    return "JSON"


def _cfg(tmp_path: Path, **sessions: Any) -> SimpleNamespace:
    return SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=0.05),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=f"sqlite:///{tmp_path / 'lifecycle.db'}",
        vault=VaultConfig(agent_root="Pawn", bucket=""),
        speakers=SpeakersConfig(),
        models=SimpleNamespace(embedding_model="test-embed", hf_token=None),
        s3=None,
        sessions=SimpleNamespace(trash_days=30, purge_interval_seconds=0, **sessions),
    )


def _prepare(cfg: SimpleNamespace) -> None:
    engine = get_engine(cfg.db_dsn)
    for model in (
        TranscriptionSegment,
        SessionAnalysis,
        SessionState,
        SessionCapture,
        GraphTriple,
        VaultNote,
        Speaker,
        SessionSpeakerMap,
        SessionMeta,
        CoworkerItem,
        CoworkerItemEffect,
        CoworkerSourceMute,
        EmSource,
        EmWindow,
        EmObservation,
        EmSubject,
        EmLink,
    ):
        model.__table__.create(engine, checkfirst=True)


def _segment(sid: str, index: int, *, audio: str, created: datetime = DAY) -> TranscriptionSegment:
    return TranscriptionSegment(
        id=f"{sid}-{index}",
        session_id=sid,
        audio_file=audio,
        original_speaker_label="Ada",
        start_time=float(index * 10),
        end_time=float(index * 10 + 5),
        text=f"line {index}",
        segment_index=index,
        created_at=created,
    )


def _seed(cfg: SimpleNamespace) -> None:
    with Session(get_engine(cfg.db_dsn)) as db:
        rows: list[Any] = [
            _segment("alpha", 0, audio="s3://audio/alpha-1.flac"),
            _segment("alpha", 1, audio="s3://audio/shared.flac"),
            _segment("beta", 0, audio="s3://audio/shared.flac"),
            SessionAnalysis(
                id="an-1",
                session_id="alpha",
                source="session:alpha",
                model="test",
                title="Weekly",
                summary="Roadmap",
                analyzed_at=DAY,
            ),
            SessionState(session_id="alpha", processed_files=["s3://audio/alpha-1.flac"]),
            VaultNote(session_id="alpha", key="Pawn/Transcripts/alpha.md", content_hash=""),
            CoworkerItem(
                id="item-1",
                short_id="i1",
                source_kind="session",
                source_ref="alpha",
                kind="todo",
                text="Send notes",
                fingerprint="fp-1",
                status="new",
                note_key="Pawn/Items/i1.md",
                created_at=DAY.replace(tzinfo=None),
            ),
            EmSource(id="src-1", kind="session", ref="alpha"),
        ]
        db.add_all(rows)
        db.commit()


class _FakeVault:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete(self, key: str) -> None:
        self.deleted.append(key)


class _FakeS3:
    bucket = "audio"

    def __init__(self) -> None:
        self.deleted: list[tuple[str, str]] = []

    def delete_object(self, key: str, bucket: str | None = None) -> None:
        self.deleted.append((bucket or self.bucket, key))


def _ids(cfg: SimpleNamespace) -> list[str]:
    return [row["session_id"] for row in sessions_api.list_sessions_page(cfg)["data"]]


def test_rename_and_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)

    out = lc.set_title(cfg.db_dsn, "alpha", "  Board   review ")
    assert out["title"] == "Board review"
    row = next(
        r for r in sessions_api.list_sessions_page(cfg)["data"] if r["session_id"] == "alpha"
    )
    assert row["title"] == "Board review"
    assert row["title_user"] is True
    # search matches the user title
    hits = sessions_api.list_sessions_page(cfg, q="board review")["data"]
    assert [r["session_id"] for r in hits] == ["alpha"]

    lc.set_title(cfg.db_dsn, "alpha", "")
    row = next(
        r for r in sessions_api.list_sessions_page(cfg)["data"] if r["session_id"] == "alpha"
    )
    assert row["title"] == "Weekly"
    assert row["title_user"] is False

    with pytest.raises(lc.SessionLifecycleError) as exc:
        lc.set_title(cfg.db_dsn, "nope", "x")
    assert exc.value.status_code == 404


def test_trash_hides_and_restore_unmutes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)

    out = lc.trash_session(cfg, "alpha")
    assert out["deleted_at"] and out["purge_after"]
    assert _ids(cfg) == ["beta"]
    trash = lc.list_trash(cfg)
    assert [r["session_id"] for r in trash] == ["alpha"]
    assert trash[0]["title"] == "Weekly"
    assert trash[0]["days_left"] == 30
    assert trash[0]["segments"] == 2
    with Session(get_engine(cfg.db_dsn)) as db:
        assert db.get(CoworkerSourceMute, ("session", "alpha")) is not None
        assert db.get(CoworkerItem, "item-1").status == "muted"

    # idempotent: trashing again keeps the first dates
    again = lc.trash_session(cfg, "alpha")
    assert again["deleted_at"] == out["deleted_at"]

    lc.restore_session(cfg, "alpha")
    assert set(_ids(cfg)) == {"alpha", "beta"}
    assert lc.list_trash(cfg) == []
    with Session(get_engine(cfg.db_dsn)) as db:
        assert db.get(CoworkerSourceMute, ("session", "alpha")) is None
        assert db.get(CoworkerItem, "item-1").status == "new"

    with pytest.raises(lc.SessionLifecycleError):
        lc.restore_session(cfg, "alpha")


def test_restore_keeps_a_mute_the_user_made(tmp_path: Path) -> None:
    from pawn_agent.core.coworker.mute import mute_source

    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)
    mute_source(cfg, "session", "alpha", store=_FakeVault())
    lc.trash_session(cfg, "alpha")
    lc.restore_session(cfg, "alpha")
    with Session(get_engine(cfg.db_dsn)) as db:
        assert db.get(CoworkerSourceMute, ("session", "alpha")) is not None


def test_purge_removes_rows_note_and_exclusive_audio(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)
    lc.set_title(cfg.db_dsn, "alpha", "Board review")
    vault, s3 = _FakeVault(), _FakeS3()

    report = lc.purge_session(cfg, "alpha", store=vault, audio_client=s3)

    assert report["deleted"]["segments"] == 2
    assert report["deleted"]["analyses"] == 1
    assert report["deleted"]["session_state"] == 1
    assert report["deleted"]["items"] == 1
    assert report["deleted"]["em_sources"] == 1
    assert sorted(vault.deleted) == ["Pawn/Items/i1.md", "Pawn/Transcripts/alpha.md"]
    # shared.flac is still used by beta: only alpha's own audio goes
    assert s3.deleted == [("audio", "alpha-1.flac")]
    with Session(get_engine(cfg.db_dsn)) as db:
        assert (
            db.scalars(
                select(TranscriptionSegment).where(TranscriptionSegment.session_id == "alpha")
            ).all()
            == []
        )
        assert db.get(VaultNote, "alpha") is None
        assert db.get(SessionMeta, "alpha") is None
        assert db.get(CoworkerItem, "item-1") is None
        assert db.get(EmSource, "src-1") is None
    assert _ids(cfg) == ["beta"]

    # idempotent
    again = lc.purge_session(cfg, "alpha", store=vault, audio_client=s3)
    assert not any(again["deleted"].values())


def test_purge_expired_respects_dates_and_new_audio(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)
    lc.trash_session(cfg, "alpha")
    lc.trash_session(cfg, "beta")
    purged: list[str] = []

    def fake_purge(_cfg: Any, sid: str) -> dict:
        purged.append(sid)
        return {}

    soon = lc._now() + timedelta(days=1)
    assert lc.purge_expired(cfg, now=soon, purge=fake_purge)["purged"] == []

    later = lc._now() + timedelta(days=31)
    # beta got a new chunk after it was trashed
    with Session(get_engine(cfg.db_dsn)) as db:
        db.add(
            _segment("beta", 5, audio="s3://audio/b2.flac", created=lc._now() + timedelta(hours=1))
        )
        db.commit()
    out = lc.purge_expired(cfg, now=later, purge=fake_purge)
    assert out["purged"] == ["alpha"] and purged == ["alpha"]
    assert out["restored"] == ["beta"]
    assert lc.trashed_ids(cfg.db_dsn) == {"alpha"}


def test_zero_trash_days_purges_next_pass(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.sessions.trash_days = 0
    _prepare(cfg)
    _seed(cfg)
    lc.trash_session(cfg, "beta")
    seen: list[str] = []
    lc.purge_expired(cfg, purge=lambda _c, sid: seen.append(sid) or {})
    assert seen == ["beta"]


def test_api_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path)
    _prepare(cfg)
    _seed(cfg)
    monkeypatch.setattr(lc, "_vault_store", lambda _cfg: _FakeVault())
    with TestClient(api_server.create_app(cfg)) as client:
        resp = client.patch("/v1/sessions/alpha", headers=AUTH, json={"title": "Renamed"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["title"] == "Renamed"
        assert (
            client.patch("/v1/sessions/zzz", headers=AUTH, json={"title": "x"}).status_code == 404
        )

        assert client.delete("/v1/sessions/alpha", headers=AUTH).status_code == 200
        listed = client.get("/v1/sessions", headers=AUTH).json()["data"]
        assert [r["session_id"] for r in listed] == ["beta"]
        trash = client.get("/v1/sessions/trash", headers=AUTH).json()
        assert trash["trash_days"] == 30
        assert [r["session_id"] for r in trash["data"]] == ["alpha"]
        assert trash["data"][0]["title"] == "Renamed"

        assert client.post("/v1/sessions/alpha/restore", headers=AUTH).status_code == 200
        bulk = client.post("/v1/sessions/trash", headers=AUTH, json={"session_ids": ["alpha", "x"]})
        assert bulk.json()["trashed"] == ["alpha"] and "x" in bulk.json()["errors"]

        bad = client.delete("/v1/sessions/alpha/purge?confirm=other", headers=AUTH)
        assert bad.status_code == 422
        ok = client.delete("/v1/sessions/alpha/purge?confirm=alpha", headers=AUTH)
        assert ok.status_code == 200, ok.text
        assert ok.json()["deleted"]["segments"] == 2

        assert client.post("/v1/sessions/trash/empty", headers=AUTH, json={}).status_code == 422
        client.delete("/v1/sessions/beta", headers=AUTH)
        emptied = client.post("/v1/sessions/trash/empty", headers=AUTH, json={"confirm": "empty"})
        assert emptied.json()["purged"] == ["beta"]
