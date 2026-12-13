"""Retranscribe must not wipe ASR state when transcription fails."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from pawn_diarize.core import reprocess


def test_retranscribe_leaves_db_intact_when_asr_fails(monkeypatch) -> None:
    wiped = {"called": False}

    monkeypatch.setattr(
        reprocess,
        "prepare_session_audio",
        lambda session_id, db_dsn, app_cfg: (["s3://b/a.flac"], object()),
    )

    class _FakeOrm:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, model, session_id):  # noqa: ANN001
            return SimpleNamespace(processing={"mode": "retranscribe"}, kind="ambient")

    monkeypatch.setattr(reprocess, "OrmSession", lambda engine: _FakeOrm())
    monkeypatch.setattr(
        reprocess,
        "wipe_session_asr_state",
        lambda engine, session_id: wiped.__setitem__("called", True) or (1, 0),
    )

    def _boom(*args: Any, **kwargs: Any) -> dict:
        raise RuntimeError("unsupported device cuda:1")

    monkeypatch.setattr(
        "pawn_diarize.core.combined.transcribe_with_diarization",
        _boom,
    )

    with pytest.raises(RuntimeError, match="unsupported device"):
        reprocess.retranscribe_session(
            "sess",
            "postgresql://x",
            SimpleNamespace(),
            resolve_audio=lambda paths, cfg: (["/tmp/a.flac"], [], {"/tmp/a.flac": paths[0]}),
            cleanup_temps=lambda temps: None,
        )

    assert wiped["called"] is False


def test_retranscribe_wipes_only_after_segments(monkeypatch) -> None:
    order: list[str] = []

    monkeypatch.setattr(
        reprocess,
        "prepare_session_audio",
        lambda session_id, db_dsn, app_cfg: (["s3://b/a.flac"], object()),
    )

    class _FakeOrm:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, model, session_id):  # noqa: ANN001
            return SimpleNamespace(processing=None, kind="manual")

    monkeypatch.setattr(reprocess, "OrmSession", lambda engine: _FakeOrm())

    def _wipe(engine, session_id):  # noqa: ANN001
        order.append("wipe")
        return (3, 1)

    monkeypatch.setattr(reprocess, "wipe_session_asr_state", _wipe)

    def _asr(*args: Any, **kwargs: Any) -> dict:
        order.append("asr")
        return {
            "segments": [{"speaker": "SPEAKER_00", "text": "hi", "start": 0.0, "end": 1.0}],
            "session_speaker_embeddings": {},
            "new_time_cursor": 1.0,
            "file_offsets": [],
            "text": "hi",
            "speakers": ["SPEAKER_00"],
            "num_speakers": 1,
            "word_timestamps": [],
            "diarization": {},
            "matched_speakers": {},
            "new_speakers": [],
        }

    monkeypatch.setattr(
        "pawn_diarize.core.combined.transcribe_with_diarization",
        _asr,
    )
    monkeypatch.setattr(
        "pawn_diarize.core.combined.format_transcript_with_speakers",
        lambda result, include_timestamps=True: "hi",
    )
    monkeypatch.setattr(
        "pawn_diarize.core.database.canonical_file_offsets",
        lambda offsets, path_map: [],
    )
    monkeypatch.setattr(
        "pawn_diarize.core.database.save_session_state",
        lambda *a, **k: order.append("save_state"),
    )
    recorded = datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "pawn_diarize.core.database.session_recording_dates",
        lambda session_id, engine: order.append("dates") or ({"s3://b/a.flac": recorded}, recorded),
    )
    saved_kwargs: dict = {}

    def _save_segs(*a: Any, **k: Any) -> None:
        order.append("save_segs")
        saved_kwargs.update(k)

    monkeypatch.setattr(
        "pawn_diarize.core.database.save_transcription_segments",
        _save_segs,
    )
    monkeypatch.setattr(
        "pawn_diarize.core.s3.to_canonical_paths",
        lambda resolved, path_map: ["s3://b/a.flac"],
    )

    reprocess.retranscribe_session(
        "sess",
        "postgresql://x",
        SimpleNamespace(speakers=SimpleNamespace(identify_margin=0.05), models=SimpleNamespace()),
        resolve_audio=lambda paths, cfg: (["/tmp/a.flac"], [], {"/tmp/a.flac": paths[0]}),
        cleanup_temps=lambda temps: None,
    )

    assert order[:3] == ["asr", "dates", "wipe"]
    assert "save_segs" in order
    # The recording date survives the wipe.
    assert saved_kwargs["created_at_by_file"] == {"s3://b/a.flac": recorded}
    assert saved_kwargs["default_created_at"] == recorded


def test_save_segments_keeps_given_dates(monkeypatch) -> None:
    from contextlib import contextmanager

    from pawn_diarize.core import database

    merged: list = []

    class _Db:
        def merge(self, row):  # noqa: ANN001
            merged.append(row)

    @contextmanager
    def _session(engine):  # noqa: ANN001
        yield _Db()

    monkeypatch.setattr(database, "get_session", _session)
    old_a = datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc)
    old_b = datetime(2026, 3, 4, 9, 45, tzinfo=timezone.utc)
    segs = [
        {"source_file": "s3://b/a.flac", "text": "a", "start": 0.0, "end": 1.0},
        {"source_file": "s3://b/b.flac", "text": "b", "start": 1.0, "end": 2.0},
        {"source_file": "s3://b/new.flac", "text": "c", "start": 2.0, "end": 3.0},
    ]
    database.save_transcription_segments(
        segs,
        "sess",
        object(),
        created_at_by_file={"s3://b/a.flac": old_a, "s3://b/b.flac": old_b},
        default_created_at=old_a,
    )
    assert [r.created_at for r in merged] == [old_a, old_b, old_a]

    merged.clear()
    database.save_transcription_segments(segs[:1], "sess", object())
    assert merged[0].created_at > old_b  # fresh ingest: now


def test_vault_note_dates_by_first_segment(monkeypatch) -> None:
    from contextlib import contextmanager

    from pawn_diarize.core import vault_transcript

    first = datetime(2026, 3, 4, 9, 30)  # naive, as stored

    class _Result:
        def scalar(self):
            return first

    class _Db:
        def execute(self, stmt):  # noqa: ANN001
            return _Result()

        def get(self, model, key):  # noqa: ANN001
            # A rediarize just bumped updated_at; it must not win.
            return SimpleNamespace(updated_at=datetime(2026, 12, 13, 10, 0))

    @contextmanager
    def _session(engine):  # noqa: ANN001
        yield _Db()

    monkeypatch.setattr(vault_transcript, "get_session", _session)
    when = vault_transcript._session_when("sess", object())
    assert when == first.replace(tzinfo=timezone.utc)
