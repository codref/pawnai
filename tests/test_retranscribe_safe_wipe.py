"""Retranscribe must not wipe ASR state when transcription fails."""

from __future__ import annotations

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
    monkeypatch.setattr(
        "pawn_diarize.core.database.save_transcription_segments",
        lambda *a, **k: order.append("save_segs"),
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

    assert order[:2] == ["asr", "wipe"]
    assert "save_segs" in order
