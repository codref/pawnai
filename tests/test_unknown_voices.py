"""One question about a voice without a name, and what the answer does.

Runs on Postgres when ``EMERGENCE_TEST_DSN`` points at a migrated, empty
database (the gallery needs pgvector); grouping and wording run anywhere.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

from pawn_agent.core.coworker import admission
from pawn_core.config import SpeakersConfig
from pawn_server.core import unknown_voices as uv

DIM = 192
DSN = os.environ.get("EMERGENCE_TEST_DSN", "")
TITANET = "nvidia/speakerverification_en_titanet_large"
needs_db = pytest.mark.skipif(not DSN, reason="EMERGENCE_TEST_DSN not set")


def _voice(person: int, seed: int, noise: float = 0.3) -> np.ndarray:
    base = np.zeros(DIM, dtype=np.float32)
    base[person] = 1.0
    wobble = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    return uv._unit(base + noise * wobble / np.linalg.norm(wobble))


def test_groups_need_enough_sessions_and_talk() -> None:
    voices = [uv.Voice(f"s{i}", "SPEAKER_00", 200.0, _voice(0, i)) for i in range(4)]
    voices += [uv.Voice(f"s{i}", "SPEAKER_01", 900.0, _voice(1, 50 + i)) for i in range(2)]
    voices += [uv.Voice(f"s{i}", "SPEAKER_02", 25.0, _voice(2, 90 + i)) for i in range(4)]
    groups = uv.group_voices(voices)
    assert [sorted(v.key for v in g) for g in groups] == [
        [(f"s{i}", "SPEAKER_00") for i in range(4)]
    ]


def test_question_wording() -> None:
    assert uv._question(6, 3600, "Tom", 0.66, False) == (
        "This voice is in 6 sessions (60 min of talk), closest to Tom (0.66). Who is it?"
    )
    assert "Is it Tom?" in uv._question(17, 11760, "Tom", 0.95, True)
    assert "Tom" not in uv._question(6, 3600, "Tom", 0.27, False)


def test_question_waits_with_the_approvals() -> None:
    assert admission.route({"kind": uv.KIND, "source_kind": uv.SOURCE_KIND}) == admission.APPROVALS


# ── with a database ──────────────────────────────────────────────────────────


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from sqlalchemy import text

    from pawn_core.database import get_engine

    tables = (
        "coworker_items, transcription_segments, session_state, session_speaker_map, "
        "speaker_enrollments, speakers"
    )
    engine = get_engine(DSN)
    with engine.begin() as db:
        assert db.execute(text("select count(*) from session_analysis")).scalar() == 0
        db.execute(text(f"truncate {tables} cascade"))
    monkeypatch.setattr(uv, "_after_answer", lambda *_a: None)
    yield SimpleNamespace(
        db_dsn=DSN, speakers=SpeakersConfig(), coworker=SimpleNamespace(enabled=True), models=None
    )
    with engine.begin() as db:
        db.execute(text(f"truncate {tables} cascade"))


def _session(sid: str, voices: dict[str, np.ndarray], seconds: float = 300.0) -> None:
    from pawn_core.database import TranscriptionSegment, _get_session
    from pawn_diarize.core.database import SessionState

    with _get_session(DSN) as db:
        db.add(
            SessionState(
                session_id=sid,
                processed_files=[],
                time_cursor=0.0,
                updated_at=datetime.now(timezone.utc),
                speaker_embeddings={
                    k: {"embedding": v.tolist(), "total_duration": seconds}
                    for k, v in voices.items()
                },
            )
        )
        for n, label in enumerate(voices):
            db.add(
                TranscriptionSegment(
                    id=f"{sid}-{n}",
                    session_id=sid,
                    audio_file=f"{sid}.wav",
                    original_speaker_label=label,
                    start_time=n * 10.0,
                    end_time=n * 10.0 + 9,
                    text=f"{label} speaking in {sid}",
                    segment_index=n,
                )
            )


def _labels(sid: str) -> set[str]:
    from sqlalchemy import select

    from pawn_core.database import TranscriptionSegment, _get_session

    with _get_session(DSN) as db:
        return set(
            db.scalars(
                select(TranscriptionSegment.original_speaker_label).where(
                    TranscriptionSegment.session_id == sid
                )
            )
        )


def _enrolled() -> int:
    return uv._gallery(SimpleNamespace(db_dsn=DSN)).count_enrollments()


def _act(cfg: Any, item: dict, action: str, arg: Any = None) -> str:
    from pawn_agent.core.coworker.actions import _apply_sync
    from pawn_agent.core.coworker.effects import Sink

    return _apply_sync(cfg, item, action, arg, Sink(), None)


@needs_db
def test_ask_answer_name(cfg: Any) -> None:
    for i in range(4):
        _session(f"m{i}", {"SPEAKER_00": _voice(0, i), "SPEAKER_01": _voice(5 + i, 40 + i)})
    item = uv.refresh_question(cfg)
    assert item and "4 sessions (20 min of talk). Who is it?" in item["text"]
    assert item["lane"] == "approvals" and item["payload"]["samples"][0]["start"] == 0.0
    assert _enrolled() == 0 and _labels("m0") == {"SPEAKER_00", "SPEAKER_01"}  # only asked

    _session("m4", {"SPEAKER_00": _voice(0, 9)})
    again = uv.refresh_question(cfg)
    assert again and again["id"] == item["id"] and again["payload"]["sessions"] == 5

    assert "approve" in _act(cfg, again, "approve")  # nobody to suggest: a name is needed
    receipt = _act(cfg, again, "approve", "Tom Reed")
    assert receipt == "Named Tom Reed in 5 sessions and learned the voice."
    assert _enrolled() == 1
    assert _labels("m0") == {"Tom Reed", "SPEAKER_01"} and _labels("m4") == {"Tom Reed"}
    mapped = uv._gallery(cfg).load_session_map("m0")
    assert mapped["SPEAKER_00"].speaker_id == "tom-reed"
    assert uv.refresh_question(cfg) is None
    assert "already answered" in uv.resolve_item(cfg, {**again, "status": "done"}, "approve", "X")


@needs_db
def test_known_voice_is_named_without_a_new_voiceprint(cfg: Any) -> None:
    gallery = uv._gallery(cfg)
    gallery.enroll(gallery.create_speaker("Ann"), _voice(1, 7, 0.1), embedding_model="m")
    for i in range(3):
        _session(f"k{i}", {"SPEAKER_00": _voice(1, i)})
    item = uv.refresh_question(cfg)
    assert item and item["payload"]["sure"] and "Is it Ann?" in item["text"]
    assert _act(cfg, item, "approve") == "Named Ann in 3 sessions."
    assert _enrolled() == 1


@needs_db
def test_a_wrong_known_name_changes_nothing(cfg: Any) -> None:
    gallery = uv._gallery(cfg)
    gallery.enroll(gallery.create_speaker("Ann"), _voice(1, 7), embedding_model=TITANET)
    for i in range(3):
        _session(f"w{i}", {"SPEAKER_00": _voice(2, i)})
    item = uv.refresh_question(cfg)
    assert item and "Not saved" in _act(cfg, item, "approve", "Ann")
    assert _enrolled() == 1 and _labels("w0") == {"SPEAKER_00"}
    fresh = uv.refresh_question(cfg)
    assert fresh and fresh["id"] == item["id"] and fresh["status"] == "new"


@needs_db
def test_rejected_voice_is_not_asked_about_again(cfg: Any) -> None:
    for i in range(3):
        _session(f"r{i}", {"SPEAKER_00": _voice(3, i)})
    item = uv.refresh_question(cfg)
    assert item is not None
    _act(cfg, item, "reject")
    for i in range(3, 9):
        _session(f"r{i}", {"SPEAKER_00": _voice(3, i)})
        assert uv.refresh_question(cfg) is None
    # Another voice still gets its question.
    for i in range(3):
        _session(f"q{i}", {"SPEAKER_00": _voice(4, i)})
    other = uv.refresh_question(cfg)
    assert other and other["id"] != item["id"]


@needs_db
def test_switch_off(cfg: Any) -> None:
    for i in range(3):
        _session(f"o{i}", {"SPEAKER_00": _voice(3, i)})
    cfg.speakers = SpeakersConfig(ask_unknown_voices=False)
    assert uv.refresh_question(cfg) is None


def test_the_name_can_be_typed_in_matrix() -> None:
    from pawn_agent.core.coworker.actions import parse_coworker_command

    got = parse_coworker_command("approve ab12cd34 Tom Reed")
    assert got == ("approve", "ab12cd34", "Tom Reed")
