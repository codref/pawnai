"""Session kind: ambient sessions are diarized but skip coworker item extraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pawn_diarize.core.queue_listener import COMMAND_DEFAULTS


def _cfg():
    return SimpleNamespace(
        db_dsn="postgresql+psycopg://dummy/dummy",
        coworker=SimpleNamespace(enabled=True),
        chat_model_id="test-model",
    )


def test_transcribe_diarize_accepts_kind():
    assert "kind" in COMMAND_DEFAULTS["transcribe-diarize"]
    assert COMMAND_DEFAULTS["transcribe-diarize"]["kind"] is None


@pytest.mark.parametrize("source", ["message", "state"])
def test_ambient_session_skips_extraction(source):
    from pawn_server.core import queue_listener as ql

    params = {"session_id": "amb-261201-1030-sync"}
    if source == "message":
        params["kind"] = "ambient"
    with (
        patch.object(ql, "_session_kind", wraps=ql._session_kind) as kind_of,
        patch("pawn_diarize.core.database.get_engine"),
        patch("pawn_diarize.core.database.init_db"),
        patch("pawn_diarize.core.database.get_session_kind", return_value="ambient"),
        patch.object(ql, "_speakers_refresh", new_callable=AsyncMock) as refresh,
        patch(
            "pawn_agent.core.coworker.pipeline.process_session", new_callable=AsyncMock
        ) as process,
    ):
        asyncio.run(ql._session_completed(params, _cfg()))

    kind_of.assert_called_once()
    process.assert_not_awaited()
    refresh.assert_awaited_once()


def test_manual_session_still_extracts():
    from pawn_server.core import queue_listener as ql

    with (
        patch.object(ql, "_session_kind", return_value="manual"),
        patch.object(ql, "_session_segment_count", return_value=3),
        patch.object(ql, "_already_session_completed", return_value=False),
        patch.object(ql, "_speakers_refresh", new_callable=AsyncMock),
        patch(
            "pawn_agent.core.coworker.pipeline.process_session",
            new_callable=AsyncMock,
            return_value={"items": 1},
        ) as process,
        patch("pawn_agent.utils.db.create_agent_run", return_value="run-1"),
        patch("pawn_agent.utils.db.update_agent_run"),
    ):
        asyncio.run(ql._session_completed({"session_id": "standup"}, _cfg()))

    process.assert_awaited_once()


def test_session_kind_defaults_to_manual_when_db_unreachable():
    from pawn_server.core import queue_listener as ql

    with patch("pawn_diarize.core.database.get_engine", side_effect=RuntimeError("no db")):
        assert ql._session_kind(_cfg(), "x", {}) == "manual"


def test_runner_stores_kind_before_transcribing():
    from pawn_diarize.core.queue_listener import _run_transcribe_diarize

    params = {
        "audio_paths": ["s3://b/amb_01.flac"],
        "session": "amb-261201-1030-sync",
        "chain_agent": False,
        "kind": "ambient",
    }
    engine = MagicMock()
    with (
        patch(
            "pawn_diarize.core.queue_listener._resolve_db_dsn",
            return_value="postgresql+psycopg://dummy/dummy",
        ),
        patch("pawn_diarize.core.database.get_engine", return_value=engine),
        patch("pawn_diarize.core.database.init_db"),
        patch(
            "pawn_diarize.core.database.load_session_state",
            return_value=({}, 0.0, ["s3://b/amb_01.flac"], 0),
        ),
        patch("pawn_diarize.core.database.set_session_kind") as set_kind,
        patch("pawn_diarize.core.session_captures.ingest_session_captures"),
        patch("pawn_diarize.core.queue_listener._post_session_side_effects"),
    ):
        _run_transcribe_diarize(params, MagicMock())

    set_kind.assert_called_once_with("amb-261201-1030-sync", "ambient", engine)


def test_set_session_kind_rejects_unknown():
    from pawn_diarize.core.database import set_session_kind

    with pytest.raises(ValueError):
        set_session_kind("s", "podcast", MagicMock())


def test_handler_forwards_kind_on_chained_message():
    from pawn_diarize.core import queue_listener as ql

    publisher = MagicMock()
    publisher.publish = AsyncMock()
    cfg = MagicMock()
    cfg.get_queue_config.return_value = {}
    msg = MagicMock()
    msg.payload = {
        "command": "transcribe-diarize",
        "audio_paths": ["s3://b/a.flac"],
        "session": "amb-1",
        "chain_agent": {"command": "session_completed"},
        "kind": "ambient",
    }
    msg.ack = AsyncMock()
    msg.nack = AsyncMock()

    async def run():
        handler = ql.make_message_handler(cfg, publisher=publisher, agent_topic="agent")
        with patch.object(ql, "dispatch", new_callable=AsyncMock):
            await handler(msg)

    asyncio.run(run())
    publisher.publish.assert_awaited_once()
    topic, payload = publisher.publish.await_args.args
    assert topic == "agent"
    assert payload == {"command": "session_completed", "session_id": "amb-1", "kind": "ambient"}
