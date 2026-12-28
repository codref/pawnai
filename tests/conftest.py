"""Test configuration and shared fixtures."""

from pathlib import Path

import pytest


@pytest.fixture
def temp_audio_file(tmp_path):
    """Create a temporary audio file for testing."""
    audio_file = tmp_path / "test_audio.wav"
    audio_file.write_bytes(b"dummy_audio_data")
    return str(audio_file)


@pytest.fixture
def temp_db_path(tmp_path):
    """Create a temporary database path for testing."""
    db_path = tmp_path / "test_db"
    db_path.mkdir()
    return str(db_path)


@pytest.fixture(autouse=True)
def _clear_module_caches():
    """Process-level caches (planner event notes, session audio files) must not leak across tests."""
    yield
    try:
        from pawn_server.core import planner, sessions_api

        planner.clear_event_cache()
        sessions_api.invalidate_session_files()
    except Exception:  # pragma: no cover - optional server deps
        pass


@pytest.fixture(autouse=True)
def _no_usage_ledger(monkeypatch):
    """The usage ledger (pawn_agent/core/usage.py) stays off unless a test
    turns it on: no hook on sallm, no flusher writing to a test DB."""
    monkeypatch.setenv("PAWN_USAGE_DISABLED", "1")
    monkeypatch.setenv("PAWN_QUALITY_DISABLED", "1")
    monkeypatch.setenv("PAWN_MODEL_DISCOVERY_DISABLED", "1")


@pytest.fixture(autouse=True)
def _speech_in_process(monkeypatch):
    """Tests run the speech engines in-process: a models.speech_server read
    from a real pawnai.yaml (ModelsConfig exports it) must not send them to
    the live sallama, nor leak from one test into the next."""
    monkeypatch.setenv("PAWN_MODELS__SPEECH_SERVER", "")
    monkeypatch.setenv("PAWN_MODELS__SPEECH_DEVICE", "")
    monkeypatch.setenv("PAWN_MODELS__SPEECH_DEVICE_INTERACTIVE", "")
