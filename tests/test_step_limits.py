"""Soft/hard step limits: progress labels and the hard-stop notice."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from pawn_server.core.progress import describe_progress


def _limit(which: str, steps: int, limit: int) -> dict:
    return {
        "sallm.step_limit.kind": which,
        "sallm.step_limit.steps": steps,
        "sallm.step_limit.limit": limit,
    }


def test_describe_step_limit_soft_and_hard():
    soft = describe_progress("step_limit", _limit("soft", 25, 60))
    assert soft and "25 tool steps" in soft and "60" in soft
    hard = describe_progress("step_limit", _limit("hard", 60, 60))
    assert hard and "step limit (60)" in hard
    assert describe_progress("step_limit", {}) is None


def test_matrix_status_shows_step_limit():
    from pawn_server.core.matrix_bot import format_progress_status

    text = format_progress_status("step_limit", _limit("soft", 25, 60))
    assert text and "25" in text


class _FakeAgent:
    session_id = "conv"
    trace = None
    max_steps = 60
    soft_max_steps = 25

    def __init__(self, stopped):
        self.stopped = stopped

    def ask(self, text, images=None, *, force_caption=False):
        out = {"answer": "Did A; B is left.", "steps": [], "metrics": {}}
        if self.stopped:
            out["stopped"] = self.stopped
        return out


def _ask(agent, voice=None):
    from pawn_agent.core.sallm_session import SallmChatSession

    session = SallmChatSession(agent, MagicMock(), voice)  # type: ignore[arg-type]
    return asyncio.run(session.handle_user_input("go"))


def test_hard_stop_appends_notice():
    answer = _ask(_FakeAgent("max_steps"))
    assert answer.startswith("Did A; B is left.")
    assert "Stopped at the step limit (60 tool steps)" in answer


def test_no_notice_on_normal_answer_or_voice():
    assert _ask(_FakeAgent(None)) == "Did A; B is left."
    assert _ask(_FakeAgent("max_steps"), voice=MagicMock()) == "Did A; B is left."


def test_settings_registry_has_soft_limit():
    from pawn_server.core.settings_registry import FIELDS

    keys = {f.path for f in FIELDS}
    assert "agent.sallm.soft_max_steps" in keys
    assert "agent.sallm.max_steps" in keys
