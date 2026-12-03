from pawn_agent.core.scheduler import describe_proposal


def test_interval_create_with_prompt_and_rationale():
    text, reason = describe_proposal(
        "create",
        {
            "name": "Standup digest",
            "prompt": "Summarize yesterday",
            "schedule": {"kind": "interval", "interval_seconds": 7200},
        },
        "User asked for it.",
    )
    assert text == "Create “Standup digest” — every 2h"
    assert reason == "Runs: Summarize yesterday · Why: User asked for it."


def test_cron_and_fallbacks():
    text, reason = describe_proposal(
        "create", {"name": "Mon", "schedule_kind": "cron", "cron_expression": "0 9 * * 1"}, None
    )
    assert text == "Create “Mon” — cron 0 9 * * 1"
    assert reason is None
    text, _ = describe_proposal("pause", {}, None, "abcdef1234")
    assert text == "Pause schedule abcdef12"
