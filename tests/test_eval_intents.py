"""scripts/eval_intents.py: scoring of intent models on misheard commands."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_intents.py"
_spec = importlib.util.spec_from_file_location("eval_intents", SCRIPT)
assert _spec and _spec.loader
ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_intents"] = ev  # dataclasses look their module up
_spec.loader.exec_module(ev)


def _intent(id: str, *required: str, **extra: Any) -> dict[str, Any]:
    base = {"required": list(required), "asks": [], "durations": [], "conversation": False}
    return {"id": id, **base, **extra}


CATALOG = {
    "system": "s",
    "schema": {},
    "intents": [
        _intent("timer.set", "duration", asks=["duration"], durations=["duration"]),
        _intent("media.seek", "seconds"),
        _intent("clock.time"),
        _intent("pawn.ask", "question", conversation=True),
    ],
}


@pytest.mark.parametrize(
    ("intent", "content", "verdict"),
    [
        ("timer.set", {"intent": "timer.set", "duration": "5 minuti"}, ev.RIGHT),
        ("timer.set", {"intent": "timer.set"}, ev.ASKS),
        ("timer.set", {"intent": "unknown"}, ev.REFUSED),
        ("timer.set", {"intent": "pawn.ask", "question": "x"}, ev.REFUSED),
        ("timer.set", "not json", ev.REFUSED),
        ("timer.set", {"intent": ["timer.set"]}, ev.REFUSED),
        ("timer.set", {"intent": "clock.time"}, ev.WRONG),
        ("media.seek", {"intent": "media.seek"}, ev.MISSING),
        (None, {"intent": "unknown"}, ev.QUIET),
        (None, {"intent": "pawn.ask", "question": "x"}, ev.QUIET),
        (None, {"intent": "clock.time"}, ev.FALSE_ACTION),
        (None, {"intent": "timer.set"}, ev.FALSE_ACTION),  # a needless "how long?"
        (None, {"intent": "media.seek"}, ev.QUIET),  # the phone drops it
    ],
)
def test_judge(intent: Any, content: Any, verdict: str) -> None:
    intents = {i["id"]: i for i in CATALOG["intents"]}
    assert ev.judge(ev.Case("it", "x", intent), content, intents)[0] == verdict


def test_a_duration_in_the_words_counts_as_said() -> None:
    intents = {i["id"]: i for i in CATALOG["intents"]}
    case = ev.Case("it", "fra dieci minuti spegni il forno", "timer.set")
    assert ev.judge(case, {"intent": "timer.set"}, intents)[0] == ev.RIGHT


def test_fixtures_reject_unlabelled_lines() -> None:
    assert ev.parse_fixtures("# c\n\nit | che ore so | clock.time\nen | hi | -\n") == [
        ev.Case("it", "che ore so", "clock.time"),
        ev.Case("en", "hi", None),
    ]
    with pytest.raises(ValueError, match="line 1: not labelled"):
        ev.parse_fixtures("it | boh | ?")


def test_failed_calls_are_reported_not_scored() -> None:
    cases = [ev.Case("it", "che ore so", "clock.time"), ev.Case("it", "giù", "clock.time")]

    def call(body: dict[str, Any]) -> dict[str, Any]:
        assert body["model"] == "ollama@m"
        if body["text"] == "giù":
            raise OSError("HTTP 502: down")
        return {"content": {"intent": "clock.time"}, "model": "ollama@m", "ms": 12.0}

    label, outcomes = ev.evaluate(cases, CATALOG, call, "ollama@m")
    text = ev.report(label, outcomes)
    assert "right 1 (100%)" in text
    assert "FAILED CALLS 1, not scored. First: HTTP 502: down" in text


def test_shipped_set_matches_the_exported_catalog() -> None:
    cases = ev.parse_fixtures(ev.FIXTURES.read_text(encoding="utf-8"))
    catalog = json.loads(ev.CATALOG.read_text(encoding="utf-8"))
    ids = {i["id"] for i in catalog["intents"]}
    assert {c.intent for c in cases if c.intent} <= ids
    assert len(set((c.lang, c.text) for c in cases)) == len(cases)


def test_decide_question_lists_every_intent_and_a_way_out() -> None:
    body = ev.decide_body(
        {
            "intents": [
                _intent("clock.time", description="Tell the time", examples=["che ore sono"])
            ]
        },
        "che ore so",
        None,
    )
    assert body["state"] == "che ore so" and "model" not in body
    assert body["question"] == ev.QUESTION
    assert body["options"] == {
        "clock.time": 'Tell the time. E.g. "che ore sono"',
        "unknown": ev.UNKNOWN_OPTION,
    }


def test_decide_picks_are_scored_on_the_intent_alone() -> None:
    catalog = {**CATALOG, "intents": [{**i, "description": i["id"]} for i in CATALOG["intents"]]}
    cases = [
        ev.Case("it", "metti un timer", "timer.set"),  # no duration: still right
        ev.Case("it", "che ore so", "clock.time"),
        ev.Case("it", "boh", None),
        ev.Case("it", "giù", None),
    ]
    picks = {
        "metti un timer": ("timer.set", 0.95),
        "che ore so": ("clock.time", 0.6),
        "boh": ("clock.time", 0.4),
    }

    def call(body: dict[str, Any]) -> dict[str, Any]:
        if body["state"] == "giù":
            return {}
        choice, p = picks[body["state"]]
        return {"choice": choice, "probabilities": {choice: p}, "model": "ollama@kev"}

    label, outcomes = ev.evaluate_decide(cases, catalog, call, None)
    assert label == "ollama@kev"
    assert [o.verdict for o in outcomes] == [ev.RIGHT, ev.RIGHT, ev.FALSE_ACTION, ev.ERROR]
    text = ev.report(label, outcomes)
    assert "intent only" in text
    assert "threshold  p>=0.5: right 100%, wrong 0%, false action 0%" in text
    assert "threshold  p>=0.7: right 50%, wrong 0%, false action 0%" in text

    _, strict = ev.evaluate_decide(cases[:3], catalog, call, None, min_p=0.7)
    assert [o.verdict for o in strict] == [ev.RIGHT, ev.REFUSED, ev.QUIET]


def test_a_decision_model_on_the_chat_path_gets_a_hint() -> None:
    def call(body: dict[str, Any]) -> dict[str, Any]:
        raise OSError('HTTP 502: "d1-omni:600m" does not support chat')

    label, outcomes = ev.evaluate([ev.Case("it", "x", "clock.time")], CATALOG, call, "ollama@d")
    assert "Score it with --decide" in ev.report(label, outcomes)
