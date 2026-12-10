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

REQUIRED = {"timer.set": ["duration"], "clock.time": []}
CATALOG = {
    "system": "s",
    "schema": {},
    "intents": [{"id": k, "required": v} for k, v in REQUIRED.items()],
}


@pytest.mark.parametrize(
    ("intent", "content", "verdict"),
    [
        ("timer.set", {"intent": "timer.set", "duration": "5 minuti"}, ev.RIGHT),
        ("timer.set", {"intent": "timer.set"}, ev.MISSING),
        ("timer.set", {"intent": "unknown"}, ev.REFUSED),
        ("timer.set", "not json", ev.REFUSED),
        ("timer.set", {"intent": ["timer.set"]}, ev.REFUSED),
        ("timer.set", {"intent": "clock.time"}, ev.WRONG),
        (None, {"intent": "unknown"}, ev.QUIET),
        (None, {"intent": "clock.time"}, ev.FALSE_ACTION),
        (None, {"intent": "timer.set"}, ev.QUIET),  # the phone drops it: no duration
    ],
)
def test_judge(intent: Any, content: Any, verdict: str) -> None:
    assert ev.judge(ev.Case("it", "x", intent), content, REQUIRED)[0] == verdict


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
