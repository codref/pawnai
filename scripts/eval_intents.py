#!/usr/bin/env python3
"""Measure intent models on misheard commands, through a running pawn-server.

Sends every line of ``contracts/utterances/misheard.fixtures`` to
``POST /v1/pawn/edge/intent`` with the prompt and schema the phone uses
(``scripts/android-intents.json``, written by pawnai-assistant-android's
``scripts/export-intent-catalog.sh``). Standard library only. Examples::

    PAWN_TOKEN=... scripts/eval_intents.py --url http://pawn:8000
    PAWN_TOKEN=... scripts/eval_intents.py --url ... --model ollama@gemma3:4b --model ollama@qwen3:4b

Per model it reports, for commands: right, refused (the model said ``unknown``),
wrong (another intent), asks (right intent, the phone asks for the missing detail)
and missing slot (right intent, but the phone drops it for lack of a required
slot); for conversation and noise: false actions (a command would have run, or a
needless question asked). Picking ``pawn.ask`` is leaving it to the conversation.
Failed calls are counted apart and never scored. Lines are sent without the
"Now: ..." context the phone adds while something is running.

``--systemone URL`` scores a Jev-style decision server instead (JevK5's
``jevk5-serve``, Jeff's ``jeff-serve``: ``POST /v1/systemone``). Those pick one
option with a probability and fill no slots, so only the intent is scored, and a
line shows how the scores move when picks under a probability are left alone::

    scripts/eval_intents.py --systemone http://127.0.0.1:8090
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "contracts" / "utterances" / "misheard.fixtures"
CATALOG = ROOT / "scripts" / "android-intents.json"
UNKNOWN = "unknown"

RIGHT, REFUSED, WRONG = "right", "refused", "wrong"
ASKS, MISSING = "asks", "missing slot"
QUIET, FALSE_ACTION = "left alone", "false action"
ERROR = "error"
# The phone finds a duration the model left out in the words themselves; a time
# unit in them is a close enough test here.
TIME_UNIT = re.compile(
    r"\b(or[ae]|mezz'?ora|minut[oi]|second[oi]|hours?|minutes?|seconds?)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Case:
    lang: str
    text: str
    intent: Optional[str]  # None: nothing may run


@dataclass(frozen=True)
class Outcome:
    case: Case
    verdict: str
    got: str
    ms: Optional[float] = None
    p: Optional[float] = None  # a decision server's probability for its pick


def parse_fixtures(text: str) -> list[Case]:
    cases = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 3 or not all(cols[:3]):
            raise ValueError(f"line {number}: expected 'lang | utterance | intent'")
        if cols[2] == "?":
            raise ValueError(f"line {number}: not labelled yet: {cols[1]!r}")
        cases.append(Case(cols[0], cols[1], None if cols[2] == "-" else cols[2]))
    return cases


def judge(
    case: Case, content: Any, intents: dict[str, dict[str, Any]], slots: bool = True
) -> tuple[str, str]:
    """``(verdict, what the model said)`` for one reply's ``content``.

    ``slots=False`` scores the intent alone, for models that fill no slots.
    """
    intent = content.get("intent") if isinstance(content, dict) else None
    spec = intents.get(intent) if isinstance(intent, str) else None
    if spec is None or spec["conversation"]:
        return (REFUSED if case.intent else QUIET), intent if spec else UNKNOWN
    missing = [s for s in spec["required"] if slots and content.get(s) in (None, "")]
    if TIME_UNIT.search(case.text):
        missing = [s for s in missing if s not in spec["durations"]]
    asks = len(missing) == 1 and missing[0] in spec["asks"]
    if case.intent is None:
        return (QUIET if missing and not asks else FALSE_ACTION), intent
    if intent != case.intent:
        return WRONG, intent
    if missing:
        return (ASKS if asks else MISSING), f"{intent} without {', '.join(missing)}"
    return RIGHT, intent


def post(
    url: str, token: str, body: dict[str, Any], timeout: float, path: str = "/v1/pawn/edge/intent"
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise OSError(f"HTTP {exc.code}: {detail}") from exc


def evaluate(
    cases: list[Case],
    catalog: dict[str, Any],
    call: Callable[[dict[str, Any]], dict[str, Any]],
    model: Optional[str],
) -> tuple[str, list[Outcome]]:
    """Run every case; returns the model that answered and the outcomes."""
    intents = {i["id"]: i for i in catalog["intents"]}
    unlisted = {c.intent for c in cases if c.intent} - set(intents)
    if unlisted:
        raise ValueError(f"intents not in the catalog: {', '.join(sorted(unlisted))}")
    label, outcomes = model or "server default", []
    for case in cases:
        body = {"system": catalog["system"], "text": case.text, "schema": catalog["schema"]}
        if model:
            body["model"] = model
        try:
            reply = call(body)
        except (OSError, ValueError) as exc:
            outcomes.append(Outcome(case, ERROR, str(exc)))
            continue
        label = reply.get("model") or label
        verdict, got = judge(case, reply.get("content"), intents)
        outcomes.append(Outcome(case, verdict, got, reply.get("ms")))
    return label, outcomes


# The question put to a decision server. Option texts are the intents'
# descriptions plus their examples; ``unknown`` is the way out.
QUESTION = (
    "Which command did the user give their voice assistant? The words come from speech"
    " recognition, in Italian or English, and may be misheard. If they are a question,"
    " chat or noise rather than a command, choose unknown."
)
UNKNOWN_OPTION = "Not a command for the assistant: a question, chat, or noise"


def systemone_body(catalog: dict[str, Any], text: str, model: Optional[str]) -> dict[str, Any]:
    criteria = {}
    for spec in catalog["intents"]:
        examples = "; ".join(f'"{e}"' for e in spec.get("examples", [])[:3])
        criteria[spec["id"]] = spec["description"] + (f". E.g. {examples}" if examples else "")
    criteria[UNKNOWN] = UNKNOWN_OPTION
    body: dict[str, Any] = {
        "state": text,
        "questions": {"intent": {"type": "choice", "instructions": QUESTION, "criteria": criteria}},
    }
    if model:
        body["model"] = model
    return body


def read_choice(reply: dict[str, Any]) -> tuple[str, Optional[float]]:
    """The pick and its probability, from a ``/v1/systemone`` reply."""
    answer = (reply.get("answers") or {}).get("intent") or reply.get("intent") or {}
    if not isinstance(answer, dict) or not isinstance(answer.get("choice"), str):
        raise ValueError(f"no choice in reply: {json.dumps(reply)[:200]}")
    choice = answer["choice"]
    p = (answer.get("probabilities") or {}).get(choice, answer.get("confidence"))
    return choice, float(p) if isinstance(p, (int, float)) else None


def evaluate_systemone(
    cases: list[Case],
    catalog: dict[str, Any],
    call: Callable[[dict[str, Any]], dict[str, Any]],
    model: Optional[str],
    min_p: float = 0.0,
) -> tuple[str, list[Outcome]]:
    """Like :func:`evaluate`, for a decision server; picks under ``min_p`` count as unknown."""
    intents = {i["id"]: i for i in catalog["intents"]}
    label, outcomes = model or "systemone", []
    for case in cases:
        started = time.monotonic()
        try:
            reply = call(systemone_body(catalog, case.text, model))
            choice, p = read_choice(reply)
        except (OSError, ValueError) as exc:
            outcomes.append(Outcome(case, ERROR, str(exc)))
            continue
        ms = (time.monotonic() - started) * 1000
        label = reply.get("model") or label
        picked = choice if p is None or p >= min_p else UNKNOWN
        verdict, got = judge(case, {"intent": picked}, intents, slots=False)
        if p is not None:
            got = f"{choice} p={p:.2f}"
        outcomes.append(Outcome(case, verdict, got, ms, p))
    return label, outcomes


def thresholds(outcomes: list[Outcome], cuts: tuple[float, ...] = (0.5, 0.7, 0.9)) -> str:
    """How right picks and false actions move when picks under a probability are dropped."""
    parts = []
    commands = [o for o in outcomes if o.case.intent and o.verdict != ERROR]
    talk = [o for o in outcomes if not o.case.intent and o.verdict != ERROR]
    for cut in cuts:

        def kept(o: Outcome) -> bool:
            return o.p is None or o.p >= cut

        right = sum(1 for o in commands if o.verdict == RIGHT and kept(o))
        wrong = sum(1 for o in commands if o.verdict == WRONG and kept(o))
        false = sum(1 for o in talk if o.verdict == FALSE_ACTION and kept(o))
        parts.append(
            f"p>={cut}: right {pct(right, commands)}, wrong {pct(wrong, commands)},"
            f" false action {pct(false, talk)}"
        )
    return "\n".join("threshold  " + p for p in parts)


def pct(n: int, of: list[Any]) -> str:
    return f"{100 * n / len(of):.0f}%" if of else "-"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def report(label: str, outcomes: list[Outcome], show: bool = True) -> str:
    scored = [o for o in outcomes if o.verdict != ERROR]
    lines = [f"== {label}"]
    probs = any(o.p is not None for o in outcomes)
    for title, group, verdicts in (
        ("commands", [o for o in scored if o.case.intent], (RIGHT, ASKS, REFUSED, WRONG, MISSING)),
        ("talk/noise", [o for o in scored if not o.case.intent], (QUIET, FALSE_ACTION)),
    ):
        counts = Counter(o.verdict for o in group)
        if group:
            parts = (f"{v} {counts[v]} ({100 * counts[v] / len(group):.0f}%)" for v in verdicts)
            lines.append(f"{title:<11}{len(group):>4}: " + ", ".join(parts))
    times = [o.ms for o in scored if o.ms is not None]
    if times:
        lines.append(
            f"latency    p50 {percentile(times, 0.5):.0f} ms, p95 {percentile(times, 0.95):.0f} ms"
            + (" (round trip)" if probs else " (model call, without network)")
        )
    if probs:
        lines.append("scored     intent only: decision models fill no slots")
        lines.append(thresholds(outcomes))
    errors = [o for o in outcomes if o.verdict == ERROR]
    if errors:
        lines.append(f"FAILED CALLS {len(errors)}, not scored. First: {errors[0].got}")
    if show:
        for o in scored:
            if o.verdict not in (RIGHT, QUIET):
                lines.append(
                    f"  {o.verdict:<13}[{o.case.lang}] {o.case.text!r}: {o.got}, expected {o.case.intent or '-'}"
                )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--url", default=os.environ.get("PAWN_URL", "http://127.0.0.1:8000"))
    parser.add_argument(
        "--model", action="append", help="catalog id; repeat to compare (default: the server's)"
    )
    parser.add_argument(
        "--systemone",
        action="append",
        metavar="URL",
        help="score a Jev-style decision server (POST URL/v1/systemone) instead; repeat to compare",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="with --systemone: picks under this probability count as unknown",
    )
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="per call; the phone gives up after 4 s"
    )
    parser.add_argument("--summary", action="store_true", help="leave out the list of mistakes")
    args = parser.parse_args(argv)

    cases = parse_fixtures(args.fixtures.read_text(encoding="utf-8"))
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    token = os.environ.get("PAWN_TOKEN", "")
    failed = False
    for url in args.systemone or []:
        label, outcomes = evaluate_systemone(
            cases,
            catalog,
            lambda b, u=url: post(u, "", b, args.timeout, "/v1/systemone"),
            (args.model or [None])[0],
            args.min_p,
        )
        print(report(f"{label} at {url}", outcomes, show=not args.summary), flush=True)
        failed |= any(o.verdict == ERROR for o in outcomes)
    if args.systemone:
        return 1 if failed else 0
    for model in args.model or [None]:
        label, outcomes = evaluate(
            cases, catalog, lambda b: post(args.url, token, b, args.timeout), model
        )
        print(report(label, outcomes, show=not args.summary), flush=True)
        failed |= any(o.verdict == ERROR for o in outcomes)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
