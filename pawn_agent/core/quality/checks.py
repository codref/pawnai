"""Rules that find a bad turn without a model (docs/QUALITY.md#automatic-checks)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

CHECKS = ("tool_syntax", "malformed", "empty", "step_limit", "tool_failing", "run_failed")

# Turns the user or the server stopped on purpose.
_STOPPED = {"TurnCancelled", "CancelledError", "KeyboardInterrupt"}


@dataclass(frozen=True)
class Hit:
    check: str
    key: str
    title: str

    @property
    def fingerprint(self) -> str:
        return f"{self.check}:{self.key}"


def _steps(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in result.get("steps") or [] if isinstance(s, dict)]


def _tool_syntax(answer: str, tools: list[str]) -> Optional[str]:
    """The shape of a tool call left in *answer*, or None.

    Only calls that name a real tool count, so an answer about shell commands
    or JSON is not reported.
    """
    if not answer.strip() or not tools:
        return None
    from sallm.tools.calls import read_calls  # noqa: PLC0415

    reading = read_calls(answer, tools)
    known = set(tools)
    if any(argv and argv[0] in known for argv in reading.commands):
        return reading.shapes[0] if reading.shapes else "call"
    if any(s not in ("fence", "fence_unclosed") for s in reading.shapes):
        return reading.shapes[0]
    names = "|".join(re.escape(n) for n in sorted(known, key=len, reverse=True))
    inline = rf'"name"\W{{1,8}}(?:{names})\W{{1,6}}(?:args|arguments|parameters)\b'
    return "json_inline" if re.search(inline, answer) else None


def _failing_tool(steps: Iterable[dict[str, Any]]) -> Optional[str]:
    """A tool that failed at least twice and was still failing when the turn ended."""
    fails: dict[str, int] = {}
    last_ok: dict[str, bool] = {}
    for step in steps:
        for tc in step.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("action") or "?")
            ok = tc.get("returncode") in (0, None)
            last_ok[name] = ok
            fails[name] = fails.get(name, 0) + (0 if ok else 1)
    return next((n for n, count in fails.items() if count >= 2 and not last_ok[n]), None)


def check_turn(
    result: dict[str, Any],
    *,
    tools: Iterable[str] = (),
    source: str = "other",
    enabled: Iterable[str] = CHECKS,
) -> list[Hit]:
    """Everything wrong with a finished turn, worst first."""
    from sallm.prompt import MALFORMED_TOOL_ANSWER  # noqa: PLC0415

    on = set(enabled)
    answer = str(result.get("answer") or "")
    hits: list[Hit] = []
    shape = _tool_syntax(answer, sorted({str(t) for t in tools}))
    if shape:
        hits.append(Hit("tool_syntax", shape, "Tool call shown as the answer"))
    if answer.strip() == MALFORMED_TOOL_ANSWER:
        hits.append(Hit("malformed", "gave_up", "Gave up on a malformed tool call"))
    if not answer.strip():
        hits.append(Hit("empty", source, f"Empty answer ({source})"))
    if result.get("stopped") == "max_steps":
        hits.append(Hit("step_limit", source, f"Stopped at the step limit ({source})"))
    tool = _failing_tool(_steps(result))
    if tool:
        hits.append(Hit("tool_failing", tool, f"{tool} keeps failing"))
    return [h for h in hits if h.check in on]


def check_error(exc: BaseException, *, enabled: Iterable[str] = CHECKS) -> Optional[Hit]:
    """The hit for a turn that raised; None when it was stopped on purpose."""
    name = type(exc).__name__
    if name in _STOPPED or "run_failed" not in set(enabled):
        return None
    text = " ".join(str(exc).split())
    # The same failure on another session, id or port is the same issue.
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "…", text)
    text = re.sub(r"\b[0-9a-f]{8,}\b|\d+", "#", text)[:80].strip()
    return Hit("run_failed", f"{name}:{text}", f"Turn failed: {text or name}"[:120])
