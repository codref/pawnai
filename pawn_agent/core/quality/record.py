"""Keep the evidence of each agent turn (``quality_turns``) and run the checks on it.

:func:`record_turn` is called where a sallm result is unpacked, the only place
that sees every step of every source. :func:`record_failure` is called by
``run_agent_turn`` for a turn that raised. Neither ever raises.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

from pawn_agent.core.quality.checks import CHECKS, Hit, check_error, check_turn

logger = logging.getLogger(__name__)

PROMPT_MAX = 20_000
RAW_MAX = 8_000
OUTPUT_MAX = 4_000
STEPS_MAX = 60
PRUNE_INTERVAL_S = 24 * 3600

_last_prune: dict[str, float] = {}


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def clip(value: Any, limit: int) -> str:
    """*value* as text, its middle cut out past *limit* characters."""
    text = str(value or "").replace("\x00", "")  # Postgres refuses NUL
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n… ({len(text) - limit} characters cut) …\n{text[-(limit - head):]}"


def settings(cfg: Any) -> Any:
    return getattr(cfg, "quality", None)


def enabled(cfg: Any) -> bool:
    if os.environ.get("PAWN_QUALITY_DISABLED"):
        return False
    section = settings(cfg)
    dsn = getattr(cfg, "db_dsn", None)
    return getattr(section, "enabled", False) is True and isinstance(dsn, str) and bool(dsn)


def _git(path: Path) -> str:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()

    try:
        return run("rev-parse", "--short", "HEAD") + (
            "+changes" if run("status", "--porcelain", "-uno") else ""
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _checks(cfg: Any) -> Any:
    """The checks to run; an empty list turns them all off."""
    names = getattr(settings(cfg), "checks", None)
    return CHECKS if names is None else names


@lru_cache(maxsize=1)
def versions() -> dict[str, str]:
    """The code this process runs, read once: later edits need a restart to count."""
    import sallm  # noqa: PLC0415

    return {
        "pawn": _git(Path(__file__).resolve().parent),
        "sallm": _git(Path(sallm.__file__).resolve().parent),
    }


def trim_steps(steps: Iterable[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for step in list(steps or [])[:STEPS_MAX]:
        if not isinstance(step, dict):
            continue
        row: dict[str, Any] = {"kind": str(step.get("kind") or "?")}
        for key in ("raw", "nudge"):
            if step.get(key):
                row[key] = clip(step[key], RAW_MAX)
        calls = [
            {
                "tool": str(tc.get("action") or "?"),
                "input": clip(tc.get("action_input"), RAW_MAX),
                "output": clip(tc.get("observation"), OUTPUT_MAX),
                "returncode": tc.get("returncode"),
            }
            for tc in step.get("tool_calls") or []
            if isinstance(tc, dict)
        ]
        if calls:
            row["calls"] = calls
        out.append(row)
    return out


def _store(cfg: Any, row: dict[str, Any], hits: list[Hit]) -> None:
    from sqlalchemy.exc import IntegrityError  # noqa: PLC0415

    try:
        _write(cfg, row, hits)
    except IntegrityError:  # another turn opened the same issue just now
        _write(cfg, row, hits)
    _prune_daily(cfg)


def _write(cfg: Any, row: dict[str, Any], hits: list[Hit]) -> None:
    from pawn_agent.core.quality import issues  # noqa: PLC0415
    from pawn_agent.utils.db import QualityTurn, _get_session  # noqa: PLC0415

    with _get_session(cfg.db_dsn) as db:
        turn = QualityTurn(**row, checks=[h.fingerprint for h in hits], created_at=now())
        db.merge(turn)
        db.flush()
        for hit in hits:
            issues.add_hit(db, hit, run_id=row["run_id"], model=row["model"])


def record_turn(
    cfg: Any,
    result: dict[str, Any],
    *,
    prompt: str,
    tools: Iterable[str] = (),
    skill: Optional[str] = None,
    info: Optional[dict[str, Any]] = None,
) -> None:
    """Store a finished turn and open issues for what the checks find."""
    try:
        if not enabled(cfg):
            return
        from pawn_agent.core.usage import _skill_of, current_scope  # noqa: PLC0415

        scope = current_scope()
        run_id = scope.get("run_id")
        if not run_id:  # not an agent run (CLI chat, tests)
            return
        source = str(scope.get("source") or "other")
        on = getattr(settings(cfg), "checks", None) or []
        hits = check_turn(result, tools=tools, source=source, enabled=on)
        row: dict[str, Any] = {
            "run_id": run_id,
            "conversation": scope.get("conversation"),
            "source": source,
            "model": str(scope.get("model") or ""),
            "skill": skill or _skill_of(result),
            "prompt": clip(prompt, PROMPT_MAX),
            "answer": clip(result.get("answer"), PROMPT_MAX),
            "stopped": result.get("stopped"),
            "error": None,
            "steps": trim_steps(result.get("steps") or []),
            "info": {**versions(), **(info or {})},
        }
        _store(cfg, row, hits)
    except Exception as exc:  # noqa: BLE001 - evidence never breaks a turn
        logger.warning("turn evidence not recorded: %s", exc)


def record_failure(
    cfg: Any,
    exc: BaseException,
    *,
    run_id: str,
    conversation: Optional[str],
    source: str,
    model: str,
    prompt: Optional[str],
) -> None:
    """Store a turn that raised (no steps are known)."""
    try:
        if not enabled(cfg):
            return
        hit = check_error(exc, enabled=_checks(cfg))
        if hit is None:
            return
        row: dict[str, Any] = {
            "run_id": run_id,
            "conversation": conversation,
            "source": source,
            "model": model or "",
            "skill": None,
            "prompt": clip(prompt, PROMPT_MAX),
            "answer": "",
            "stopped": None,
            "error": clip(f"{type(exc).__name__}: {exc}", RAW_MAX),
            "steps": [],
            "info": versions(),
        }
        _store(cfg, row, [hit])
    except Exception as err:  # noqa: BLE001
        logger.warning("failed turn not recorded: %s", err)


def _prune_daily(cfg: Any) -> None:
    if time.monotonic() - _last_prune.get(cfg.db_dsn, -PRUNE_INTERVAL_S) >= PRUNE_INTERVAL_S:
        _last_prune[cfg.db_dsn] = time.monotonic()
        prune(cfg)


def prune(cfg: Any) -> int:
    """Delete turns past ``quality.evidence_days`` that no issue uses."""
    from sqlalchemy import delete, select  # noqa: PLC0415

    from pawn_agent.utils.db import QualityFlag, QualityTurn, _get_session  # noqa: PLC0415

    days = int(getattr(settings(cfg), "evidence_days", 14) or 0)
    if days <= 0:
        return 0
    used = select(QualityFlag.run_id).where(QualityFlag.run_id.is_not(None))
    with _get_session(cfg.db_dsn) as db:
        done = db.execute(
            delete(QualityTurn).where(
                QualityTurn.created_at < now() - timedelta(days=days),
                QualityTurn.run_id.not_in(used),
            )
        )
        return int(getattr(done, "rowcount", 0) or 0)
