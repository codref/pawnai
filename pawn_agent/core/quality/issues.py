"""Quality issues: one per kind of failure, however often it happens (docs/QUALITY.md#issues).

A *flag* ties one turn to an issue. Checks add flags with ``surface="check"``,
the user adds them with a click or ``/flag``. Functions take an open session;
the caller commits.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from pawn_agent.core.quality import SYSTEM_PREFIX
from pawn_agent.core.quality.checks import Hit
from pawn_agent.core.quality.record import now
from pawn_agent.utils.db import QualityFlag, QualityIssue, QualityTurn

OPEN, FIXED, DISMISSED = "open", "fixed", "dismissed"
STATUSES = (OPEN, FIXED, DISMISSED)
# A dismissed failure comes back after this many new automatic hits.
DISMISSED_AFTER = 5
CHECK = "check"

REASONS = {
    "broken": "Broken output",
    "wrong": "Wrong answer",
    "undone": "Didn't do it",
    "tool": "Wrong tool",
    "other": "Bad answer",
}
# Code that was running before an issue was marked fixed cannot disprove the fix.
PROCESS_STARTED = now()


class QualityError(ValueError):
    """A request that cannot be done; the text is for the user."""


def _new_issue(db: Session, fingerprint: str, title: str) -> QualityIssue:
    issue = QualityIssue(
        id=uuid.uuid4().hex[:12],
        fingerprint=fingerprint,
        aliases=[],
        title=title,
        status=OPEN,
        count=0,
        models=[],
        first_seen=now(),
        last_seen=now(),
    )
    db.add(issue)
    db.flush()
    return issue


def find(db: Session, fingerprint: str) -> Optional[QualityIssue]:
    issue = db.scalar(select(QualityIssue).where(QualityIssue.fingerprint == fingerprint))
    if issue is not None:
        return issue
    return next(
        (i for i in db.scalars(select(QualityIssue)) if fingerprint in (i.aliases or [])), None
    )


def get(db: Session, issue_id: str) -> QualityIssue:
    issue = db.get(QualityIssue, issue_id)
    if issue is None:
        raise QualityError("This issue no longer exists")
    return issue


def _reopen(issue: QualityIssue) -> None:
    issue.regressed = issue.status == FIXED
    issue.status = OPEN
    issue.seen_at = None


def _count_hit(issue: QualityIssue, model: Optional[str]) -> None:
    issue.count += 1
    issue.last_seen = now()
    if model and model not in (issue.models or []):
        issue.models = [*(issue.models or []), model]


def add_hit(db: Session, hit: Hit, *, run_id: str, model: Optional[str]) -> QualityIssue:
    """Count an automatic check's hit; opens or reopens the issue when it should."""
    issue = find(db, hit.fingerprint) or _new_issue(db, hit.fingerprint, hit.title)
    db.flush()
    db.refresh(issue, with_for_update=True)  # turns end side by side: no lost counts
    _count_hit(issue, model)
    if issue.status == DISMISSED and issue.count >= issue.closed_count + DISMISSED_AFTER:
        _reopen(issue)
    elif issue.status == FIXED and issue.closed_at and PROCESS_STARTED > issue.closed_at:
        _reopen(issue)
    db.add(
        QualityFlag(
            id=uuid.uuid4().hex, issue_id=issue.id, run_id=run_id, surface=CHECK, created_at=now()
        )
    )
    db.flush()
    return issue


def user_flag(db: Session, message_id: str) -> Optional[QualityFlag]:
    return db.scalar(
        select(QualityFlag).where(
            QualityFlag.message_id == message_id, QualityFlag.surface != CHECK
        )
    )


def _user_title(reason: Optional[str], note: Optional[str]) -> str:
    label = REASONS.get(reason or "", "Flagged answer")
    note = " ".join((note or "").split())
    return f"{label}: {note}"[:120] if note else label


def flag_message(
    db: Session,
    *,
    message_id: str,
    run_id: Optional[str],
    model: Optional[str],
    reason: Optional[str] = None,
    note: Optional[str] = None,
    surface: str = "portal",
) -> QualityFlag:
    """Flag an answer, or change the reason and note of its flag.

    A turn that a check already caught joins that issue; anything else opens
    its own.
    """
    if reason and reason not in REASONS:
        raise QualityError(f"reason must be one of {', '.join(REASONS)}")
    note = (note or "").strip()[:2000] or None
    flag = user_flag(db, message_id)
    if flag is not None:
        flag.reason, flag.note = reason, note
        issue = db.get(QualityIssue, flag.issue_id)
        if issue is not None and issue.fingerprint == f"user:{flag.id}":
            issue.title = _user_title(reason, note)
        db.flush()
        return flag
    caught = None
    if run_id:
        caught = db.scalar(
            select(QualityFlag).where(QualityFlag.run_id == run_id, QualityFlag.surface == CHECK)
        )
    flag_id = uuid.uuid4().hex
    if caught is not None:
        issue = get(db, caught.issue_id)  # the check counted this turn already
    else:
        issue = _new_issue(db, f"user:{flag_id}", _user_title(reason, note))
        _count_hit(issue, model)
    if issue.status != OPEN:
        _reopen(issue)
    flag = QualityFlag(
        id=flag_id,
        issue_id=issue.id,
        run_id=run_id,
        message_id=message_id,
        reason=reason,
        note=note,
        surface=surface,
        created_at=now(),
    )
    db.add(flag)
    db.flush()
    return flag


def unflag_message(db: Session, message_id: str) -> Optional[str]:
    """Remove the user's flag. Returns the id of an issue that went with it."""
    flag = user_flag(db, message_id)
    if flag is None:
        return None
    issue = db.get(QualityIssue, flag.issue_id)
    alone = not flag.run_id or not _checked(db, flag.issue_id, flag.run_id)
    db.delete(flag)
    db.flush()
    if issue is None:
        return None
    if alone:
        issue.count = max(0, issue.count - 1)
    return _drop_if_empty(db, issue)


def _checked(db: Session, issue_id: str, run_id: str) -> bool:
    return bool(
        db.scalar(
            select(func.count()).where(
                QualityFlag.issue_id == issue_id,
                QualityFlag.run_id == run_id,
                QualityFlag.surface == CHECK,
            )
        )
    )


def _drop_if_empty(db: Session, issue: QualityIssue) -> Optional[str]:
    """Delete an issue only the user's flags made, once none is left."""
    left = db.scalar(select(func.count()).where(QualityFlag.issue_id == issue.id))
    if left or not issue.fingerprint.startswith("user:"):
        return None
    db.delete(issue)
    db.flush()
    return issue.id


def forget_conversation(db: Session, conversation: str, message_ids: list[str]) -> list[str]:
    """Drop the evidence and flags of a deleted chat; returns the issues that went too."""
    runs = list(
        db.scalars(select(QualityTurn.run_id).where(QualityTurn.conversation == conversation))
    )
    flags = list(
        db.scalars(
            select(QualityFlag).where(
                QualityFlag.run_id.in_(runs) | QualityFlag.message_id.in_(message_ids)
            )
        )
    )
    touched = {f.issue_id for f in flags}
    for flag in flags:
        db.delete(flag)
    db.execute(delete(QualityTurn).where(QualityTurn.conversation == conversation))
    db.flush()
    gone = []
    for issue_id in touched:
        issue = db.get(QualityIssue, issue_id)
        if issue is not None and _drop_if_empty(db, issue):
            gone.append(issue_id)
    return gone


def set_status(db: Session, issue_id: str, status: str) -> QualityIssue:
    if status not in STATUSES:
        raise QualityError(f"status must be one of {', '.join(STATUSES)}")
    issue = get(db, issue_id)
    issue.status = status
    issue.seen_at = now()
    issue.closed_at = None if status == OPEN else now()
    issue.closed_count = issue.count
    if status != OPEN:
        issue.regressed = False
    db.flush()
    return issue


def merge(db: Session, issue_id: str, into_id: str) -> QualityIssue:
    """Move everything of *issue_id* into *into_id*; later hits follow."""
    if issue_id == into_id:
        raise QualityError("Pick another issue to merge into")
    src, dst = get(db, issue_id), get(db, into_id)
    for flag in db.scalars(select(QualityFlag).where(QualityFlag.issue_id == src.id)):
        flag.issue_id = dst.id
    keep = [src.fingerprint, *(src.aliases or [])]
    dst.aliases = [*(dst.aliases or []), *(f for f in keep if not f.startswith("user:"))]
    dst.count += src.count
    dst.models = list(dict.fromkeys([*(dst.models or []), *(src.models or [])]))
    dst.first_seen = min(dst.first_seen, src.first_seen)
    dst.last_seen = max(dst.last_seen, src.last_seen)
    db.delete(src)
    db.flush()
    return dst


# ── reading ──────────────────────────────────────────────────────────────────


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def issue_out(issue: QualityIssue) -> dict[str, Any]:
    check = issue.fingerprint.split(":", 1)[0]
    return {
        "id": issue.id,
        "code": f"F-{issue.id[:4].upper()}",
        "chat_id": f"{SYSTEM_PREFIX}{issue.id}",
        "check": check,
        "title": issue.title,
        "status": issue.status,
        "count": issue.count,
        "models": list(issue.models or []),
        "regressed": bool(issue.regressed),
        "unseen": issue.status == OPEN and issue.seen_at is None,
        "first_seen": _iso(issue.first_seen),
        "last_seen": _iso(issue.last_seen),
    }


def list_issues(db: Session, status: Optional[str] = None) -> list[dict[str, Any]]:
    stmt = select(QualityIssue).order_by(QualityIssue.last_seen.desc())
    if status:
        stmt = stmt.where(QualityIssue.status == status)
    return [issue_out(i) for i in db.scalars(stmt)]


def turn_out(turn: QualityTurn) -> dict[str, Any]:
    return {
        "run_id": turn.run_id,
        "conversation": turn.conversation,
        "source": turn.source,
        "model": turn.model,
        "skill": turn.skill,
        "prompt": turn.prompt,
        "answer": turn.answer,
        "stopped": turn.stopped,
        "error": turn.error,
        "steps": list(turn.steps or []),
        "info": dict(turn.info or {}),
        "created_at": _iso(turn.created_at),
    }


def hits(db: Session, issue_id: str, limit: int = 5) -> list[dict[str, Any]]:
    """The latest turns of an issue, each with the user's reason and note if any."""
    flags = db.scalars(
        select(QualityFlag)
        .where(QualityFlag.issue_id == issue_id)
        .order_by(QualityFlag.created_at.desc())
    )
    grouped: dict[str, dict[str, Any]] = {}
    for f in flags:
        row = grouped.setdefault(
            f.run_id or f.id,
            {"run_id": f.run_id, "message_id": None, "reason": None, "note": None}
            | {"flagged": False, "at": _iso(f.created_at)},
        )
        if f.surface != CHECK:
            row.update(message_id=f.message_id, reason=f.reason, note=f.note, flagged=True)
    # The user's own flags say most; they come first and are never cut off by checks.
    rows = sorted(grouped.values(), key=lambda r: not r["flagged"])[:limit]
    for row in rows:
        turn = db.get(QualityTurn, row["run_id"]) if row["run_id"] else None
        row["turn"] = turn_out(turn) if turn is not None else None
    return rows


def _fence(text: str) -> str:
    """A code fence *text* cannot close."""
    longest = max((len(m) for m in re.findall(r"`{3,}", text)), default=2)
    mark = "`" * (longest + 1)
    return f"{mark}\n{text}\n{mark}"


def brief(db: Session, issue_id: str, *, turns: int = 3, limit: int = 0) -> str:
    """The issue as Markdown, with its evidence word for word."""
    issue = get(db, issue_id)
    out = issue_out(issue)
    found = "the user" if out["check"] == "user" else f"check `{issue.fingerprint}`"
    lines = [
        f"# {out['code']}: {issue.title}",
        "",
        f"- Found by: {found}",
        f"- Seen: {issue.count}x, first {out['first_seen']}, last {out['last_seen']}",
        f"- Models: {', '.join(out['models']) or 'unknown'}",
        f"- Status: {issue.status}{' (came back after a fix)' if issue.regressed else ''}",
    ]
    for n, hit in enumerate(hits(db, issue_id, limit=turns), 1):
        lines += ["", f"## Turn {n} ({hit['at']})"]
        if hit["flagged"]:
            said = REASONS.get(hit["reason"] or "", "flagged")
            lines += ["", f"The user said: {said}{'. ' + hit['note'] if hit['note'] else ''}"]
        turn = hit["turn"]
        if turn is None:
            lines += ["", "No evidence was kept for this turn."]
            continue
        info = json.dumps(turn["info"], ensure_ascii=False)
        lines += [
            "",
            f"Source {turn['source']}, model {turn['model']}, skill {turn['skill']}, {info}",
        ]
        lines += ["", "Prompt:", _fence(turn["prompt"] or "")]
        for i, step in enumerate(turn["steps"], 1):
            if step["kind"] == "final":
                continue
            lines += [
                "",
                f"Step {i} ({step['kind']}):",
                _fence(step.get("raw") or step.get("nudge") or ""),
            ]
            for call in step.get("calls") or []:
                lines += [
                    f"`{call['tool']}` returned {call['returncode']}:",
                    _fence(call["output"]),
                ]
        lines += ["", "Answer:", _fence(turn["answer"] or "(empty)")]
        if turn["error"]:
            lines += ["", "Error:", _fence(turn["error"])]
    text = "\n".join(lines) + "\n"
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + "\n… (cut)\n"
    return text


def message_marks(db: Session, rows: list[tuple[str, Optional[str]]]) -> dict[str, dict[str, Any]]:
    """``{message id: mark}`` for ``(message id, run id)`` pairs with a flag or a hit."""
    ids = [m for m, _ in rows]
    runs = {r: m for m, r in rows if r}
    if not ids:
        return {}
    flags = db.scalars(
        select(QualityFlag).where(
            QualityFlag.message_id.in_(ids) | QualityFlag.run_id.in_(list(runs))
        )
    )
    out: dict[str, dict[str, Any]] = {}
    for f in flags:
        message = f.message_id or runs.get(f.run_id or "")
        by_user = f.surface != CHECK
        if message is None or (message in out and not by_user):
            continue
        out[message] = {
            "issue_id": f.issue_id,
            "chat_id": f"{SYSTEM_PREFIX}{f.issue_id}",
            "by_user": by_user,
            "reason": f.reason,
            "note": f.note,
        }
    return out
