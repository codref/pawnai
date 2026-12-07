"""Impact view, outside the portal (inbox v2 phase 4).

What other people committed that affects the user, for the weekly review
and the managed ``## Commitments to you`` section of People notes. The data
is :func:`admission.others_commitments` (Watch, reminded and tracked items).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pawn_agent.core.coworker import admission

logger = logging.getLogger(__name__)


def commitment_line(item: dict[str, Any], *, owner: bool = True) -> str:
    """``Paul: send the deck (due 2026-12-10, Q1 planning) [ab12]``"""
    text = " ".join(str(item.get("text") or "").split())
    bits = []
    due = str(item.get("due") or "").strip()
    if due:
        bits.append(f"due {due}")
    thread = str(item.get("thread") or "").strip()
    if thread:
        bits.append(thread)
    payload = item.get("payload") or {}
    if payload.get("tracked_subject"):
        bits.append("tracked")
    elif payload.get("reminded"):
        bits.append(f"reminder {payload.get('check_day') or ''}".strip())
    tail = f" ({', '.join(bits)})" if bits else ""
    who = f"{item.get('owner')}: " if owner and item.get("owner") else ""
    return f"{who}{text}{tail} [{item.get('short_id') or item.get('id')}]"


def review_sections(
    cfg: Any, items: list[dict[str, Any]], *, today: Optional[str] = None
) -> list[str]:
    """Weekly review lines: what others committed that affects you, and
    what of it is overdue."""
    found = admission.others_commitments(cfg, items, today=today)
    lines = ["", "## What others committed that affects you"]
    if not found["affecting"]:
        lines += ["", "_None._"]
    for item in sorted(
        found["affecting"], key=lambda i: (str(i.get("owner") or ""), str(i.get("due") or ""))
    ):
        lines.append(f"- {commitment_line(item)}")
    lines += ["", "## Overdue commitments from others"]
    if not found["overdue"]:
        lines += ["", "_None._"]
    for item in sorted(found["overdue"], key=lambda i: str(i.get("due") or "")):
        lines.append(f"- {commitment_line(item)}")
    return lines


def _matches(owner: str, note: Any) -> bool:
    names = [note.display_name, *note.aliases]
    return admission.is_me(owner, [n for n in names if n])


def sync_people_commitments(
    cfg: Any, items: list[dict[str, Any]], *, store: Any = None, today: Optional[str] = None
) -> int:
    """Rewrite ``## Commitments to you`` on every People note whose list
    changed (empty lists remove the section). Returns notes written."""
    from pawn_agent.core.people.notes import (  # noqa: PLC0415
        parse_person_note,
        people_dir,
        update_person_note,
    )
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    vault = store if store is not None else vault_store_from_config(cfg)
    affecting = admission.others_commitments(cfg, items, today=today)["affecting"]
    written = 0
    for key in vault.list(people_dir(cfg).rstrip("/") + "/"):
        try:
            note = parse_person_note(vault.read(key), key=key)
        except Exception:  # noqa: BLE001 - not a person note, or unreadable
            continue
        if note.me:
            continue
        mine = sorted(
            (i for i in affecting if _matches(str(i.get("owner") or ""), note)),
            key=lambda i: (str(i.get("due") or "9999"), str(i.get("text") or "")),
        )
        lines = [commitment_line(i, owner=False) for i in mine]
        if lines == note.commitments_to_you:
            continue
        try:
            update_person_note(
                cfg,
                speaker_id=note.speaker_id or key.rsplit("/", 1)[-1][:-3],
                commitments_to_you=lines,
                store=vault,
            )
            written += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("commitments to you: %s skipped: %s", key, exc)
    return written
