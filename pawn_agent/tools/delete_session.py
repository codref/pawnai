"""Delete a diarization session (``session_delete`` CliTool).

By default the session goes to the trash (restorable for
``sessions.trash_days``); ``permanent=True`` purges it at once. See
``pawn_agent/core/session_lifecycle.py``.
"""

from __future__ import annotations

from pawn_agent.core import session_lifecycle as lc
from pawn_agent.utils.config import AgentConfig


def _check_confirm(session_id: str, confirm: str) -> str:
    session_id_clean = session_id.strip()
    confirm_clean = confirm.strip()
    if not session_id_clean:
        raise ValueError("session id must not be empty")
    if confirm_clean != session_id_clean:
        raise ValueError(
            f"confirmation mismatch: --confirm must exactly equal --session-id "
            f"({session_id_clean!r}); got {confirm_clean!r}"
        )
    return session_id_clean


def delete_session_impl(
    cfg: AgentConfig, session_id: str, confirm: str, *, permanent: bool = False
) -> str:
    """Trash (default) or permanently purge *session_id*.

    Requires *confirm* to equal *session_id* exactly (in-chat confirmation gate).
    """
    sid = _check_confirm(session_id, confirm)
    if not permanent:
        out = lc.trash_session(cfg, sid)
        purge_day = str(out.get("purge_after") or "")[:10]
        return (
            f"Moved session '{sid}' to the trash. It can be restored until {purge_day} "
            "(portal Sessions → Trash, or `pawn-server sessions trash restore`), "
            "then it is deleted for good."
        )
    report = lc.purge_session(cfg, sid)
    deleted = {k: v for k, v in report["deleted"].items() if v}
    if not deleted:
        return f"No matching rows for session '{sid}' (already gone or never stored)."
    parts = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in deleted.items())
    tail = f" Warnings: {'; '.join(report['errors'])}" if report["errors"] else ""
    return f"Permanently deleted session '{sid}': {parts}.{tail}"


def rename_session_impl(cfg: AgentConfig, session_id: str, title: str) -> str:
    """Set (or reset with an empty title) the display title of a session."""
    out = lc.set_title(cfg.db_dsn, session_id, title or None)
    if out.get("title"):
        return f"Session '{out['session_id']}' is now titled {out['title']!r}."
    return f"Session '{out['session_id']}' uses its automatic title again."
