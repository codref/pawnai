"""List diarization sessions (``sessions_list`` CliTool)."""

from __future__ import annotations

from pawn_agent.core.session_candidates import SessionCandidate, render_session_catalog
from pawn_agent.utils.config import AgentConfig


def list_session_candidates_impl(
    cfg: AgentConfig,
    name_filter: str = "",
    limit: int = 10,
    *,
    include_trashed: bool = False,
) -> list[SessionCandidate]:
    """Return structured conversation session candidates from the database.

    Sessions in the trash (``session_meta.deleted_at``) are left out unless
    *include_trashed*. A user title (``session_meta.title``) wins over the
    analysis title.
    """
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from pawn_agent.core.session_lifecycle import meta_for, trashed_ids
    from pawn_agent.utils.db import SessionAnalysis, TranscriptionSegment, get_engine

    name_filter_clean = name_filter.strip()
    hidden = set() if include_trashed else trashed_ids(cfg.db_dsn)

    stmt = (
        select(
            TranscriptionSegment.session_id,
            func.count(TranscriptionSegment.id).label("segments"),
            func.min(TranscriptionSegment.start_time).label("first_start"),
            func.max(TranscriptionSegment.end_time).label("last_end"),
            func.min(TranscriptionSegment.created_at).label("created_at"),
            func.max(TranscriptionSegment.created_at).label("updated_at"),
        )
        .where(TranscriptionSegment.session_id.is_not(None))
        .group_by(TranscriptionSegment.session_id)
        .order_by(func.max(TranscriptionSegment.created_at).desc())
    )

    if name_filter_clean:
        stmt = stmt.where(TranscriptionSegment.session_id.ilike(f"%{name_filter_clean}%"))
    if hidden:
        stmt = stmt.where(TranscriptionSegment.session_id.not_in(sorted(hidden)))

    stmt = stmt.limit(limit)

    with Session(get_engine(cfg.db_dsn)) as db:
        rows = db.execute(stmt).all()
        session_ids = [str(row.session_id) for row in rows if row.session_id]
        analyses_by_session: dict[str, SessionAnalysis] = {}
        if session_ids:
            analysis_rows = db.scalars(
                select(SessionAnalysis)
                .where(SessionAnalysis.session_id.in_(session_ids))
                .order_by(SessionAnalysis.session_id, SessionAnalysis.analyzed_at.desc())
            ).all()
            for analysis in analysis_rows:
                if analysis.session_id and analysis.session_id not in analyses_by_session:
                    analyses_by_session[str(analysis.session_id)] = analysis
    metas = meta_for(cfg.db_dsn, session_ids)

    candidates: list[SessionCandidate] = []
    for row in rows:
        if not row.session_id:
            continue
        session_id = str(row.session_id)
        duration_s = (row.last_end or 0.0) - (row.first_start or 0.0)
        analysis = analyses_by_session.get(session_id)
        updated_at = getattr(row, "updated_at", None) or getattr(row, "last_updated", None)
        candidates.append(
            SessionCandidate(
                session_id=session_id,
                title=(metas.get(session_id) or {}).get("title")
                or (analysis.title if analysis else None),
                updated_at=updated_at,
                created_at=getattr(row, "created_at", None),
                summary=analysis.summary if analysis else None,
                segments=int(row.segments) if row.segments is not None else None,
                duration_seconds=duration_s,
            )
        )
    return candidates


def list_sessions_impl(cfg: AgentConfig, name_filter: str = "", limit: int = 10) -> str:
    """List conversation sessions as a human-readable catalog string."""
    try:
        candidates = list_session_candidates_impl(cfg, name_filter=name_filter, limit=limit)
        if not candidates:
            if name_filter.strip():
                return f"No sessions found matching '{name_filter.strip()}'."
            return "No sessions found in the database."
        return render_session_catalog(candidates)

    except Exception as exc:
        return f"Error listing sessions: {exc}"
