"""Morning briefing, weekly review, and vault scan loop."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


def _zone(cfg: Any) -> ZoneInfo:
    name = getattr(cfg.coworker, "timezone", None) or "UTC"
    try:
        return ZoneInfo(name)
    except Exception:
        return ZoneInfo("UTC")


def _next_fire(expression: str, after: datetime, zone: ZoneInfo) -> Optional[datetime]:
    try:
        from croniter import croniter  # noqa: PLC0415
    except ImportError:
        logger.warning("croniter is not installed; coworker cron %s disabled", expression)
        return None
    local = after.astimezone(zone)
    nxt = croniter(expression, local).get_next(datetime)
    if nxt.tzinfo is None:
        nxt = nxt.replace(tzinfo=zone)
    return nxt.astimezone(timezone.utc)


async def run_briefing(cfg: Any, *, store: Any = None) -> None:
    """Un-snooze due items, rewrite the daily note, send one Matrix summary."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.core.coworker.loops import (  # noqa: PLC0415
        my_commitments,
        ownerless_decisions,
        recurring_questions,
        stale_threads,
        thread_dict,
    )
    from pawn_agent.core.coworker.pipeline import rewrite_today  # noqa: PLC0415
    from pawn_agent.utils.db import create_agent_run, update_agent_run  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.notify import notify  # noqa: PLC0415

    if store is None:
        store = vault_store_from_config(cfg)
    run_id = create_agent_run(
        cfg.db_dsn,
        source="coworker",
        command="briefing",
        prompt="morning briefing",
        session_id="coworker:daily",
        model=getattr(cfg, "chat_model_id", None) or "coworker",
    )
    update_agent_run(cfg.db_dsn, run_id, "running")
    try:
        woken = itemdb.unsnooze_due(cfg.db_dsn)
        rewrite_today(cfg, store)
        now = datetime.now(timezone.utc)
        items = itemdb.list_open_items(cfg.db_dsn)
        threads = [thread_dict(row) for row in itemdb.list_threads(cfg.db_dsn)]
        loops = []
        loops.extend(
            my_commitments(
                items,
                aliases=list(cfg.coworker.me or []),
                now=now,
                commitment_days=cfg.coworker.commitment_days,
            )
        )
        loops.extend(ownerless_decisions(items))
        loops.extend(recurring_questions(items))
        stale = stale_threads(threads, now=now, stale_days=cfg.coworker.stale_days)
        day = datetime.now(_zone(cfg)).date().isoformat()
        daily_key = f"{cfg.coworker.daily_dir.strip('/')}/{day}.md"
        provoking = _provocations_for(cfg, day)
        lines = [f"# {day}", ""]
        if provoking:
            from pawn_agent.core.emergence.provocations import render_section  # noqa: PLC0415

            lines.extend(render_section(provoking))
        checks = _checks_for(cfg, day)
        open_checks = [c for c in checks if c.get("status") == "planned"]
        carried = [c for c in open_checks if c.get("carried")]
        lines += ["## Checks"]
        if not open_checks:
            lines.append("_Nothing to check today._")
        for check in open_checks:
            note = (
                f" _(carried from {check['payload'].get('check_day')})_"
                if check.get("carried")
                else ""
            )
            lines.append(f"- [ ] {check.get('text')}{note}")
        lines.append("")
        quiet = pulse_alerts(items)
        if quiet:
            lines.extend(render_pulses(quiet))
        from pawn_server.core.library import brief_section  # noqa: PLC0415

        lines.extend(brief_section(cfg))
        try:
            from pawn_agent.core.coworker.admission import expired_since  # noqa: PLC0415

            expired = expired_since(cfg, now - timedelta(days=1))
        except Exception as exc:  # noqa: BLE001
            logger.debug("expired count skipped: %s", exc)
            expired = 0
        lines += [f"Unsnoozed: {woken}"]
        if expired:
            lines.append(
                f"Expired in the last day: {expired} untouched item(s) "
                "(Inbox → Expired brings any back)."
            )
        lines += ["", "## Open loops"]
        if not loops and not stale:
            lines.append("")
            lines.append("_Nothing stalled._")
        for item in loops:
            lines.append(f"- {item.get('kind')}: {item.get('text')}")
        for thread in stale:
            lines.append(f"- stale thread: {thread.get('name')}")
        lines.append("")
        store.write(daily_key, "\n".join(lines))
        await notify(
            cfg,
            kind="coworker_briefing",
            text=(
                f"Pawn morning note is ready ({len(loops)} open loops"
                + (f", {len(open_checks)} checks" if open_checks else "")
                + (f" ({len(carried)} carried over)" if carried else "")
                + (f", {len(provoking)} provocations" if provoking else "")
                + (f", {len(quiet)} pulse alerts" if quiet else "")
                + ")."
            ),
            link=cfg.coworker.today_path,
        )
        update_agent_run(cfg.db_dsn, run_id, "completed", response=daily_key)
    except Exception as exc:
        update_agent_run(cfg.db_dsn, run_id, "failed", error=str(exc))
        raise


def pulse_alerts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Open pulse Items that did not interrupt you, oldest first.

    Interrupting pulses already notified when they fired; the rest (alerts and
    pulse notices such as repairs or pauses) wait for the morning note.
    """
    rows = [i for i in items if i.get("kind") == "pulse" and not i.get("interrupt")]
    return sorted(rows, key=lambda i: i.get("created_at") or "")


def render_pulses(rows: list[dict[str, Any]], limit: int = 10) -> list[str]:
    lines = ["## Pulses"]
    for item in rows[:limit]:
        url = (item.get("payload") or {}).get("url")
        tail = f" — {url}" if url else ""
        lines.append(f"- {item.get('text')} `{item.get('short_id')}`{tail}")
    if len(rows) > limit:
        lines.append(f"- … and {len(rows) - limit} more in the Inbox")
    lines.append("")
    return lines


def _checks_for(cfg: Any, day: str) -> list[dict[str, Any]]:
    """Today's checklist (never raises)."""
    try:
        from pawn_agent.core.coworker.checks import checks_for_day  # noqa: PLC0415

        return checks_for_day(cfg.db_dsn, day, today=day)
    except Exception as exc:
        logger.warning("checks unavailable: %s", exc)
        return []


def _provocations_for(cfg: Any, day: str) -> list[dict[str, Any]]:
    """Today's provocations when the emergence layer is on (never raises)."""
    if not getattr(getattr(cfg, "emergence", None), "enabled", False):
        return []
    try:
        from pawn_agent.core.emergence.provocations import select_for_day  # noqa: PLC0415

        return select_for_day(cfg, day)
    except Exception as exc:
        logger.warning("provocations unavailable: %s", exc)
        return []


async def run_night_shift(cfg: Any) -> dict[str, Any]:
    """Run the emergence night jobs (subjects, ledger, reflection, dreaming)."""
    from pawn_agent.core.emergence.night import run_night  # noqa: PLC0415

    results = await run_night(cfg)
    logger.info("emergence night shift: %s", results)
    return results


async def run_weekly_review(cfg: Any, *, store: Any = None) -> str:
    """Write ``Pawn/Reviews/{week}.md`` and notify. Never edits Goals.md."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_agent.core.coworker.loops import (  # noqa: PLC0415
        my_commitments,
        ownerless_decisions,
        stale_threads,
        thread_dict,
    )
    from pawn_agent.core.coworker.review import render_review  # noqa: PLC0415
    from pawn_core.goals import load_goals_text  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.notify import notify  # noqa: PLC0415

    if store is None:
        store = vault_store_from_config(cfg)
    try:
        goals_text = store.read(cfg.coworker.goals_path)
    except Exception:
        goals_text = None
    goals = load_goals_text(goals_text)
    now = datetime.now(timezone.utc)
    items = itemdb.list_items(cfg.db_dsn, limit=400)
    threads = [thread_dict(row) for row in itemdb.list_threads(cfg.db_dsn)]
    week = datetime.now(_zone(cfg)).strftime("%G-W%V")
    themes = sorted(
        {
            item.get("text") or ""
            for item in items
            if not item.get("thread") and item.get("kind") != "schedule_proposal"
        }
    )[:12]
    body = render_review(
        week=week,
        goals=goals,
        items=items,
        stale=stale_threads(threads, now=now, stale_days=cfg.coworker.stale_days),
        commitments=my_commitments(
            items,
            aliases=list(cfg.coworker.me or []),
            now=now,
            commitment_days=cfg.coworker.commitment_days,
        ),
        ownerless=ownerless_decisions(items),
        themes=[theme for theme in themes if theme],
    )
    from pawn_agent.core.coworker import impact  # noqa: PLC0415

    body = body.rstrip("\n") + "\n" + "\n".join(impact.review_sections(cfg, items)) + "\n"
    key = f"{cfg.coworker.reviews_dir.strip('/')}/{week}.md"
    store.write(key, body)
    try:
        impact.sync_people_commitments(cfg, items, store=store)
    except Exception as exc:  # noqa: BLE001 - People notes are a side effect
        logger.warning("people commitments sync failed: %s", exc)
    await notify(cfg, kind="coworker_review", text=f"Pawn weekly review {week} is ready.", link=key)
    return key


async def start_coworker(cfg: Any) -> None:
    """Run briefings, the weekly review, and the vault scanner until cancelled."""
    if not cfg.coworker.enabled:
        logger.info("Coworker loop disabled in config")
        return
    zone = _zone(cfg)
    now = datetime.now(timezone.utc)
    next_briefing = _next_fire(cfg.coworker.briefing_cron, now, zone)
    next_weekly = _next_fire(cfg.coworker.weekly_cron, now, zone)
    emergence = getattr(cfg, "emergence", None)
    night_cron = str(getattr(emergence, "night_cron", "") or "")
    next_night = (
        _next_fire(night_cron, now, zone)
        if getattr(emergence, "enabled", False) and night_cron
        else None
    )
    logger.info(
        "Starting coworker loop | briefing=%s weekly=%s",
        next_briefing,
        next_weekly,
    )
    from pawn_agent.core import worker_status  # noqa: PLC0415

    worker_status.started(
        "coworker",
        timezone=str(zone),
        poll_interval_seconds=float(cfg.vault_watcher.poll_interval_seconds),
        crons={
            "briefing": cfg.coworker.briefing_cron,
            "weekly": cfg.coworker.weekly_cron,
            "night": night_cron if next_night is not None else None,
        },
        next={"briefing": next_briefing, "weekly": next_weekly, "night": next_night},
        last={},
    )
    last: dict[str, dict[str, Any]] = {}

    async def _fire(job: str, call: Any) -> None:
        t0 = datetime.now(timezone.utc)
        try:
            result = await call
            last[job] = {"at": t0, "ok": True, "result": _brief(result)}
        except Exception as exc:
            last[job] = {"at": t0, "ok": False, "result": str(exc) or type(exc).__name__}
            raise
        finally:
            worker_status.update("coworker", last=last)

    next_hygiene = datetime.now(timezone.utc)
    try:
        while True:
            now = datetime.now(timezone.utc)
            try:
                if next_briefing is not None and now >= next_briefing:
                    next_briefing = _next_fire(cfg.coworker.briefing_cron, now, zone)
                    await _fire("briefing", run_briefing(cfg))
                if next_weekly is not None and now >= next_weekly:
                    next_weekly = _next_fire(cfg.coworker.weekly_cron, now, zone)
                    await _fire("weekly", run_weekly_review(cfg))
                if next_night is not None and now >= next_night:
                    next_night = _next_fire(night_cron, now, zone)
                    await _fire("night", run_night_shift(cfg))
                if now >= next_hygiene:
                    next_hygiene = now + timedelta(minutes=10)
                    from pawn_agent.core.coworker.admission import (  # noqa: PLC0415
                        close_stale_proposals,
                    )

                    stale = await asyncio.to_thread(close_stale_proposals, cfg)
                    if stale:
                        logger.info("coworker: closed %s stale schedule proposal item(s)", stale)
                    from pawn_agent.core.coworker.admission import expire_due  # noqa: PLC0415

                    expired = await asyncio.to_thread(expire_due, cfg)
                    if expired:
                        logger.info("coworker: %s untouched item(s) expired", expired)
                from pawn_server.core.vault_scanner import run_vault_scanner_tick  # noqa: PLC0415

                stats = await run_vault_scanner_tick(cfg)
                if any(stats.values()):
                    logger.info("coworker scan %s", stats)
                worker_status.tick(
                    "coworker",
                    next={"briefing": next_briefing, "weekly": next_weekly, "night": next_night},
                    last_scan=stats,
                )
            except Exception as exc:
                logger.error("coworker tick failed: %s", exc, exc_info=True)
                worker_status.tick(
                    "coworker",
                    next={"briefing": next_briefing, "weekly": next_weekly, "night": next_night},
                    error=str(exc) or type(exc).__name__,
                )
            await asyncio.sleep(float(cfg.vault_watcher.poll_interval_seconds))
    except asyncio.CancelledError:
        logger.info("Coworker loop cancelled")
        raise
    finally:
        worker_status.stopped("coworker")


def _brief(result: Any) -> Any:
    """A short, JSON-safe summary of a cron job's return value."""
    if result is None or isinstance(result, (bool, int, float)):
        return result
    if isinstance(result, dict):
        return {
            str(k): (v if isinstance(v, (bool, int, float)) else str(v)[:200])
            for k, v in result.items()
        }
    return str(result)[:200]
