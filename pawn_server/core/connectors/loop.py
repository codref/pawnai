"""``connectors.outlook.sync_cron`` loop inside ``pawn-server serve``.

Runs :func:`calendar_sync.sync` on the cron (``coworker.timezone``). A tick
with no browser lending connectors is skipped quietly: the user's browser is
simply closed.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


def _zone(cfg: Any) -> ZoneInfo:
    name = getattr(getattr(cfg, "coworker", None), "timezone", "") or "UTC"
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return ZoneInfo("UTC")


def next_fire(cfg: Any, after: Optional[datetime] = None) -> Optional[datetime]:
    from pawn_server.core.coworker_worker import _next_fire  # noqa: PLC0415

    expr = (cfg.connectors.outlook.sync_cron or "").strip()
    if not expr or not cfg.connectors.enabled:
        return None
    try:
        return _next_fire(expr, after or datetime.now(timezone.utc), _zone(cfg))
    except Exception as exc:  # noqa: BLE001 - bad cron expression
        logger.warning("calendar sync: bad cron %r: %s", expr, exc)
        return None


async def run_calendar_sync_loop(cfg: Any) -> None:
    from pawn_agent.core import worker_status  # noqa: PLC0415
    from pawn_server.core.connectors import ConnectorError, calendar_sync  # noqa: PLC0415

    nxt = next_fire(cfg)
    if nxt is None:
        return
    worker_status.started("calendar_sync", cron=cfg.connectors.outlook.sync_cron, next_fire=nxt)
    try:
        while nxt is not None:
            now = datetime.now(timezone.utc)
            if now < nxt:
                await asyncio.sleep(min(60.0, (nxt - now).total_seconds()))
                continue
            try:
                report = await asyncio.to_thread(calendar_sync.sync, cfg)
                summary = (
                    f"{report['fetched']} events, +{len(report['added'])} "
                    f"~{len(report['updated'])} x{len(report['cancelled'])}"
                )
                worker_status.tick("calendar_sync", last_result=summary)
            except ConnectorError as exc:
                worker_status.tick("calendar_sync", last_result=f"skipped: {str(exc)[:200]}")
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                logger.error("calendar sync failed: %s", exc)
                worker_status.tick("calendar_sync", last_result="failed", error=str(exc)[:300])
            nxt = next_fire(cfg)
            worker_status.update("calendar_sync", next_fire=nxt)
    finally:
        worker_status.stopped("calendar_sync")
