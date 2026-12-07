"""``backup.cron`` loop inside ``pawn-server serve`` (docs/BACKUP.md)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


def backup_zone(cfg: Any) -> ZoneInfo:
    name = cfg.backup.timezone or cfg.agent_scheduler.default_timezone or "UTC"
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return ZoneInfo("UTC")


def next_fire(cfg: Any, after: Optional[datetime] = None) -> Optional[datetime]:
    from pawn_server.core.coworker_worker import _next_fire  # noqa: PLC0415

    expr = (cfg.backup.cron or "").strip()
    if not expr:
        return None
    try:
        return _next_fire(expr, after or datetime.now(timezone.utc), backup_zone(cfg))
    except Exception as exc:  # noqa: BLE001 - bad cron expression
        logger.warning("backup: bad cron %r: %s", expr, exc)
        return None


async def run_backup_loop(cfg: Any) -> None:
    from pawn_agent.core import worker_status  # noqa: PLC0415
    from pawn_server.core.backup.run import BackupBusy, run_backup  # noqa: PLC0415

    nxt = next_fire(cfg)
    worker_status.started("backup", cron=cfg.backup.cron, next_fire=nxt)
    if nxt is None:
        logger.warning("backup: no valid backup.cron; loop idle")
    try:
        while nxt is not None:
            now = datetime.now(timezone.utc)
            if now < nxt:
                await asyncio.sleep(min(60.0, (nxt - now).total_seconds()))
                continue
            try:
                result = await asyncio.to_thread(run_backup, cfg, "cron")
                logger.info("backup written: %s (%s bytes)", result["path"], result["size_bytes"])
                worker_status.tick("backup", last_result="ok")
            except BackupBusy:
                worker_status.tick("backup", last_result="skipped: already running")
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                logger.error("backup failed: %s", exc)
                worker_status.tick("backup", last_result="failed", error=str(exc)[:300])
            nxt = next_fire(cfg)
            worker_status.update("backup", next_fire=nxt)
    finally:
        worker_status.stopped("backup")
