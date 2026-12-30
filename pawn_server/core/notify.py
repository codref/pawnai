"""Outbound coworker notifications: vault is always written by the caller.

Matrix uses the existing queue producer. ntfy is optional.
"""

from __future__ import annotations

import asyncio
import logging
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)


async def notify(
    cfg: Any,
    *,
    kind: str,
    text: str,
    link: str = "",
    item_id: str = "",
) -> bool:
    """Deliver *text* with links to its content (``notify_links``).

    *link* is a vault key or a web address. Failures are recorded and do not raise.

    Returns whether at least one configured channel (Matrix, ntfy) took it.
    """
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415
    from pawn_server.core import notify_links  # noqa: PLC0415

    matrix = _matrix_configured(cfg)
    links = await asyncio.to_thread(
        notify_links.links_for, cfg, kind=kind, link=link, item_id=item_id, drop=matrix
    )
    outcome = "sent"
    error: Optional[str] = None
    delivered = False
    try:
        if matrix:
            body = "\n".join(part for part in (text, links.markdown()) if part)
            await _matrix(cfg, kind=kind, text=body, item_id=item_id, link=link)
            delivered = True
    except Exception as exc:
        outcome = "matrix_failed"
        error = str(exc)
        logger.warning("coworker matrix notify failed: %s", exc)
        await asyncio.to_thread(notify_links.withdraw, cfg, links)
    # The ntfy server may be someone else's: it never sees a dead drop.
    ntfy_link = links.portal or links.page
    ntfy_error = _ntfy(
        cfg, text=f"{text}\nOpen: {ntfy_link}" if ntfy_link else text, link=ntfy_link
    )
    if ntfy_error:
        error = (error + "; " if error else "") + ntfy_error
        if outcome == "sent":
            outcome = "ntfy_failed"
    elif _ntfy_configured(cfg):
        delivered = True
    try:
        itemdb.record_decision(
            cfg.db_dsn,
            event_kind="notify",
            policy_decision="allow",
            event_id=item_id or None,
            proposed_action=kind,
            outcome=outcome,
            error=error,
        )
    except Exception as exc:
        logger.debug("notify audit skipped: %s", exc)
    return delivered


def _ntfy_configured(cfg: Any) -> bool:
    notify_cfg = getattr(cfg.coworker, "notify", None)
    base = (getattr(notify_cfg, "ntfy_url", "") or "").rstrip("/")
    return bool(base and getattr(notify_cfg, "topic", ""))


def _matrix_target(cfg: Any) -> str:
    return getattr(cfg.coworker, "matrix_target", None) or "matrix"


def _matrix_configured(cfg: Any) -> bool:
    return _matrix_target(cfg) in (getattr(cfg, "queue_producers", None) or {})


async def _matrix(cfg: Any, *, kind: str, text: str, item_id: str, link: str) -> None:
    """Queue the Matrix message."""
    from pawn_agent.tools.push_queue_message import push_queue_message_impl  # noqa: PLC0415

    receipt = await push_queue_message_impl(
        cfg,
        target=_matrix_target(cfg),
        command="notify",
        payload={"text": text, "kind": kind, "item_id": item_id, "task_key": link},
    )
    if str(receipt).startswith("Error"):
        raise RuntimeError(receipt)


def _ntfy(cfg: Any, *, text: str, link: str) -> Optional[str]:
    notify_cfg = getattr(cfg.coworker, "notify", None)
    base = (getattr(notify_cfg, "ntfy_url", "") or "").rstrip("/")
    topic = getattr(notify_cfg, "topic", "") or ""
    if not _ntfy_configured(cfg):
        return None
    url = f"{base}/{topic}"
    headers = {"Title": "Pawn", "Content-Type": "text/plain"}
    token = getattr(notify_cfg, "token", "") or ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if link:
        headers["Click"] = link
    request = urllib.request.Request(url, data=text.encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status >= 300:
                return f"ntfy status {response.status}"
    except OSError as exc:  # URLError, and timeouts while reading
        return f"ntfy: {exc}"
    return None
