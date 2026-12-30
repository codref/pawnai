"""Links put into outbound notifications (docs/SHARING.md, "Notifications").

Every message can carry a portal link, which opens the exact item or note, and
a dead drop: a read-only page that needs no login. Without a public address
(``sharing.public_url``) a message has no links.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from pawn_server.core import shares

logger = logging.getLogger(__name__)

#: What gets a dead drop. Call alerts and reminders are short-lived: portal link only.
DROP_KINDS = frozenset(
    {"coworker_item", "coworker_briefing", "coworker_review", "pulse", "vault_review"}
)
ORIGIN = "notify"
_UNITS = {"m": "minute", "h": "hour", "d": "day"}


@dataclass(frozen=True)
class Links:
    portal: str = ""
    page: str = ""  # the web page a pulse watches
    drop: str = ""
    drop_id: str = ""
    lifetime: str = ""

    def markdown(self) -> str:
        """One line for Matrix; ``<>`` keeps ``_`` in a token out of Markdown."""
        named = (
            (f"Read ({self.lifetime})", self.drop),
            ("Open in Pawn", self.portal),
            ("Page", self.page),
        )
        return " · ".join(f"[{label}](<{url}>)" for label, url in named if url)


def portal_link(cfg: Any, *, item_id: str = "", key: str = "") -> str:
    """The portal on an inbox item or a vault file; empty without an address."""
    base = shares.public_base(cfg)
    if not base:
        return ""
    if item_id:
        return f"{base}/portal/#/inbox?item={quote(item_id, safe='')}"
    if key:
        return f"{base}/portal/#/file?key={quote(key, safe='')}"
    return f"{base}/portal/"


def links_for(
    cfg: Any, *, kind: str, link: str = "", item_id: str = "", drop: bool = True
) -> Links:
    """Links for one message. *link* is a vault key or a web address.

    Blocking (database, vault). Never raises: the message matters more than its
    dead drop. ``drop=False`` when no channel can carry one.
    """
    web = link.startswith(("http://", "https://"))
    key = "" if web else link
    portal = portal_link(cfg, item_id=item_id, key=key)
    page = link if web else ""
    if not (drop and (item_id or key) and _wants_drop(cfg, kind)):
        return Links(portal=portal, page=page)
    try:
        url, drop_id, ttl = _create_drop(cfg, item_id=item_id, key=key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("no dead drop for %s notification: %s", kind, exc)
        return Links(portal=portal, page=page)
    return Links(portal=portal, page=page, drop=url, drop_id=drop_id, lifetime=_words(ttl))


def withdraw(cfg: Any, links: Links) -> None:
    """End the drop of a message nobody received."""
    if not links.drop_id:
        return
    try:
        shares.revoke(cfg, links.drop_id, reason="not delivered")
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not revoke undelivered drop %s: %s", links.drop_id, exc)


def _wants_drop(cfg: Any, kind: str) -> bool:
    return (
        kind in DROP_KINDS
        and shares.enabled(cfg)
        and bool(cfg.sharing.notify_drops)
        and bool(shares.public_base(cfg))
    )


def _create_drop(cfg: Any, *, item_id: str, key: str) -> tuple[str, str, str]:
    source = ("item", item_id) if item_id else ("file", key)
    # Nobody looks at this preview, so anything suspicious stays behind the login.
    warnings = shares.preview(cfg, *source, {})["warnings"]
    if warnings:
        raise shares.ShareError(" ".join(warnings))
    ttl = min(cfg.sharing.notify_ttl, cfg.sharing.max_ttl, key=shares.parse_ttl)
    made = shares.create(
        cfg,
        kind=source[0],
        ref=source[1],
        ttl=ttl,
        password_mode="none",
        options={"origin": ORIGIN},
    )
    return made["link"], made["share"]["id"], ttl


def _words(ttl: str) -> str:
    text = ttl.strip().lower()
    count = int(text[:-1])
    return f"{count} {_UNITS[text[-1]]}{'' if count == 1 else 's'}"
