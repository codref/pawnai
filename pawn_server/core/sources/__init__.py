"""Sources: save what a link points to (docs/plans/SOURCES.md).

A resolver turns a link into a :class:`Bundle` (the open copy behind it plus
its companions) without downloading anything; :mod:`.save` stores a bundle
in its destination. Links no resolver claims go to the reader as before.
"""

from __future__ import annotations

from typing import Any, Optional

from pawn_server.core import link_preview as lp
from pawn_server.core.sources import podcast
from pawn_server.core.sources.bundle import Asset, Bundle, SourceError

__all__ = [
    "Asset",
    "Bundle",
    "SourceError",
    "claims",
    "resolve",
    "resolve_podcast",
    "resolver_for",
]

#: Resolvers in the order they are tried; the reader is the implicit fallback.
RESOLVERS = (podcast,)
CACHE = lp.PreviewCache(size=200, ttl_s=900.0)


def enabled(cfg: Any) -> bool:
    return bool(getattr(getattr(cfg, "sources", None), "enabled", True))


def resolver_for(url: str) -> Optional[Any]:
    return next((r for r in RESOLVERS if r.matches(url or "")), None)


def claims(url: str, cfg: Any) -> Optional[str]:
    """Name of the resolver that handles ``url`` (None: the reader does)."""
    if not enabled(cfg):
        return None
    found = resolver_for(url)
    return found.NAME if found else None


def resolve(
    url: str,
    cfg: Any,
    *,
    fresh: bool = False,
    guid: str = "",
    feed_url: str = "",
    session: Any = None,
) -> Bundle:
    """The bundle for ``url`` (cached 15 minutes). ``guid`` + ``feed_url``
    pick one of the candidates an earlier resolve returned."""
    if not enabled(cfg):
        raise SourceError("sources are off (sources.enabled)")
    url = (url or "").strip()
    # A pick (guid + feed) names a podcast episode whatever its feed URL looks like.
    found = resolver_for(url) or (podcast if guid and feed_url else None)
    if found is None:
        raise SourceError("no resolver handles this link; save it as an article instead")
    try:
        lp.check_url(url, allow_private=bool(cfg.portal.link_preview.allow_private))
    except lp.PreviewError as exc:
        raise SourceError(str(exc)) from exc
    key = (f"{url}\n{guid}\n{feed_url}", "source")
    hit = None if fresh else CACHE.get(key)
    if hit is not None:
        return Bundle.from_dict(hit)
    bundle = found.resolve(url, cfg, session=session, guid=guid, feed_url=feed_url)
    _mark_saved(cfg, bundle)
    CACHE.put(key, bundle.to_dict())
    return bundle


def resolve_podcast(show: str, episode: str, cfg: Any, *, session: Any = None) -> Bundle:
    """The bundle for a podcast named in words: no link needed. ``episode`` is
    a number, a title, or ``latest`` (also when empty)."""
    if not enabled(cfg):
        raise SourceError("sources are off (sources.enabled)")
    bundle = podcast.resolve_name(show, episode, cfg, session=session)
    _mark_saved(cfg, bundle)
    return bundle


def _mark_saved(cfg: Any, bundle: Bundle) -> None:
    """``meta.saved_item_id`` when the library already has this identity."""
    if not bundle.identity:
        return
    try:
        from pawn_server.core import library  # noqa: PLC0415

        item = library.find_exact_url(cfg, bundle.identity)
    except Exception:  # noqa: BLE001 — no DB in some callers
        return
    if item:
        bundle.meta["saved_item_id"] = item["id"]
