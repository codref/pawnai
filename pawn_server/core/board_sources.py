"""Board Sources: which sites a shift may read (docs/plans/BOARDS_V2.md, phase 4).

Web access is open by default. Rules come from two places and add up:
``boards.shift.domains`` (global) and the board's own ``portal_boards.sources``
(``{mode, allow, deny}``). ``deny`` always wins; in ``allow_only`` mode (the
board's or the global one) a page must match an ``allow`` host. A host rule
matches the host and its subdomains (``example.com`` covers ``www.example.com``).

The rules go into the research prompt and every page the browser opened is
checked against them afterwards: a page on a refused host is logged and never
becomes a card. (The browser itself is not blocked, so a refused page may have
been loaded; it is just not used.)

One-click rules from the log: :func:`deny_host` ("Never read this site for this
board") and :func:`allow_only_from_reads` ("Only these sources from now on",
from the hosts of the web cards still on the wall). Both are logged as
``sources`` and undoable.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

from sqlalchemy import select

from pawn_server.core import board_ledger as ledger
from pawn_server.core.brainmap import BrainmapError

MODES = ("open", "allow_only")
_HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")


def host_of(url: str) -> str:
    """``https://www.Example.com/x`` → ``example.com`` (no ``www.``, lower case)."""
    raw = (url or "").strip()
    if "://" not in raw:
        raw = "https://" + raw
    try:
        host = (urlsplit(raw).hostname or "").lower()
    except ValueError:
        return ""
    return host.removeprefix("www.")


def clean_host(value: str) -> str:
    host = host_of(value) if ("/" in value or ":" in value) else value.strip().lower()
    host = host.removeprefix("www.").strip(".")
    return host if _HOST_RE.match(host) else ""


def clean(sources: Optional[dict[str, Any]]) -> dict[str, Any]:
    """A sources dict with a known mode and clean, unique host lists."""
    src = dict(sources or {})
    mode = src.get("mode") if src.get("mode") in MODES else "open"

    def hosts(values: Any) -> list[str]:
        out = [clean_host(str(v)) for v in (values or []) if str(v).strip()]
        return list(dict.fromkeys(h for h in out if h))[:200]

    return {"mode": mode, "allow": hosts(src.get("allow")), "deny": hosts(src.get("deny"))}


def _matches(host: str, rules: Iterable[str]) -> bool:
    return any(host == r or host.endswith("." + r) for r in rules)


def effective(cfg: Any, board: dict[str, Any]) -> dict[str, Any]:
    """The global and the board's rules together."""
    from pawn_server.core.board_shift import _bc  # noqa: PLC0415

    g = clean(_bc(cfg).shift.domains.model_dump())
    b = clean(board.get("sources"))
    allow_only = "allow_only" in (g["mode"], b["mode"])
    # In allow_only, the board's own list narrows the global one when it has one.
    allow = b["allow"] if b["mode"] == "allow_only" and b["allow"] else g["allow"] + b["allow"]
    return {
        "mode": "allow_only" if allow_only else "open",
        "allow": list(dict.fromkeys(allow)),
        "deny": list(dict.fromkeys(g["deny"] + b["deny"])),
    }


def allowed(rules: dict[str, Any], url: str) -> bool:
    host = host_of(url)
    if not host or not url.lower().startswith(("http://", "https://")):
        return False
    if _matches(host, rules.get("deny") or []):
        return False
    if rules.get("mode") == "allow_only":
        return _matches(host, rules.get("allow") or [])
    return True


def describe(rules: dict[str, Any]) -> str:
    """One line for the research prompt."""
    parts = []
    if rules.get("mode") == "allow_only":
        parts.append("Read only these sites: " + ", ".join(rules.get("allow") or ["(none)"]))
    if rules.get("deny"):
        parts.append("Never read these sites: " + ", ".join(rules["deny"]))
    return ". ".join(parts) or "Any site is fine."


def set_sources(
    dsn: str,
    name: str,
    sources: dict[str, Any],
    *,
    actor: str = "user",
    why: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    """Replace the board's Sources (logged, undoable)."""
    from pawn_server.core import boards  # noqa: PLC0415

    new = clean(sources)
    m = boards._models()
    with ledger._session(dsn) as db:
        row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == name))
        if row is None:
            raise BrainmapError("No such board.", 404)
        old = clean(row.sources)
        if old == new:
            return boards.board_out(row, db)
        row.sources = new
        row.updated_at = boards._now()
        ledger.log(
            dsn,
            name,
            "sources",
            actor=actor,
            target_ref="board",
            before={"sources": old},
            after={"sources": new},
            why=why,
            shift_id=shift_id,
            db=db,
        )
        db.flush()
        return boards.board_out(row, db)


def deny_host(dsn: str, name: str, url_or_host: str) -> dict[str, Any]:
    from pawn_server.core import boards  # noqa: PLC0415

    host = clean_host(url_or_host)
    if not host:
        raise BrainmapError("That is not a site.")
    src = clean(boards.get_board(dsn, name).get("sources"))
    src["deny"] = [*src["deny"], host]
    src["allow"] = [h for h in src["allow"] if h != host]
    return set_sources(dsn, name, src, why=f"never read {host} for this board")


def board_hosts(dsn: str, name: str) -> list[str]:
    """Hosts of the web cards still on the board (placed or merged)."""
    from pawn_server.core import board_web  # noqa: PLC0415

    refs = [
        e["ref"][5:]
        for e in ledger.entries(dsn, name, states=["placed", "merged"])
        if e["ref"].startswith("read:")
    ]
    hosts = [r["host"] for r in board_web.reads_by_id(dsn, refs).values()]
    return list(dict.fromkeys(h for h in hosts if h))


def allow_only_from_reads(dsn: str, name: str) -> dict[str, Any]:
    hosts = board_hosts(dsn, name)
    if not hosts:
        raise BrainmapError("No web evidence on this board yet: nothing to keep.", 409)
    from pawn_server.core import boards  # noqa: PLC0415

    src = clean(boards.get_board(dsn, name).get("sources"))
    return set_sources(
        dsn,
        name,
        {"mode": "allow_only", "allow": hosts, "deny": src["deny"]},
        why=f"only these sources from now on: {', '.join(hosts[:6])}",
    )
