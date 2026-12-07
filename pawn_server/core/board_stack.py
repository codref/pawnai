"""Stack restated evidence on a board (docs/plans/BOARDS_V2.md, phase 0).

The same point raised in several meetings becomes several observations, and
each one used to be its own scrap card. At display time, scrap cards that say
nearly the same thing (cosine similarity at or above :data:`SIMILARITY`) *and*
share a speaker or a string to the same card fold into one card. The card
keeps the others under ``meta.stack`` and shows the count; their strings move
to it. Nothing is stored: cut a stack's string or hide its card and the rest
behave as before.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np

SIMILARITY = 0.8


def _unit(vec: Any) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm else None


def _neighbours(nid: str, edges: Iterable[dict[str, Any]]) -> set[str]:
    out = set()
    for e in edges:
        if e["from"] == nid:
            out.add(e["to"])
        elif e["to"] == nid:
            out.add(e["from"])
    return out


def stack_scraps(
    nodes: dict[str, dict[str, Any]],
    edges: dict[str, dict[str, Any]],
    vectors: dict[str, Any],
    *,
    keep: Iterable[str] = (),
    similarity: float = SIMILARITY,
) -> dict[str, str]:
    """Fold near-duplicate scrap cards in place; return ``{folded id: head id}``.

    *vectors* maps a scrap node id to its embedding. Cards in *keep* (the focus,
    explicit pins) are never folded under another card, though others may fold
    under them. The head of a stack is the card with the most strings, then the
    most recent (first seen).
    """
    keep = set(keep)
    edge_list = list(edges.values())
    scraps = [
        nid
        for nid, n in nodes.items()
        if n.get("kind") == "scrap"
        and not n.get("proposed")
        and _unit(vectors.get(nid)) is not None
    ]
    if len(scraps) < 2:
        return {}
    links = {nid: _neighbours(nid, edge_list) for nid in scraps}
    order = sorted(scraps, key=lambda nid: (nid not in keep, -len(links[nid])))
    units = {nid: _unit(vectors[nid]) for nid in scraps}
    heads: list[str] = []
    aliases: dict[str, str] = {}
    for nid in order:
        meta = nodes[nid].get("meta") or {}
        home = None
        if nid not in keep:
            for head in heads:
                if float(units[nid] @ units[head]) < similarity:
                    continue
                hmeta = nodes[head].get("meta") or {}
                same_speaker = bool(meta.get("speaker")) and meta.get("speaker") == hmeta.get(
                    "speaker"
                )
                if same_speaker or links[nid] & links[head]:
                    home = head
                    break
        if home is None:
            heads.append(nid)
            continue
        aliases[nid] = home
        folded = nodes.pop(nid)
        fmeta = folded.get("meta") or {}
        stack = nodes[home].setdefault("meta", {}).setdefault("stack", [])
        stack.append(
            {
                "id": nid,
                "title": folded.get("title") or "",
                "quote": folded.get("quote"),
                "speaker": fmeta.get("speaker"),
                "source_ref": fmeta.get("source_ref"),
                "start_sec": fmeta.get("start_sec"),
                "why": fmeta.get("why"),
            }
        )
        if fmeta.get("new"):
            nodes[home]["meta"]["new"] = True
        links[home] |= links[nid]
    if not aliases:
        return {}
    # Strings of folded cards move to their head; a duplicate string is dropped.
    seen = set()
    for eid, e in list(edges.items()):
        frm, to = aliases.get(e["from"], e["from"]), aliases.get(e["to"], e["to"])
        if frm == to or (frm, to, e.get("role")) in seen:
            edges.pop(eid)
            continue
        seen.add((frm, to, e.get("role")))
        e["from"], e["to"] = frm, to
    for head in {h for h in aliases.values()}:
        meta = nodes[head]["meta"]
        sources = {meta.get("source_ref")} | {s.get("source_ref") for s in meta["stack"]}
        speakers = {meta.get("speaker")} | {s.get("speaker") for s in meta["stack"]}
        meta["stack_sources"] = len({s for s in sources if s})
        meta["stack_speakers"] = len({s for s in speakers if s})
    return aliases


def remap(items: list[dict[str, Any]], aliases: dict[str, str]) -> list[dict[str, Any]]:
    """Point ghost strings (suggestions, proposals) at stack heads; drop loops and repeats."""
    out, seen = [], set()
    for s in items:
        frm, to = aliases.get(s.get("from"), s.get("from")), aliases.get(s.get("to"), s.get("to"))
        if frm is not None and frm == to:
            continue
        key = (frm, to, s.get("role"))
        if "from" in s and key in seen:
            continue
        seen.add(key)
        out.append({**s, "from": frm, "to": to} if "from" in s else s)
    return out
