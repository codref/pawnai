"""Metadata stamped into Markdown notes when the portal saves them.

``stamp`` adds ``id``, ``title``, ``created``, ``updated`` and ``source`` to the
frontmatter by editing only those lines, so the user's own fields, their order
and their comments survive. The body is never touched. See docs/PORTAL.md#notes.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import yaml

from pawn_core.vault import normalize_vault_key

# Closing fence plus at most one blank line. ``splitHead`` in
# portal/src/lib/noteText.ts uses the same expression.
_HEAD_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n(?:[ \t]*\r?\n)?|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t#]*$")
_TITLE_MAX = 200


@dataclass
class Stamped:
    """Result of :func:`stamp`: ``content == front + content_without(head)``."""

    content: str
    # Frontmatter as stored (fences and trailing blank line included).
    front: str
    # The frontmatter prefix found in the submitted text ("" when none).
    head: str
    title: str


def split_head(text: str) -> tuple[str, str]:
    """``(frontmatter prefix, body)``; the two always concatenate to *text*."""
    m = _HEAD_RE.match(text)
    return (m.group(0), text[m.end() :]) if m else ("", text)


def auto_title(key: str, body: str) -> str:
    """The first heading when the note starts with one, else the file name."""
    for line in body.splitlines():
        if not line.strip():
            continue
        m = _HEADING_RE.match(line.strip())
        if m:
            return m.group(1).strip()[:_TITLE_MAX]
        break
    return normalize_vault_key(key).rsplit("/", 1)[-1].removesuffix(".md")[:_TITLE_MAX]


def _iso(value: datetime) -> str:
    return value.replace(microsecond=0, tzinfo=None).isoformat() + "Z"


def _set_line(lines: list[str], name: str, value: str) -> None:
    line = f"{name}: {value}"
    for i, old in enumerate(lines):
        if re.match(rf"{re.escape(name)}\s*:", old):
            lines[i] = line
            return
    lines.append(line)


def stamp(
    key: str,
    text: str,
    *,
    now: datetime,
    created: Optional[datetime] = None,
    last_auto_title: Optional[str] = None,
    skip: tuple[str, ...] = (),
) -> Stamped:
    """Stamp *text* (UTC naive datetimes). Returned unchanged when Pawn manages
    the note, its frontmatter is not valid YAML, or *key* is in *skip*.

    *last_auto_title* is the title the previous save wrote: the title keeps
    following the first heading until the user sets a different one.
    """
    head, body = split_head(text)
    title = auto_title(key, body)
    same = Stamped(content=text, front=head, head=head, title=title)
    k = normalize_vault_key(key)
    if not k.endswith(".md") or k in skip:
        return same
    meta: Any = {}
    lines: list[str] = []
    if head:
        match = _HEAD_RE.match(text)
        raw = match.group(1) if match else ""
        try:
            meta = yaml.safe_load(raw) or {}
        except yaml.YAMLError:
            return same
        if not isinstance(meta, dict):
            return same
        lines = raw.splitlines()
        # A flow mapping ("{a: 1}") cannot take extra lines.
        if meta and not any(re.match(r"[^\s#{\[][^:]*:", ln) for ln in lines):
            return same
    if meta.get("pawn") not in (None, "", "editable", True):
        return same

    if not meta.get("id"):
        _set_line(lines, "id", uuid.uuid4().hex[:12])
    have = meta.get("title")
    if not have or (last_auto_title is not None and str(have) == last_auto_title):
        _set_line(lines, "title", json.dumps(title, ensure_ascii=False))
    else:
        title = str(have)
    if not meta.get("created"):
        _set_line(lines, "created", _iso(created or now))
    _set_line(lines, "updated", _iso(now))
    if not meta.get("source"):
        _set_line(lines, "source", "portal")
    front = "---\n" + "\n".join(lines) + "\n---\n\n"
    return Stamped(content=front + body, front=front, head=head, title=title)
