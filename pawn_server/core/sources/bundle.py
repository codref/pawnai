"""What a resolver returns: a :class:`Bundle` of the thing a link points to.

See docs/plans/SOURCES.md. A bundle holds metadata and URLs only; nothing is
downloaded until it is saved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


class SourceError(Exception):
    """A link could not be resolved or saved (maps to a 4xx answer)."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Asset:
    """One file or text of a bundle."""

    role: str  # audio | video | pdf | article | transcript | chapters | cover | notes
    url: str = ""
    text: str = ""
    mime: str = ""
    size: Optional[int] = None
    format: str = ""  # vtt | srt | json | html | text | podcast-chapters | markdown …


@dataclass
class Bundle:
    resolver: str
    identity: str = ""
    title: str = ""
    source_url: str = ""
    canonical_url: str = ""
    primary: Optional[Asset] = None
    companions: list[Asset] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    alternatives: list[str] = field(default_factory=list)
    destinations: list[str] = field(default_factory=list)
    unavailable: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def companion(self, role: str) -> Optional[Asset]:
        return next((a for a in self.companions if a.role == role), None)

    @property
    def ready(self) -> bool:
        """True when it can be saved as is (a primary, no open question)."""
        return self.primary is not None and not self.unavailable and not self.candidates

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ready"] = self.ready
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Bundle":
        data = {k: v for k, v in data.items() if k != "ready"}
        primary = data.pop("primary", None)
        companions = data.pop("companions", None) or []
        return cls(
            **data,
            primary=Asset(**primary) if primary else None,
            companions=[Asset(**c) for c in companions],
        )
