"""Compare a transcript with one a person has corrected (docs/SPEAKERS.md#measuring-quality).

``draft`` writes an excerpt of a session as a small text file; the user fixes
names and words in it. ``score`` then tells how much of what was said reached
the right person, how much was lost and how much was written twice.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Optional

_LINE = re.compile(r"^\[(?P<at>[\d:.]+)\]\s*(?P<who>[^:]+):\s*(?P<text>.*)$")
_HEAD = re.compile(r"^#\s*(?P<key>session|start|end):\s*(?P<value>.+)$")
_WORD = re.compile(r"[\w'’]+", re.UNICODE)

HELP = (
    "# Correct this excerpt against the recording: the names before the colon and the words.\n"
    "# One line per turn. Split a line when the speaker changes; the time is only a guide.\n"
    "# Use the same name everywhere for one person. Lines with # are ignored.\n"
)


@dataclass(frozen=True)
class Word:
    text: str
    speaker: str


@dataclass(frozen=True)
class Reference:
    session_id: str
    start: float
    end: float
    words: list[Word]


@dataclass
class Score:
    """Counts of words; the ratios are what to compare between runs."""

    session_id: str
    words: int = 0  # in the reference
    matched: int = 0  # found in the transcript, right or misheard
    misheard: int = 0
    lost: int = 0
    extra: int = 0
    repeated: int = 0  # the same moment written for two people
    right_name: int = 0
    right_voice: int = 0  # kept apart correctly, whatever the label

    def ratio(self, name: str) -> float:
        base = self.matched if name in ("right_name", "right_voice") else self.words
        return float(getattr(self, name)) / base if base else 0.0

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = asdict(self)
        for key in ("right_name", "right_voice", "misheard", "lost", "extra", "repeated"):
            out[f"{key}_share"] = round(self.ratio(key), 4)
        return out


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def _seconds(text: str) -> float:
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def _norm(text: str) -> list[str]:
    return [w.lower().replace("’", "'").strip("'") for w in _WORD.findall(text)]


def _segments(db_dsn: str, session_id: str) -> list[Any]:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from pawn_core.database import TranscriptionSegment, get_engine

    with Session(get_engine(db_dsn)) as db:
        rows = db.execute(
            select(
                TranscriptionSegment.original_speaker_label.label("speaker"),
                TranscriptionSegment.start_time,
                TranscriptionSegment.end_time,
                TranscriptionSegment.text,
                TranscriptionSegment.words,
            )
            .where(TranscriptionSegment.session_id == session_id)
            .order_by(TranscriptionSegment.start_time, TranscriptionSegment.segment_index)
        ).all()
    if not rows:
        raise ValueError(f"No transcript for session {session_id!r}")
    return list(rows)


def timed_words(
    segments: Iterable[Any], start: float = 0.0, end: float = float("inf")
) -> list[tuple[float, str, str]]:
    """``(time, word, speaker)`` in time order, for words that begin in the span."""
    out: list[tuple[float, str, str]] = []
    for seg in segments:
        who = str(seg.speaker or "SPEAKER_00")
        words = [w for w in seg.words or [] if isinstance(w, dict)] if seg.words else []
        if words:
            timed = [
                (float(w.get("start") or 0.0), str(w.get("word") or w.get("text") or ""))
                for w in words
            ]
        else:  # no word times stored: spread the text over the segment
            parts = str(seg.text or "").split()
            step = (float(seg.end_time) - float(seg.start_time)) / max(1, len(parts))
            timed = [(float(seg.start_time) + i * step, p) for i, p in enumerate(parts)]
        out += [(at, word, who) for at, word in timed if start <= at < end and word.strip()]
    return sorted(out, key=lambda w: w[0])


def draft(db_dsn: str, session_id: str, *, start: float = 0.0, minutes: float = 10.0) -> str:
    """The excerpt as a text file, ready to be corrected."""
    end = start + minutes * 60
    lines = [HELP + f"# session: {session_id}", f"# start: {start:g}", f"# end: {end:g}", ""]
    who, at, said = "", 0.0, []  # type: ignore[var-annotated]
    seen: set[tuple[float, str]] = set()
    for time, word, speaker in timed_words(_segments(db_dsn, session_id), start, end):
        if (time, word) in seen:
            continue  # written for two people at once: show it a single time
        seen.add((time, word))
        if speaker != who:
            if said:
                lines.append(f"[{_clock(at)}] {who}: {' '.join(said)}")
            who, at, said = speaker, time, []
        said.append(word)
    if said:
        lines.append(f"[{_clock(at)}] {who}: {' '.join(said)}")
    if len(lines) == 4:
        raise ValueError(f"Nobody speaks between {_clock(start)} and {_clock(end)}")
    return "\n".join(lines) + "\n"


def parse_reference(text: str) -> Reference:
    head: dict[str, str] = {}
    words: list[Word] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        meta = _HEAD.match(line)
        if meta:
            head[meta["key"]] = meta["value"].strip()
        if not line or line.startswith("#"):
            continue
        turn = _LINE.match(line)
        if not turn:
            raise ValueError(f"line {number} is not '[time] Name: words': {line[:60]}")
        words += [Word(w, turn["who"].strip()) for w in _norm(turn["text"])]
    missing = [k for k in ("session", "start", "end") if k not in head]
    if missing:
        raise ValueError(f"the header lacks {', '.join(missing)}")
    if not words:
        raise ValueError("the reference has no words")
    return Reference(head["session"], _seconds(head["start"]), _seconds(head["end"]), words)


def compare(reference: list[Word], heard: list[tuple[float, str, str]], session_id: str) -> Score:
    """Align the two word sequences and count."""
    score = Score(session_id, words=len(reference))
    seen: set[tuple[float, str]] = set()
    found: list[Word] = []
    for at, raw, who in heard:
        for n, word in enumerate(_norm(raw)):
            moment = (round(at, 2) + n * 1e-6, word)
            if moment in seen:
                score.repeated += 1
                continue
            seen.add(moment)
            found.append(Word(word, who))

    pairs: list[tuple[Word, Word]] = []
    matcher = SequenceMatcher(
        None, [w.text for w in reference], [w.text for w in found], autojunk=False
    )
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        same = min(a1 - a0, b1 - b0)
        pairs += list(zip(reference[a0 : a0 + same], found[b0 : b0 + same]))
        if tag != "equal":
            score.misheard += same
            score.lost += (a1 - a0) - same
            score.extra += (b1 - b0) - same
    score.matched = len(pairs)
    score.right_name = sum(r.speaker.lower() == h.speaker.lower() for r, h in pairs)
    score.right_voice = _best_mapping(pairs)
    return score


def _best_mapping(pairs: list[tuple[Word, Word]]) -> int:
    """Words that agree once every label stands for the one person it fits best."""
    if not pairs:
        return 0
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    table: dict[str, Counter[str]] = defaultdict(Counter)
    for ref, hyp in pairs:
        table[ref.speaker.lower()][hyp.speaker] += 1
    people = list(table)
    labels = sorted({h.speaker for _r, h in pairs})
    counts = np.array([[table[p][x] for x in labels] for p in people])
    rows, cols = linear_sum_assignment(counts, maximize=True)
    return int(counts[rows, cols].sum())


def score_file(db_dsn: str, path: str | Path, *, session_id: Optional[str] = None) -> Score:
    """Score the stored transcript (of *session_id*, else the one in the file)."""
    ref = parse_reference(Path(path).read_text(encoding="utf-8"))
    sid = session_id or ref.session_id
    return compare(ref.words, timed_words(_segments(db_dsn, sid), ref.start, ref.end), sid)


# ── names that rest on a weak match ──────────────────────────────────────────


def doubtful_matches(db_dsn: str, below: float = 0.6) -> list[dict[str, Any]]:
    """Sessions where a voice got its name on a score under *below*, worst first."""
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from pawn_core.database import (
        SessionMeta,
        SessionSpeakerMap,
        TranscriptionSegment,
        get_engine,
    )

    with Session(get_engine(db_dsn)) as db:
        trashed = set(
            db.scalars(select(SessionMeta.session_id).where(SessionMeta.deleted_at.is_not(None)))
        )
        weak = db.scalars(
            select(SessionSpeakerMap)
            .where(SessionSpeakerMap.match_method == "gallery")
            .where(SessionSpeakerMap.match_score < below)
        ).all()
        rows: dict[str, dict[str, Any]] = {}
        for match in weak:
            if match.session_id in trashed:
                continue
            row = rows.setdefault(
                match.session_id, {"session_id": match.session_id, "matches": [], "talk": 0.0}
            )
            row["matches"].append((str(match.display_name or "?"), float(match.match_score or 0.0)))
        spoken = db.execute(
            select(
                TranscriptionSegment.session_id,
                TranscriptionSegment.original_speaker_label,
                func.sum(TranscriptionSegment.end_time - TranscriptionSegment.start_time),
                func.min(TranscriptionSegment.created_at),
            )
            .where(TranscriptionSegment.session_id.in_(list(rows)))
            .group_by(TranscriptionSegment.session_id, TranscriptionSegment.original_speaker_label)
        ).all()
    for sid, label, seconds, created in spoken:
        row = rows[sid]
        if label in {name for name, _s in row["matches"]}:
            row["talk"] += float(seconds or 0.0)
        row["created"] = min(filter(None, (row.get("created"), created)), default=None)
    # A match nobody carries any more was renamed by hand since.
    live = [r for r in rows.values() if r["talk"] > 0]
    return sorted(live, key=lambda r: min(s for _n, s in r["matches"]))
