"""Scoring a transcript against a corrected excerpt."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from pawn_diarize.core import evaluate as ev


def _seg(speaker: str, start: float, text: str, words: bool = True) -> Any:
    parts = text.split()
    return SimpleNamespace(
        speaker=speaker,
        start_time=start,
        end_time=start + len(parts) * 0.5,
        text=text,
        words=(
            [
                {"word": w, "start": start + i * 0.5, "end": start + i * 0.5 + 0.4}
                for i, w in enumerate(parts)
            ]
            if words
            else None
        ),
    )


SEGMENTS = [
    _seg("Tom", 0.0, "Shall we ship on Monday?"),
    _seg("SPEAKER_01", 3.0, "Yes, Monday is fine."),
    _seg("Tom", 6.0, "Good."),
]


@pytest.fixture(autouse=True)
def _db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ev, "_segments", lambda _dsn, _sid: SEGMENTS)


def test_untouched_draft_scores_perfect(tmp_path: Any) -> None:
    text = ev.draft("dsn", "s1")
    assert "[0:03.0] SPEAKER_01: Yes, Monday is fine." in text
    path = tmp_path / "r.txt"
    path.write_text(text)
    score = ev.score_file("dsn", path)
    assert (score.words, score.right_name, score.right_voice) == (10, 10, 10)
    assert not (score.lost or score.extra or score.misheard or score.repeated)


def test_corrections_are_counted(tmp_path: Any) -> None:
    text = ev.draft("dsn", "s1").replace("SPEAKER_01", "Ann").replace("fine.", "fine by me.")
    path = tmp_path / "r.txt"
    path.write_text(text.replace("ship", "skip"))
    score = ev.score_file("dsn", path)
    assert score.words == 12 and score.lost == 2 and score.misheard == 1
    # Ann's four words lack her name, but were kept apart from Tom's.
    assert score.right_name == 6 and score.right_voice == 10


def test_words_written_for_two_people_count_as_repeated() -> None:
    heard = ev.timed_words([_seg("Tom", 0, "we ship"), _seg("Ann", 0, "we ship"), SEGMENTS[2]])
    score = ev.compare([ev.Word(w, "Tom") for w in ("we", "ship", "good")], heard, "s")
    assert (score.matched, score.repeated, score.extra) == (3, 2, 0)


def test_only_the_excerpt_is_compared() -> None:
    assert [w for _t, w, _s in ev.timed_words(SEGMENTS, 3.0, 6.0)][0] == "Yes,"
    assert len(ev.timed_words([_seg("Tom", 0, "a b c", words=False)], 0.4, 9)) == 2


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("# session: s\n# start: 0\n# end: 9\nTom said hi", "line 4"),
        ("[0:01] Tom: hi", "header"),
        ("# session: s\n# start: 0\n# end: 9\n", "no words"),
    ],
)
def test_bad_files_say_what_is_wrong(text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ev.parse_reference(text)
