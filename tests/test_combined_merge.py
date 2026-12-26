"""Transcribed words land in the right speaker segment, and none are lost."""

from pawn_diarize.core.combined import _merge_transcription_with_diarization


def _words(*items):
    return [{"word": w, "start": s, "end": e} for w, s, e in items]


def _merge(words, segments):
    segs = [{"speaker": who, "start": s, "end": e} for who, s, e in segments]
    return _merge_transcription_with_diarization({"word_timestamps": words}, {"segments": segs})


def test_first_word_before_a_late_segment_is_kept():
    words = _words(("Ready?", 0.2, 0.8), ("If", 2.0, 2.2), ("it", 2.4, 2.5), ("holds", 2.5, 2.9))
    out = _merge(words, [("A", 0.1, 1.0), ("B", 2.3, 3.0)])
    assert [s["text"] for s in out] == ["Ready?", "If it holds"]


def test_last_word_after_an_early_segment_end_is_kept():
    words = _words(("call", 1.0, 1.3), ("me.", 1.5, 1.7), ("Yes", 3.0, 3.2))
    out = _merge(words, [("A", 0.8, 1.4), ("B", 2.9, 3.4)])
    assert [s["text"] for s in out] == ["call me.", "Yes"]


def test_a_lone_word_in_an_overlap_goes_to_the_short_turn():
    words = _words(("both", 1.0, 1.2))
    out = _merge(words, [("A", 0.0, 2.0), ("B", 0.9, 1.5)])
    assert [s["text"] for s in out] == ["", "both"]


def test_overlap_words_stay_with_the_sentence_they_belong_to():
    words = _words(
        ("we", 0.0, 0.2), ("ship", 0.3, 0.6), ("it", 0.7, 0.8), ("on", 0.9, 1.0),
        ("Monday", 1.1, 1.5), ("Yes", 2.4, 2.7), ("and", 3.4, 3.6), ("test", 3.7, 4.0),
    )  # fmt: skip
    segments = [("A", 0.0, 4.2), ("B", 0.65, 1.05), ("B", 2.3, 2.8)]
    out = _merge(words, segments)
    # B's first turn holds no words of its own, so it goes; nothing is said twice.
    assert [(s["speaker"], s["text"]) for s in out] == [
        ("A", "we ship it on Monday and test"),
        ("B", "Yes"),
    ]


def test_handover_overlap_splits_at_the_pause():
    words = _words(("so", 3.6, 3.8), ("done.", 4.0, 4.3), ("Great", 4.8, 5.0), ("work", 5.1, 5.4))
    out = _merge(words, [("A", 3.0, 5.2), ("B", 3.9, 8.0)])
    assert [s["text"] for s in out] == ["so done.", "Great work"]


def test_every_word_lands_once():
    words = _words(*[(f"w{i}", i * 0.25, i * 0.25 + 0.2) for i in range(80)])
    segments = [("A", 0.0, 9.0), ("B", 3.0, 12.0), ("A", 11.0, 20.0), ("C", 5.0, 15.0)]
    out = _merge(words, segments)
    said = " ".join(s["text"] for s in out).split()
    assert sorted(said) == sorted(w["word"] for w in words)


def test_short_turns_with_words_are_kept():
    words = _words(("Ready?", 0.2, 0.8), ("Yes.", 1.5, 1.7), ("Good", 2.5, 2.9))
    out = _merge(words, [("A", 0.1, 1.0), ("B", 1.45, 1.75), ("C", 2.0, 2.2), ("A", 2.4, 3.0)])
    assert [(s["speaker"], s["text"]) for s in out] == [
        ("A", "Ready?"), ("B", "Yes."), ("A", "Good"),
    ]  # fmt: skip


def test_word_far_from_any_speech_is_dropped():
    out = _merge(_words(("hi", 0.0, 0.2), ("ghost", 9.0, 9.2)), [("A", 0.0, 0.5)])
    assert [s["text"] for s in out] == ["hi"]
