"""English words inside Italian Kokoro speech (pawn_core.tts_mix)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pawn_core import tts_mix
from pawn_core.tts import TTSEngine, flowing_text, mix_language
from pawn_core.tts_mix import IT_KEEP, Detector, load_terms, mixed_phonemes, sentences

LEXICON = {"deploy", "log", "build", "load", "balancer", "rollback", "release", "per", "con", "come",
           "sale", "file", "serve", "test", "in", "idea", "area", "merge", "review", "timer"}


def _det(**kw: Any) -> Detector:
    """Small lexicon, the shipped word list, plus *kw* lists."""
    en = set(tts_mix.EN_TERMS) | set(kw.pop("always_en", ()))
    return Detector(is_english_word=LEXICON.__contains__, always_en=en, **kw)


def _words(text: str, det: Detector | None = None) -> list[str]:
    return [text[a:b] for a, b in (det or _det()).spans(text)]


def test_finds_tech_words_in_italian() -> None:
    text = "Ho fatto il deploy della pipeline su Kubernetes, ma il load balancer restituisce un timeout."
    assert _words(text) == ["deploy", "pipeline", "Kubernetes", "load balancer", "timeout"]
    assert _words("Controllo i log del backend e faccio un rollback della release.") == [
        "log", "backend", "rollback", "release"
    ]


def test_italian_words_stay_italian() -> None:
    # In the English lexicon but Italian here: ends in a vowel, or a kept word.
    assert _words("Per il sale, come serve, con un file in idea e area.") == []
    # Spellings Italian uses: idee, linea, coordinare, soave.
    assert _words("Le idee sulla linea di coordinamento sono soave.") == []
    assert _words("Perché è così, città.") == []


def test_acronyms_elisions_and_camelcase() -> None:
    assert _words("Paga l'IVA su GitHub.") == ["GitHub"]  # acronyms: spelt the Italian way
    assert _words("Usa l'API.") == ["API"]  # unless listed (EN_TERMS)
    assert _words("Il file dell'upload.") == ["upload"]
    assert _words("Apri una pull-request e fai il merge.") == ["pull-request", "merge"]


def test_glue_words_join_english_runs() -> None:
    det = Detector.default()  # the real English lexicon
    assert _words("Un test end to end e un proof of concept.", det) == ["test end to end", "proof of concept"]
    assert _words("Il test, to be done.", det) == ["test"]  # not between English words
    assert _words("Vado to Milano.", det) == []


def test_lists_override_rules() -> None:
    det = _det(always_en=["file"], always_it=["deploy"])
    assert _words("Il deploy del file.", det) == ["file"]


def test_load_terms(tmp_path) -> None:
    path = tmp_path / "terms.txt"
    path.write_text("# tech\nFile\n!deploy  # keep Italian\n\n", encoding="utf-8")
    assert load_terms(str(path)) == (frozenset({"file"}), frozenset({"deploy"}))
    assert load_terms(str(tmp_path / "missing.txt")) == (frozenset(), frozenset())
    assert load_terms("") == (frozenset(), frozenset())


def test_default_detector_reads_env_terms(tmp_path, monkeypatch) -> None:
    path = tmp_path / "terms.txt"
    path.write_text("codice\n", encoding="utf-8")
    monkeypatch.setenv(tts_mix.TERMS_ENV, str(path))
    monkeypatch.setattr(tts_mix, "english_lexicon", lambda: frozenset())
    tts_mix._default_detector.cache_clear()
    try:
        assert _words("Il codice.", Detector.default()) == ["codice"]
    finally:
        tts_mix._default_detector.cache_clear()


def native(text: str) -> str:
    """Fake Italian G2P: one token per word, punctuation kept."""
    return " ".join(f"<{w.lower()}>" for w in text.replace(",", " ,").replace(".", " .").split())


def english(text: str) -> str:
    return f"[{text.lower()}]"


def test_mixed_phonemes_keep_the_sentence_whole() -> None:
    text = "Il deploy del backend."
    ps = mixed_phonemes(text, [(3, 9), (14, 21)], native, english)
    assert ps == "<il> [deploy] <del> [backend] <.>"


def test_mixed_phonemes_fall_back_to_pieces() -> None:
    # A G2P that loses the placeholder: phonemize the pieces apart.
    lossy = lambda t: native(t).replace("<zuzzurro>", "<z>")  # noqa: E731
    ps = mixed_phonemes("Il deploy.", [(3, 9)], lossy, english)
    assert ps == "<il> [deploy] <.>"
    assert mixed_phonemes("Ciao.", [], native, english) == "<ciao> <.>"


def test_sentences() -> None:
    assert sentences("Uno.  Due!\nTre") == ["Uno.", "Due!", "Tre"]


def test_mix_language() -> None:
    assert mix_language("i", "en") == "en"
    assert mix_language("i", "en-US") == "en"
    assert mix_language("a", "en") is None  # English text: nothing to mix
    assert mix_language("i", None) is None
    assert mix_language("i", "fr") is None


class FakePipeline:
    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.plain: list[str] = []

    def g2p(self, text: str):
        return native(text), None

    def generate_from_tokens(self, tokens: str, voice: str, speed: float):
        self.tokens.append(tokens)
        yield SimpleNamespace(audio=np.ones(2, dtype="float32"))

    def __call__(self, text: str, voice: str, speed: float):
        self.plain.append(text)
        yield SimpleNamespace(audio=np.zeros(2, dtype="float32"))


def test_engine_speaks_mixed_sentences_by_phonemes(monkeypatch) -> None:
    engine = TTSEngine(device="cpu", language_id="it", voice="if_sara")
    pipeline = FakePipeline()
    monkeypatch.setattr(engine, "_get_pipeline", lambda lang, device=None: pipeline)
    monkeypatch.setattr(engine, "_english_g2p", lambda: (lambda t: (english(t), None)))
    picked: list = []
    monkeypatch.setattr(
        tts_mix.Detector, "default", classmethod(lambda cls, en=(), it=(): picked.append((en, it)) or _det())
    )
    monkeypatch.setattr("pawn_core.speech_client.enabled", lambda: False)

    wav = engine.synthesize("Faccio il deploy. Ciao a tutti.", language_id="it", secondary_language="en")
    assert wav[:4] == b"RIFF"
    assert pipeline.tokens == ["<faccio> <il> [deploy] <.>"]
    assert pipeline.plain == ["Ciao a tutti."]  # no English: the normal path

    pipeline.tokens.clear(), pipeline.plain.clear()
    engine.synthesize("Faccio il deploy.", language_id="it")
    assert pipeline.tokens == [] and pipeline.plain == ["Faccio il deploy."]

    engine.synthesize("Il code.", language_id="it", secondary_language="en",
                      secondary_terms=["code"], native_terms=["deploy"])
    assert picked[-1] == (("code",), ("deploy",))


def test_engine_sends_secondary_language_to_sallama(monkeypatch) -> None:
    seen: dict = {}
    monkeypatch.setattr("pawn_core.speech_client.enabled", lambda: True)
    monkeypatch.setattr(
        "pawn_core.speech_client._post", lambda path, **kw: seen.update(kw["json"]) or SimpleNamespace(content=b"W")
    )
    engine = TTSEngine(device="cpu", language_id="it", voice="if_sara")
    assert engine.synthesize("Il deploy.", secondary_language="en") == b"W"
    assert seen["secondary_language"] == "en" and seen["language"] == "it"
    assert "secondary_terms" not in seen
    engine.synthesize("Il code.", secondary_language="en", secondary_terms=["code"], native_terms=["x"])
    assert seen["secondary_terms"] == ["code"] and seen["native_terms"] == ["x"]
    seen.clear()
    engine.synthesize("Ciao.")
    assert "secondary_language" not in seen


#: Everyday Italian words the shipped list must not force into English.
ITALIAN = ["file", "code", "data", "case", "base", "note", "more", "scala", "mobile", "media", "porta",
           "fine", "male", "come", "sale", "demo", "video", "audio", "state", "stage", "zone", "rate",
           "mode", "remote", "scale", "replica", "agile", "schema", "invite", "sudo", "parse", "promise",
           "clone", "retro", "menu", "lambda", "safari", "modem", "monitor", "compose", "ci", "ai", "a"]


def test_shipped_list() -> None:
    assert len(tts_mix.EN_TERMS) > 500
    assert {"deploy", "pipeline", "database", "meeting", "feedback", "kubernetes"} <= tts_mix.EN_TERMS
    assert not set(ITALIAN) & tts_mix.EN_TERMS
    assert not tts_mix.EN_TERMS & IT_KEEP


def test_word_lists_layer_shipped_file_then_request(tmp_path, monkeypatch) -> None:
    path = tmp_path / "terms.txt"
    path.write_text("code\n!meeting\n", encoding="utf-8")
    monkeypatch.setenv(tts_mix.TERMS_ENV, str(path))
    monkeypatch.setattr(tts_mix, "english_lexicon", lambda: frozenset())
    tts_mix._default_detector.cache_clear()
    try:
        det = Detector.default()
        assert det.is_english("code") and not det.is_english("meeting") and det.is_english("deploy")
        det = Detector.default(["Meeting"], ["code", "deploy"])  # the request wins
        assert det.is_english("meeting") and not det.is_english("code") and not det.is_english("deploy")
    finally:
        tts_mix._default_detector.cache_clear()


@pytest.mark.parametrize("word", sorted(tts_mix.EN_TERMS))
def test_listed_terms_are_english(word: str) -> None:
    assert Detector.default().is_english(word)


@pytest.mark.parametrize(
    "text, lang, expected",
    [
        ("Un file è, in pratica, un blocco.", "i", "Un file è in pratica un blocco."),
        ('Il computer "memorizza" qualcosa.', "i", "Il computer memorizza qualcosa."),
        ("Lo chiamano «backup», cioè copia.", "i", "Lo chiamano backup cioè copia."),
        ("Costa 3,5 euro, più IVA.", "i", "Costa 3,5 euro più IVA."),  # decimal comma stays
        ("Un'immagine, un programma — non c'è differenza: ok.", "i", "Un'immagine un programma — non c'è differenza: ok."),
        ("Ciao, mondo,", "e", "Ciao mondo"),
        ('Hello, "world".', "a", 'Hello, "world".'),  # English pauses well: unchanged
        ("Hello, world.", "b", "Hello, world."),
    ],
)
def test_flowing_text(text: str, lang: str, expected: str) -> None:
    assert flowing_text(text, lang) == expected


def test_engine_reads_italian_without_clause_commas(monkeypatch) -> None:
    engine = TTSEngine(device="cpu", language_id="it", voice="if_sara")
    pipeline = FakePipeline()
    monkeypatch.setattr(engine, "_get_pipeline", lambda lang, device=None: pipeline)
    monkeypatch.setattr(engine, "_english_g2p", lambda: (lambda t: (english(t), None)))
    monkeypatch.setattr(tts_mix.Detector, "default", classmethod(lambda cls, en=(), it=(): _det()))
    monkeypatch.setattr("pawn_core.speech_client.enabled", lambda: False)

    engine.synthesize('Ciao, il "timer" va.', language_id="it")
    assert pipeline.plain == ["Ciao il timer va."]

    engine.synthesize("Faccio il deploy, poi esco.", language_id="it", secondary_language="en")
    assert pipeline.tokens == ["<faccio> <il> [deploy] <poi> <esco> <.>"]
