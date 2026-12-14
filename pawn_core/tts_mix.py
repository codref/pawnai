"""English words inside Italian (or other non-English) speech, for Kokoro.

Kokoro turns text into phonemes with one language's rules, so in an Italian
sentence "deploy" becomes ``deplˈoi`` and "timeout" ``timeˈoʊt``. Here the
English words are found, phonemized with Kokoro's English G2P (misaki), and
spliced into the Italian phonemes; the Italian voice then says them the way
Italians in tech do. Kokoro's phoneme set is shared by its languages, so the
model reads both.

Finding English words (no Italian dictionary needed):

1. ``always_en`` / ``always_it`` lists win (:data:`EN_TERMS` plus the file
   in ``$PAWN_TTS_MIX_TERMS``: one word per line, ``!word`` keeps it Italian).
2. Accented letters, single letters, digits and short all-caps acronyms
   stay Italian, as do Italian words that end in a consonant (:data:`IT_KEEP`:
   il, per, con, non…).
3. Otherwise a word is English when it is spelt like English (k, w, y, j,
   th, sh, ck, ph, wh, ou, …, CamelCase) or when it is in the English
   lexicon and ends in a consonant (Italian words end in a vowel).

Ambiguous words ending in a vowel ("come", "sale", "file", "serve") stay
Italian unless listed. Consecutive English words become one span, so the
English G2P sees "load balancer" whole.

The Italian text is phonemized whole, with each English span replaced by a
placeholder word, so sentence stress stays natural ("il", not ``ˈiːl``); the
placeholder's phonemes are then swapped for the English ones.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

TERMS_ENV = "PAWN_TTS_MIX_TERMS"

#: Tech words Italians say in English that the rules below miss (they end in
#: a vowel, or are not in the English lexicon and look Italian).
EN_TERMS = frozenset(
    """
    api app apps backup backend browser build cache chat cloud cluster commit config
    container database dashboard debug deadline default deploy device docker download
    driver email endpoint feature feedback frontend framework gateway github gitlab
    google hardware home host hosting inbox kubernetes laptop layout link live login logout
    machine mail manager meeting merge mobile online offline open pipeline plugin
    provider pull push query queue release repo request runtime scale script server
    service setup share smart software source stack staging storage store team template
    timeout token update upgrade upload user web website workflow
    """.split()
)

#: Italian words that end in a consonant, kept Italian even when English has them.
IT_KEEP = frozenset(
    """
    il un in con per non del al dal nel sul col pel quel bel buon gran san nessun alcun
    ciascun qualcun ben mal fin pur or son han van sian aver esser far dir dar star
    signor dottor ingegner professor mar cuor amor ver tal qual nostr bus gas tram
    est ovest nord sud
    """.split()
)

_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
_ACCENTS = set("àèéìíòóùú")
# Spellings Italian words do not use. Not "ee"/"ea"/"oo"/"oa" at large:
# idee, linea, coordinare, soave are Italian.
_EN_SPELLING = re.compile(r"[kwyj]|th|sh|ck|ph|wh|ee(?=[^aeiou])|ea(?=[^aeiou])|ou|ay|ey|igh", re.IGNORECASE)
_CAMEL = re.compile(r"[a-z][A-Z]")
_VOWELS = set("aeiouàèéìíòóùú")
#: A word espeak's Italian rules always say the same way, used as a placeholder.
_PLACEHOLDER = "Zuzzurro"


@lru_cache(maxsize=1)
def english_lexicon() -> frozenset:
    """Lower-cased words of misaki's US lexicons (gold + silver), the ones
    Kokoro's English G2P knows."""
    from importlib import resources  # noqa: PLC0415

    words: set = set()
    for name in ("us_gold.json", "us_silver.json"):
        try:
            data = json.loads(resources.files("misaki.data").joinpath(name).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("tts mix: cannot read misaki %s: %s", name, exc)
            continue
        words.update(k.lower() for k in data)
    return frozenset(words)


def load_terms(path: Optional[str] = None) -> Tuple[frozenset, frozenset]:
    """``(always_en, always_it)`` from a terms file (``$PAWN_TTS_MIX_TERMS``):
    one word per line, ``!word`` keeps it Italian, ``#`` comments."""
    path = path if path is not None else os.environ.get(TERMS_ENV, "")
    en: set = set()
    it: set = set()
    if not path:
        return frozenset(), frozenset()
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError as exc:
        logger.warning("tts mix: cannot read %s: %s", path, exc)
        return frozenset(), frozenset()
    for line in lines:
        word = line.split("#", 1)[0].strip().lower()
        if word.startswith("!"):
            if word[1:].strip():
                it.add(word[1:].strip())
        elif word:
            en.add(word)
    return frozenset(en), frozenset(it)


class Detector:
    """Finds English words in non-English text (see the module docstring)."""

    def __init__(
        self,
        is_english_word: Optional[Callable[[str], bool]] = None,
        always_en: Iterable[str] = (),
        always_it: Iterable[str] = (),
    ) -> None:
        if is_english_word is None:
            lexicon = english_lexicon()
            is_english_word = lexicon.__contains__
        self.is_english_word = is_english_word
        self.always_it = frozenset(w.lower() for w in always_it)
        self.always_en = (EN_TERMS | frozenset(w.lower() for w in always_en)) - self.always_it

    @classmethod
    def default(cls) -> "Detector":
        en, it = load_terms()
        return cls(always_en=en, always_it=it)

    def is_english(self, word: str) -> bool:
        low = word.lower()
        if low in self.always_it:
            return False
        if low in self.always_en:
            return True
        if "-" in word:
            return all(self.is_english(part) for part in word.split("-") if part)
        if len(word) < 2 or _ACCENTS & set(low) or low in IT_KEEP:
            return False
        if word.isupper() and len(word) <= 5:
            return False  # acronyms are spelt out the Italian way
        if "'" in word or "’" in word:
            return False  # elision: l'API, d'ambiente
        if _CAMEL.search(word) or _EN_SPELLING.search(low):
            return True
        return low[-1] not in _VOWELS and self.is_english_word(low)

    def spans(self, text: str) -> List[Tuple[int, int]]:
        """``(start, end)`` of English runs; words with only spaces or hyphens
        between them are one run."""
        out: List[Tuple[int, int]] = []
        for m in _WORD.finditer(text):
            word = m.group(0)
            start = m.start()
            # "l'API" / "dell'upload": the part after the elision.
            for sep in ("'", "’"):
                if sep in word:
                    head, _, tail = word.rpartition(sep)
                    start += len(head) + 1
                    word = tail
            if not self.is_english(word):
                continue
            if out and not text[out[-1][1] : start].strip(" -"):
                out[-1] = (out[-1][0], m.end())
            else:
                out.append((start, m.end()))
        return out


def mixed_phonemes(
    text: str,
    spans: Sequence[Tuple[int, int]],
    native_g2p: Callable[[str], str],
    english_g2p: Callable[[str], str],
) -> str:
    """Phonemes of *text*: the native G2P for the whole sentence, English G2P
    for *spans*. Falls back to phonemizing the pieces apart when the
    placeholder does not come back once per span."""
    if not spans:
        return native_g2p(text)
    english = [english_g2p(text[a:b]).strip() for a, b in spans]
    masked, last = [], 0
    for a, b in spans:
        masked.append(text[last:a])
        masked.append(_PLACEHOLDER)
        last = b
    masked.append(text[last:])
    mask_ps = native_g2p(_PLACEHOLDER).strip()
    ps = native_g2p("".join(masked))
    pieces = ps.split(mask_ps) if mask_ps else []
    if len(pieces) == len(spans) + 1:
        out = [pieces[0]]
        for en, rest in zip(english, pieces[1:]):
            out.append(en)
            out.append(rest)
        return "".join(out).strip()
    logger.debug("tts mix: placeholder came back %d times for %d spans", len(pieces) - 1, len(spans))
    out, last = [], 0
    for (a, b), en in zip(spans, english):
        if text[last:a].strip():
            out.append(native_g2p(text[last:a]).strip())
        out.append(en)
        last = b
    if text[last:].strip():
        out.append(native_g2p(text[last:]).strip())
    return " ".join(p for p in out if p)


_SENTENCE_END = re.compile(r"(?<=[.!?;:…])\s+")


def sentences(text: str) -> List[str]:
    """Sentences of *text* (Kokoro reads at most ~510 phonemes at once)."""
    return [s for s in _SENTENCE_END.split(" ".join(text.split())) if s.strip()]


__all__ = ["Detector", "EN_TERMS", "IT_KEEP", "TERMS_ENV", "english_lexicon", "load_terms", "mixed_phonemes", "sentences"]
