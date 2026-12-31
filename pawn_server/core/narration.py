"""Listen: a narrated retelling of a library article (docs/LIBRARY.md#listen).

Not a verbatim read-aloud. The library model writes a script for the ear:
2–6 minutes depending on the article's length, in the article's language
(or ``library.narration_language``, or the language picked on Listen),
with no Markdown, links or tables. Kokoro speaks it paragraph by paragraph.
The audio is saved as ``{library.dir}/audio/{id}.mp3`` in the vault and the
script goes into the note's ``## Listen`` section, so narrations live in the
library too.
"""

from __future__ import annotations

import io
import logging
import re
import shutil
import subprocess
from typing import Any, Callable, Optional

from pawn_core import tts_engines as te
from pawn_server.core import library

logger = logging.getLogger(__name__)

#: Spoken words per minute used to size scripts.
SPOKEN_WPM = 150
#: Characters per TTS call (Kokoro handles a paragraph at a time well).
TTS_CHUNK_CHARS = 700
#: Silence between paragraphs, seconds.
PARAGRAPH_PAUSE_S = 0.35

#: Kokoro voices per language when ``library.voices`` names none.
DEFAULT_VOICES = {
    "en": "af_heart",
    "it": "if_sara",
    "fr": "ff_siwis",
    "es": "ef_dora",
    "pt": "pf_dora",
    "hi": "hf_alpha",
    "ja": "jf_alpha",
    "zh": "zf_xiaobei",
}

LANG_NAMES = {
    "en": "English",
    "it": "Italian",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "de": "German",
    "hi": "Hindi",
    "ja": "Japanese",
    "zh": "Chinese",
    "pl": "Polish",
    "tr": "Turkish",
    "ru": "Russian",
    "nl": "Dutch",
    "cs": "Czech",
    "ar": "Arabic",
    "hu": "Hungarian",
    "ko": "Korean",
}


#: Languages Kokoro can speak (``pawn_core.tts``).
SPEAKABLE = te.KOKORO_LANGS


class NarrationError(Exception):
    pass


def _base(lang: Optional[str]) -> str:
    return (lang or "").strip().split("-")[0].split("_")[0].lower()


def speakable(cfg: Any, engine: str = "") -> tuple[str, ...]:
    """Languages one engine speaks, or every available engine when ``engine`` is empty."""
    if engine:
        return te.engine_langs(engine)
    out: list[str] = []
    for name in te.available_engines(cfg):
        out += [code for code in te.engine_langs(name) if code not in out]
    return tuple(out)


def narration_lang(
    cfg: Any, article_lang: str = "", override: str = "", *, engine: str = ""
) -> str:
    """The language to write and speak in: the Listen pick, else
    ``library.narration_language``, else the article's, when an engine speaks it
    (``engine`` when given, else any available one); otherwise ``tts_language``,
    so the script never goes to a voice that cannot read it."""
    langs = speakable(cfg, engine)
    lib = getattr(cfg, "library", None)
    for cand in (override, getattr(lib, "narration_language", ""), article_lang):
        code = _base(cand)
        if code in langs:
            return code
    fallback = _base(getattr(cfg, "tts_language", "en"))
    return fallback if fallback in langs else langs[0]


def check_lang(lang: Optional[str], cfg: Any = None) -> str:
    """Validate a requested narration language ("" = default)."""
    code = _base(lang)
    langs = speakable(cfg) if cfg is not None else SPEAKABLE
    if code and code not in langs:
        raise NarrationError(f"cannot narrate in {lang!r}; one of: {', '.join(langs)}")
    return code


def check_voice(cfg: Any, voice: Optional[str], lang: str = "") -> str:
    """Validate a requested voice id ("" = default); returns it normalised."""
    engine, name = te.parse_voice(voice)
    if not engine:
        return ""
    if engine not in te.available_engines(cfg):
        raise NarrationError(f"{engine} is off; enable it under tts.{engine}")
    if lang and lang not in te.engine_langs(engine):
        raise NarrationError(f"{engine} cannot speak {LANG_NAMES.get(lang, lang)}")
    if engine == "xtts" and name and not name.startswith(te.BUILTIN_PREFIX):
        from pawn_server.core import voices  # noqa: PLC0415

        try:
            voices.get_voice(cfg, name)
        except voices.VoiceError as exc:
            raise NarrationError(str(exc)) from exc
    return te.format_voice(engine, name)


def plan_voice(
    cfg: Any, article_lang: str = "", lang: str = "", voice: str = ""
) -> tuple[str, str, str]:
    """``(engine, lang, voice)`` for one narration.

    Voice order: the Listen pick, ``library.voices[lang]``,
    ``library.default_voice``, then Kokoro's per-language default. A
    configured voice whose engine is off or cannot speak the language is
    skipped."""
    lib = getattr(cfg, "library", None)
    available = te.available_engines(cfg)
    picked_engine, picked = te.parse_voice(voice)
    if picked_engine:
        if picked_engine not in available:
            raise NarrationError(f"{picked_engine} is off; enable it under tts.{picked_engine}")
        code = narration_lang(cfg, article_lang, lang, engine=picked_engine)
        return picked_engine, code, picked
    code = narration_lang(cfg, article_lang, lang)
    per_lang = dict(getattr(lib, "voices", {}) or {})
    for value in (per_lang.get(code, ""), getattr(lib, "default_voice", "")):
        engine, name = te.parse_voice(value)
        if engine in available and code in te.engine_langs(engine):
            return engine, code, name
    if code in te.KOKORO_LANGS:
        return "kokoro", code, voice_for(cfg, code)[1]
    return "xtts", code, ""  # only XTTS speaks it (e.g. German)


def voice_label(engine: str, voice: str, cfg: Any = None) -> str:
    if engine == "xtts" and not voice:
        speaker = getattr(te.xtts_cfg(cfg), "speaker", "") if cfg is not None else ""
        return f"xtts:@{speaker}" if speaker else "xtts"
    return te.format_voice(engine, voice)


def target_words(article_words: int, cfg: Any) -> int:
    """About 15% of the article, clamped to the configured 2–6 minute range."""
    lib = getattr(cfg, "library", None)
    lo = int(getattr(lib, "narration_min_words", 300) or 300)
    hi = max(lo, int(getattr(lib, "narration_max_words", 900) or 900))
    return max(lo, min(hi, round(article_words * 0.15)))


def build_narration_prompt(
    item: dict[str, Any], article: str, *, words: int, lang: str, article_lang: str = ""
) -> str:
    language = LANG_NAMES.get(lang, "the article's own language")
    if lang and _base(article_lang) != lang:
        language += " (translate as you retell; the article may be in another language)"
    source = item.get("site") or "the web"
    author = item.get("author") or ""
    return "\n".join(
        [
            "Write a script to be read aloud: a narrated retelling of the article below, "
            "for someone listening on headphones while walking. It is not a verbatim reading "
            "and not a bullet summary; it is a short audio piece that a person enjoys.",
            "",
            f"Length: about {words} words (roughly {max(2, round(words / SPOKEN_WPM))} minutes spoken).",
            f"Language: {language}.",
            "",
            "Rules:",
            f"- Open with one line naming the source ({source})"
            + (f" and the author ({author})" if author else "")
            + ", then what the piece is about.",
            "- Write for the ear: short sentences, plain words, spoken signposts "
            '("First…", "Here is the catch…", "So what does this mean?").',
            "- Keep the argument and the most telling details, quotes and numbers; skip asides.",
            "- No Markdown, no headings, no lists, no URLs, no tables, no code, no emoji.",
            "- Spell out symbols and abbreviations the way a person would say them; "
            "write numbers so they read naturally aloud.",
            "- Paragraphs of 2–5 sentences, separated by a blank line.",
            "- Close with a one-sentence takeaway.",
            "- Output only the script.",
            "",
            f"Title: {item.get('title') or ''}",
            f"Published: {item.get('published') or 'unknown'}",
            "",
            "Article:",
            article[:20000],
            "",
            "---",
            # Said again last: after a long article the model drifts to its language.
            "End of the article. Now write the script, entirely in "
            f"{LANG_NAMES.get(lang, 'the language of the article')}. Output only the script.",
        ]
    )


def clean_script(text: str) -> str:
    """Strip what a model may still add: fences, Markdown marks, links, URLs."""
    text = re.sub(r"^```\w*\s*|```\s*$", "", text.strip(), flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+[.)])\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`>#]+", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_for_tts(script: str, limit: int = TTS_CHUNK_CHARS) -> list[list[str]]:
    """Paragraphs, each split into chunks of at most ``limit`` characters on
    sentence boundaries (pauses go between paragraphs, not chunks)."""
    out: list[list[str]] = []
    for para in [p.strip() for p in script.split("\n\n") if p.strip()]:
        para = " ".join(para.split())
        chunks: list[str] = []
        current = ""
        for sentence in re.split(r"(?<=[.!?…])\s+", para):
            if current and len(current) + 1 + len(sentence) > limit:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
            while len(current) > limit:
                cut = current.rfind(" ", 0, limit)
                cut = cut if cut > limit // 2 else limit
                chunks.append(current[:cut].strip())
                current = current[cut:].strip()
        if current:
            chunks.append(current)
        out.append(chunks)
    return out


def voice_for(cfg: Any, lang: str) -> tuple[str, str]:
    """``(language_id, voice)`` for Kokoro."""
    lang = (lang or getattr(cfg, "tts_language", "en") or "en").split("-")[0].lower()
    voices = dict(getattr(getattr(cfg, "library", None), "voices", {}) or {})
    engine, configured = te.parse_voice(voices.get(lang, ""))
    if engine == "kokoro" and configured:
        return lang, configured
    if lang == str(getattr(cfg, "tts_language", "en")).lower():
        return lang, str(getattr(cfg, "tts_voice", "") or DEFAULT_VOICES.get(lang, "af_heart"))
    if lang in DEFAULT_VOICES:
        return lang, DEFAULT_VOICES[lang]
    fallback = str(getattr(cfg, "tts_language", "en") or "en")
    return fallback, str(getattr(cfg, "tts_voice", "") or "af_heart")


def _engine(cfg: Any) -> Any:
    """The server's shared TTS engine (one Kokoro load for /v1/audio/speech too)."""
    from pawn_server.core.api_server import _get_tts_engine  # noqa: PLC0415

    return _get_tts_engine(cfg)


def synthesize(
    cfg: Any,
    paragraphs: list[list[str]],
    *,
    lang: str,
    voice: str,
    engine: Any = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[bytes, float]:
    """Speak every chunk; returns ``(wav_bytes, seconds)`` with pauses between paragraphs."""
    engine = engine or _engine(cfg)
    total = sum(len(p) for p in paragraphs)
    spoken: list[list[bytes]] = []
    done = 0
    for chunks in paragraphs:
        spoken.append([])
        for chunk in chunks:
            spoken[-1].append(engine.synthesize(chunk, language_id=lang, voice=voice))
            done += 1
            if progress:
                progress(done, total)
    return join_paragraphs(spoken)


def join_paragraphs(spoken: list[list[bytes]]) -> tuple[bytes, float]:
    """WAV chunks per paragraph → one WAV with pauses between paragraphs."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    pieces: list[Any] = []
    rate = 24000
    for pi, chunks in enumerate(spoken):
        for wav in chunks:
            data, rate = sf.read(io.BytesIO(wav), dtype="float32")
            if getattr(data, "ndim", 1) > 1:
                data = data.mean(axis=1)
            pieces.append(data)
        if chunks and pi < len(spoken) - 1:
            pieces.append(np.zeros(int(rate * PARAGRAPH_PAUSE_S), dtype="float32"))
    if not pieces:
        raise NarrationError("nothing to speak")
    audio = np.concatenate(pieces)
    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return out.getvalue(), len(audio) / float(rate)


def synthesize_worker(
    cfg: Any,
    paragraphs: list[list[str]],
    *,
    engine: str,
    lang: str,
    voice: str,
    progress: Optional[Callable[[int, int], None]] = None,
    on_loaded: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[bytes, float]:
    """Speak every chunk in one short-lived worker job (XTTS); same output as
    :func:`synthesize`."""
    worker = te.worker_for(cfg, engine)
    speaker, wavs = "", []
    if voice.startswith(te.BUILTIN_PREFIX):
        speaker = voice[len(te.BUILTIN_PREFIX) :]
    elif voice:
        from pawn_server.core import voices  # noqa: PLC0415

        wavs = voices.sample_paths(cfg, voice)
    else:
        speaker = str(getattr(te.xtts_cfg(cfg), "speaker", "") or "")
    flat = [chunk for chunks in paragraphs for chunk in chunks]
    try:
        result = worker.run(
            flat, lang=lang, speaker=speaker, speaker_wav=wavs, progress=progress,
            on_loaded=on_loaded,
        )  # fmt: skip
    except te.TTSWorkerError as exc:
        raise NarrationError(str(exc)) from exc
    if len(result.wavs) != len(flat):
        raise NarrationError(f"{engine} returned {len(result.wavs)} of {len(flat)} chunks")
    spoken: list[list[bytes]] = []
    it = iter(result.wavs)
    for chunks in paragraphs:
        spoken.append([next(it) for _ in chunks])
    return join_paragraphs(spoken)


def speak_text(
    cfg: Any,
    text: str,
    *,
    lang: str = "",
    voice: str = "",
    kokoro: Any = None,
    progress: Optional[Callable[[int, int], None]] = None,
    on_loaded: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[bytes, float, str, str, str]:
    """Speak plain text as it is (no script); ``(wav, seconds, engine, lang, voice)``.

    Same engine and voice rules as Listen (:func:`plan_voice`); used by
    ``pawn-server tts say`` and ``tts voices try``."""
    engine, code, name = plan_voice(cfg, lang, lang, voice)
    paragraphs = split_for_tts(text, limit=te.chunk_chars(engine))
    if engine == "kokoro":
        wav, seconds = synthesize(
            cfg, paragraphs, lang=code, voice=name, engine=kokoro, progress=progress
        )
    else:
        wav, seconds = synthesize_worker(
            cfg, paragraphs, engine=engine, lang=code, voice=name, progress=progress,
            on_loaded=on_loaded,
        )  # fmt: skip
    return wav, seconds, engine, code, voice_label(engine, name, cfg)


def to_mp3(wav: bytes) -> Optional[bytes]:
    """MP3 (mono, 64 kb/s) via ffmpeg; None when ffmpeg is missing."""
    if not shutil.which("ffmpeg"):
        return None
    proc = subprocess.run(  # noqa: S603 — fixed argv, no shell
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        input=wav,
        capture_output=True,
        timeout=600,
    )
    if proc.returncode != 0 or not proc.stdout:
        logger.warning("narration: ffmpeg failed: %s", proc.stderr[:300])
        return None
    return proc.stdout


def write_script(
    cfg: Any,
    item_id: str,
    *,
    complete: Optional[Callable[..., str]] = None,
    store: Any = None,
    lang: str = "",
) -> tuple[str, dict[str, Any], str]:
    """The narration script for one item, the item with its note, and the language."""
    from pawn_server.core.background_llm import complete_text  # noqa: PLC0415

    note = library.read_note(cfg, item_id, store=store)
    article = note["markdown"]
    if len(re.findall(r"\w+", article)) < 40:
        raise NarrationError("the article is too short to narrate")
    lang = narration_lang(cfg, note.get("lang") or "", lang)
    words = target_words(int(note.get("word_count") or len(article.split())), cfg)
    prompt = build_narration_prompt(
        note, article, words=words, lang=lang, article_lang=note.get("lang") or ""
    )
    run = complete or library._library_complete(cfg, complete_text)
    # Reasoning off: with a length target, small models draft and count words in
    # the trace until the context is full and never write the script.
    raw = run(
        cfg,
        [{"role": "user", "content": prompt}],
        session=f"library-narrate:{item_id}",
        think=False,
        max_tokens=max(4096, words * 5),
    )
    script = clean_script(raw or "")
    got = len(script.split())
    if got < 60:
        raise NarrationError(
            f"the model wrote only {got} words of script" if got else "the model wrote no script"
        )
    return script, note, lang


def narrate_item(
    cfg: Any,
    item_id: str,
    *,
    complete: Optional[Callable[..., str]] = None,
    engine: Any = None,
    store: Any = None,
    encode: Callable[[bytes], Optional[bytes]] = to_mp3,
    lang: str = "",
    voice: str = "",
) -> dict[str, Any]:
    """Write, speak and store the narration; progress goes on the item.

    ``lang`` and ``voice`` (``engine:name``) pick the language and voice for
    this run (see :func:`plan_voice`)."""
    store = store or library._store(cfg)
    kind = library.get_item(cfg.db_dsn, item_id).get("kind")
    if kind == "book":
        raise NarrationError("a whole book is not narrated")
    if kind == "audio":
        raise NarrationError("audio items are played as they are; there is nothing to narrate")
    library.set_narration_status(cfg, item_id, "writing", log="[listen] writing the script")
    try:
        article_lang = library.read_note(cfg, item_id, store=store).get("lang") or ""
        tts_engine, lang, voice = plan_voice(cfg, article_lang, lang, voice)
        script, note, lang = write_script(cfg, item_id, complete=complete, store=store, lang=lang)
        paragraphs = split_for_tts(script, limit=te.chunk_chars(tts_engine))
        total = sum(len(p) for p in paragraphs)
        library.set_narration_status(
            cfg,
            item_id,
            f"speaking 0/{total}" if tts_engine == "kokoro" else "loading voice",
            log=(
                f"[listen] {len(script.split())} words · {LANG_NAMES.get(lang, lang)} · "
                f"{voice_label(tts_engine, voice, cfg)}"
            ),
        )

        def progress(done: int, n: int) -> None:
            if done < n:
                library.set_narration_status(cfg, item_id, f"speaking {done}/{n}")

        if tts_engine == "kokoro":
            wav, seconds = synthesize(
                cfg, paragraphs, lang=lang, voice=voice, engine=engine, progress=progress
            )
        else:
            wav, seconds = synthesize_worker(
                cfg,
                paragraphs,
                engine=tts_engine,
                lang=lang,
                voice=voice,
                progress=progress,
                on_loaded=lambda _: library.set_narration_status(
                    cfg, item_id, f"speaking 0/{total}"
                ),
            )
        mp3 = encode(wav)
        key = library.audio_key(cfg, item_id)
        if mp3 is None:
            key = key[: -len(".mp3")] + ".wav"
            store.write_bytes(key, wav, content_type="audio/wav")
        else:
            store.write_bytes(key, mp3, content_type="audio/mpeg")
    except Exception as exc:  # noqa: BLE001 — shown on the item and its log
        logger.info("narration of %s failed: %s", item_id, exc)
        failed = library.set_narration_status(
            cfg, item_id, "failed", log=f"[listen] failed: {str(exc)[:160]}"
        )
        _after(cfg, item_id, failed)
        return failed
    view = library.set_narration_status(
        cfg,
        item_id,
        "done",
        log=f"[listen] {int(seconds // 60)}:{int(seconds % 60):02d} narration saved",
        audio_path=key,
        audio_seconds=round(seconds, 1),
    )
    with library._get_session(cfg.db_dsn) as db:
        row = db.get(library.LibraryItem, item_id)
        if row is not None:
            library.write_note(cfg, row, store=store, listen=script)
    _after(cfg, item_id, view)
    return view


def _after(cfg: Any, item_id: str, view: dict[str, Any]) -> None:
    """Hand a finished narration to a device that asked to play it."""
    try:
        from pawn_server.core import media  # noqa: PLC0415

        media.after_narration(cfg, item_id, view)
    except Exception as exc:  # noqa: BLE001 — playback is a bonus, the audio is saved
        logger.info("narration of %s: playback hand-off failed: %s", item_id, exc)
