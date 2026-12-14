"""Text-to-speech engine using Kokoro (hexgrad/Kokoro-82M).

Each language requires its own :class:`KPipeline` instance (``lang_code`` is
set at construction time).  Pipelines are loaded lazily per language and cached
for the lifetime of the engine.  All cached pipelines are released together via
:meth:`TTSEngine.unload`.

Language IDs use BCP-47 codes (``"en"``, ``"it"``, ``"fr"`` …) and are mapped
to Kokoro single-letter codes internally.  Voices can be OpenAI names
(``"alloy"``, ``"echo"`` …) or native Kokoro IDs (``"af_heart"``, ``"am_echo"``
…).

Typical usage::

    engine = TTSEngine(device="cpu", language_id="en", voice="af_heart")
    wav_bytes = engine.synthesize("Hello world.", speed=1.0)
    # ... later, when idle ...
    engine.unload()
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 24000  # Kokoro native output rate

# When no GPU has room (another process, e.g. a local LLM, usually holds
# them), synthesise on CPU for this long before looking at the GPUs again.
_CPU_FALLBACK_SECONDS = 600.0

# Kokoro reads at most 510 phoneme tokens at once.
_MAX_PHONEMES = 500

# Free memory a GPU needs before Kokoro is loaded there: weights, CUDA
# context and decoder activations come to roughly 1.5-2 GiB.
_MIN_FREE_MIB = 1536


def _cuda_free_mib() -> Optional[Dict[int, int]]:
    """Free memory (MiB) per visible CUDA device, keyed by torch index.

    Reads ``nvidia-smi`` so that no CUDA context is created on GPUs this
    process does not use, and maps its rows to torch indices by UUID (which
    honours ``CUDA_VISIBLE_DEVICES`` and device ordering). ``None`` when the
    numbers cannot be read.
    """
    try:
        import torch  # noqa: PLC0415

        count = torch.cuda.device_count()
        if count == 0:
            return None
        uuids = {
            "GPU-" + str(torch.cuda.get_device_properties(i).uuid): i
            for i in range(count)
        }
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except Exception as exc:
        logger.debug("TTS: cannot read GPU free memory: %s", exc)
        return None
    free: Dict[int, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] in uuids:
            try:
                free[uuids[parts[0]]] = int(float(parts[1]))
            except ValueError:
                continue
    return free or None


def _is_cuda_oom(exc: BaseException) -> bool:
    """True when *exc* is a CUDA out-of-memory error."""
    try:
        import torch  # noqa: PLC0415

        if isinstance(exc, torch.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return "cuda" in msg and "out of memory" in msg

# BCP-47 / common aliases → Kokoro lang_code
# Authoritative set from kokoro.pipeline.LANG_CODES + ALIASES
_LANG_MAP: Dict[str, str] = {
    "en":    "a",   # default English → American
    "en-us": "a",
    "en-gb": "b",
    "es":    "e",
    "fr":    "f",
    "fr-fr": "f",
    "hi":    "h",
    "it":    "i",
    "pt":    "p",
    "pt-br": "p",
    "ja":    "j",   # requires: pip install misaki[ja]
    "zh":    "z",   # requires: pip install misaki[zh]
}

# OpenAI voice names → Kokoro voice IDs (English defaults)
_VOICE_MAP: Dict[str, str] = {
    "alloy":   "af_heart",
    "echo":    "am_echo",
    "fable":   "bm_george",
    "onyx":    "am_onyx",
    "nova":    "af_bella",
    "shimmer": "af_sarah",
}


def mix_language(lang_code: str, secondary_language: Optional[str]) -> Optional[str]:
    """``"en"`` when English words should be mixed into *lang_code* speech."""
    second = (secondary_language or "").strip().lower().replace("_", "-").split("-")[0]
    if second == "en" and lang_code not in ("a", "b"):
        return "en"
    return None


_CLAUSE_COMMA = re.compile(r",(?=\s|$)")
_DOUBLE_QUOTES = re.compile(r"[\"“”„«»]")


def flowing_text(text: str, lang_code: str) -> str:
    """*text* as Kokoro reads it best in a non-English language: no clause
    commas (its espeak-based voices end the sentence at a comma and start
    over) and no double quotes (a pause around the quoted word). Decimal
    commas ("3,5") and apostrophes stay; English (a/b) is unchanged."""
    if lang_code in ("a", "b"):
        return text
    return _DOUBLE_QUOTES.sub("", _CLAUSE_COMMA.sub("", text))


class TTSEngine:
    """Wraps Kokoro :class:`KPipeline` for text-to-speech synthesis.

    One pipeline per language is loaded lazily and cached.  Calling
    :meth:`unload` releases all cached pipelines; the next :meth:`synthesize`
    will reload as needed.

    Parameters
    ----------
    device:
        PyTorch device string, e.g. ``"cpu"`` or ``"cuda"``.
        Kokoro requires PyTorch with matching CUDA capability — use ``"cpu"``
        if CUDA is unavailable or unsupported.
    language_id:
        Default BCP-47 language code, e.g. ``"en"``, ``"it"``, ``"fr"``.
    voice:
        Default voice ID — either an OpenAI name (``"alloy"``) or a native
        Kokoro ID (``"af_heart"``).
    """

    def __init__(
        self,
        device: str = "cpu",
        language_id: str = "en",
        voice: str = "af_heart",
    ) -> None:
        self.device = device
        self.language_id = language_id
        self.voice = voice
        self._pipelines: Dict[Tuple[str, str], object] = {}
        self._gpu_device: Optional[str] = None
        self._cpu_fallback_until = 0.0
        self._lock = threading.Lock()
        self._mix: Dict[str, object] = {}  # lang → English G2P / detector (tts_mix)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        return _DEFAULT_SAMPLE_RATE

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_lang(self, language_id: str) -> str:
        """Map a BCP-47 code to a Kokoro lang_code; pass through if unknown."""
        return _LANG_MAP.get(language_id.lower(), language_id)

    def _resolve_voice(self, voice: str) -> str:
        """Map an OpenAI voice name to a Kokoro ID; pass through if already native."""
        return _VOICE_MAP.get(voice, voice)

    def _get_pipeline(self, lang_code: str, device: Optional[str] = None) -> object:
        """Return a cached :class:`KPipeline` for *lang_code* on *device*."""
        key = (device or self.device, lang_code)
        if key in self._pipelines:
            return self._pipelines[key]
        with self._lock:
            if key not in self._pipelines:
                from kokoro import KPipeline  # noqa: PLC0415

                logger.info(
                    "Loading Kokoro pipeline lang_code=%s on %s", lang_code, key[0]
                )
                self._pipelines[key] = KPipeline(lang_code=lang_code, device=key[0])
                logger.info("Kokoro pipeline lang_code=%s ready", lang_code)
            return self._pipelines[key]

    def _run(
        self, lang_code: str, device: str, text: str, voice_id: str, speed: float, mix: Optional[tuple] = None
    ) -> list:
        pipeline = self._get_pipeline(lang_code, device)
        text = flowing_text(text, lang_code)
        if mix:
            return self._run_mixed(pipeline, text, voice_id, speed, mix)
        return [
            result.audio
            for result in pipeline(text, voice=voice_id, speed=speed)  # type: ignore[operator]
            if result.audio is not None
        ]

    def _english_g2p(self) -> object:
        """misaki's English G2P (no model), built once."""
        if "en" not in self._mix:
            with self._lock:
                if "en" not in self._mix:
                    from misaki import en  # noqa: PLC0415
                    from misaki.espeak import EspeakFallback  # noqa: PLC0415

                    self._mix["en"] = en.G2P(trf=False, british=False, fallback=EspeakFallback(british=False))
        return self._mix["en"]

    def _run_mixed(self, pipeline: object, text: str, voice_id: str, speed: float, mix: tuple) -> list:
        """Speak *text* with English words phonemized as English (tts_mix),
        one sentence at a time; a sentence too long for Kokoro goes the plain way.
        *mix*: ``(language, english_words, native_words)``."""
        from pawn_core.tts_mix import Detector, mixed_phonemes, sentences  # noqa: PLC0415

        en_g2p = self._english_g2p()
        detector = Detector.default(mix[1], mix[2])
        native = lambda t: pipeline.g2p(t)[0] or ""  # type: ignore[attr-defined]  # noqa: E731
        english = lambda t: en_g2p(t)[0] or ""  # type: ignore[operator]  # noqa: E731
        audio: list = []
        for sentence in sentences(text):
            spans = detector.spans(sentence)  # type: ignore[attr-defined]
            if spans:
                ps = mixed_phonemes(sentence, spans, native, english)
                if 0 < len(ps) <= _MAX_PHONEMES:
                    results = pipeline.generate_from_tokens(tokens=ps, voice=voice_id, speed=speed)  # type: ignore[attr-defined]
                    audio.extend(r.audio for r in results if r.audio is not None)
                    continue
            audio.extend(
                r.audio for r in pipeline(sentence, voice=voice_id, speed=speed) if r.audio is not None  # type: ignore[operator]
            )
        return audio

    def _drop_device(self, device: str) -> None:
        """Free the pipelines on *device* (after an OOM) so others get the memory."""
        with self._lock:
            for key in [k for k in self._pipelines if k[0] == device]:
                del self._pipelines[key]
        try:
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()
        except Exception:
            pass

    def _pick_gpu(self, exclude: Sequence[str] = ()) -> Optional[str]:
        """Choose the CUDA device to run on, or ``None`` to use CPU.

        An explicit index in the config (``cuda:1``) is tried first as given.
        A bare ``cuda`` takes the visible GPU with the most free memory, as
        long as it has at least ``_MIN_FREE_MIB``; when free memory cannot be
        read, plain ``cuda`` is used once.  Devices in *exclude* (those that
        just ran out of memory) are skipped.
        """
        if ":" in self.device and self.device not in exclude:
            return self.device
        free = _cuda_free_mib()
        if free is None:
            return self.device if not exclude else None
        candidates = {
            f"cuda:{i}": mib
            for i, mib in free.items()
            if f"cuda:{i}" not in exclude
            and not (i == 0 and "cuda" in exclude)
            and mib >= _MIN_FREE_MIB
        }
        if not candidates:
            return None
        return max(candidates, key=lambda d: candidates[d])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        language_id: Optional[str] = None,
        voice: Optional[str] = None,
        secondary_language: Optional[str] = None,
        secondary_terms: Optional[Sequence[str]] = None,
        native_terms: Optional[Sequence[str]] = None,
    ) -> bytes:
        """Convert *text* to speech and return raw WAV bytes (24 000 Hz, mono).

        Parameters
        ----------
        text:
            The input text to synthesise.
        speed:
            Speaking rate multiplier (0.25 – 4.0), passed directly to Kokoro.
        language_id:
            BCP-47 language code.  Falls back to the engine's default when
            ``None``.
        voice:
            Voice identifier — OpenAI name or native Kokoro ID.  Falls back to
            the engine's default when ``None``.
        secondary_language:
            ``"en"``: English words inside non-English text are spoken with
            English phonemes (:mod:`pawn_core.tts_mix`). Ignored for English
            text and for other values.
        secondary_terms / native_terms:
            Extra words always said in English / kept in *language_id*, on top
            of the shipped list (the portal's word lists).

        Returns
        -------
        bytes
            Uncompressed PCM WAV data suitable for returning directly or piping
            through ffmpeg for format conversion.
        """
        import soundfile as sf  # noqa: PLC0415

        if not text or not text.strip():
            raise ValueError("Input text must not be empty.")

        from pawn_core import speech_client  # noqa: PLC0415

        if speech_client.enabled():
            return speech_client.synthesize(
                text, voice or self.voice, speed=speed, language=language_id or self.language_id,
                secondary_language=secondary_language,
                secondary_terms=secondary_terms,
                native_terms=native_terms,
            )

        lang_code = self._resolve_lang(language_id or self.language_id)
        voice_id = self._resolve_voice(voice or self.voice)
        mixing = mix_language(lang_code, secondary_language)
        mix = (mixing, tuple(secondary_terms or ()), tuple(native_terms or ())) if mixing else None
        if not self.device.startswith("cuda"):
            chunks = self._run(lang_code, self.device, text, voice_id, speed, mix)
        else:
            chunks = self._run_cuda(lang_code, text, voice_id, speed, mix)
        if not chunks:
            raise RuntimeError("Kokoro pipeline produced no audio output.")

        audio_np = np.concatenate(chunks)
        buf = io.BytesIO()
        sf.write(buf, audio_np, _DEFAULT_SAMPLE_RATE, format="WAV")
        return buf.getvalue()

    def _run_cuda(
        self, lang_code: str, text: str, voice_id: str, speed: float, mix: Optional[tuple] = None
    ) -> list:
        """Run on a GPU, moving to another GPU and then to CPU on out-of-memory."""
        if time.monotonic() < self._cpu_fallback_until:
            return self._run(lang_code, "cpu", text, voice_id, speed, mix)

        tried: List[str] = []
        device = self._gpu_device or self._pick_gpu()
        while device is not None:
            try:
                chunks = self._run(lang_code, device, text, voice_id, speed, mix)
                self._gpu_device = device
                return chunks
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                logger.warning("TTS: CUDA out of memory on %s", device)
                self._drop_device(device)
                tried.append(device)
                device = self._pick_gpu(exclude=tried)

        if self._gpu_device is not None or tried:
            logger.warning(
                "TTS: no GPU has room, using CPU for %.0fs", _CPU_FALLBACK_SECONDS
            )
        self._gpu_device = None
        self._cpu_fallback_until = time.monotonic() + _CPU_FALLBACK_SECONDS
        return self._run(lang_code, "cpu", text, voice_id, speed, mix)

    def unload(self) -> None:
        """Release all cached pipeline weights from GPU/CPU memory.

        Safe to call even if no pipelines have been loaded.  After this call
        the engine is fully functional — the next :meth:`synthesize` will
        reload the required pipeline.
        """
        with self._lock:
            self._gpu_device = None
            if not self._pipelines:
                return
            count = len(self._pipelines)
            self._pipelines.clear()

        if "cuda" in self.device:
            try:
                import torch  # noqa: PLC0415

                torch.cuda.empty_cache()
            except Exception:
                pass

        logger.info("TTS: unloaded %d Kokoro pipeline(s) from %s", count, self.device)
