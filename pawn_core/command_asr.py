"""Short voice commands with faster-whisper (edge ``POST /asr``).

Shared by pawn-server's own command ASR (``pawn_server.core.edge_api``) and
sallama's speech worker (backend ``fwcommand``), so a command decodes
the same wherever the model runs.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def transcribe_command(
    model: Any,
    audio: Any,
    *,
    language: str = "",
    prompt: str = "",
    languages: tuple[str, ...] = (),
    prompts: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """``{text, language, language_prob}`` for one command.

    ``language`` forces the decode language. Otherwise ``languages`` (two or
    more) restricts Whisper's language ID to that set — a short Italian
    command must not come out as Portuguese — and the winner is decoded with
    ``prompts[winner]``. With neither, Whisper detects freely.
    """
    prompts = prompts or {}
    prob = 1.0
    if not language and len(languages) == 1:
        language = languages[0]
    elif not language and languages:
        language, prob = pick_language(model, audio, languages)
    segments, info = model.transcribe(
        audio,
        language=language or None,
        initial_prompt=(prompt or prompts.get(language, "")) or None,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    if not language:  # free detection: report what Whisper chose
        language = getattr(info, "language", None) or ""
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    return {"text": text, "language": language or None, "language_prob": round(prob, 3)}


def pick_language(model: Any, audio: Any, languages: tuple[str, ...]) -> tuple[str, float]:
    """Most likely of ``languages`` (probabilities renormalised over the set).

    On a detection failure (e.g. no speech for the VAD) the first one wins with
    probability 0, so the client keeps its own idea of the language.
    """
    try:
        from faster_whisper.vad import VadOptions  # noqa: PLC0415

        # detect_language, unlike transcribe, wants VadOptions (not a dict).
        _top, _p, all_probs = model.detect_language(
            audio,
            vad_filter=True,
            vad_parameters=VadOptions(min_silence_duration_ms=300, speech_pad_ms=200),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("command ASR: language detection failed: %s", exc)
        return languages[0], 0.0
    probs = {str(code): float(p) for code, p in (all_probs or ())}
    sub = {code: probs.get(code, 0.0) for code in languages}
    total = sum(sub.values())
    if total <= 0:
        return languages[0], 0.0
    best = max(sub, key=sub.__getitem__)
    return best, sub[best] / total
