"""Speak the story's meetings with Kokoro voices: one WAV per meeting.

Existing files are kept unless --force is given. Meeting ids limit the run.
"""

from __future__ import annotations

import io
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from common import RUNTIME, cfg, story

RATE = 24000


def speak(text: str, voice: str) -> np.ndarray:
    from pawn_core import speech_client

    wav = speech_client.synthesize(text, voice, language="en-gb" if voice.startswith("b") else "en-us")
    data, rate = sf.read(io.BytesIO(wav), dtype="float32")
    assert rate == RATE, rate
    return data if data.ndim == 1 else data.mean(axis=1)


def trim(x: np.ndarray, floor: float = 0.002) -> np.ndarray:
    """Cut long silence at both ends, keeping soft onsets and tails."""
    loud = np.flatnonzero(np.abs(x) > floor)
    pad = int(0.12 * RATE)
    return x[max(0, loud[0] - pad) : loud[-1] + pad] if loud.size else x


def build(meeting: dict, voices: dict[str, str]) -> str:
    out = RUNTIME / "audio" / f"{meeting['id']}.wav"
    if out.exists() and "--force" not in sys.argv:
        return f"{out.name}: kept"
    rng = random.Random(meeting["id"])
    parts: list[np.ndarray] = [np.zeros(int(0.6 * RATE), dtype="float32")]
    for who, text in meeting["turns"]:
        voice = trim(speak(text, voices[who]))
        voice = voice * (0.12 / (float(np.sqrt(np.mean(voice**2))) or 1.0))
        parts += [voice, np.zeros(int(rng.uniform(0.35, 0.8) * RATE), dtype="float32")]
    mix = np.concatenate(parts)
    # A quiet room instead of digital silence.
    mix = mix + np.random.default_rng(7).normal(0, 0.0006, mix.size).astype("float32")
    sf.write(out, np.clip(mix, -0.98, 0.98), RATE)
    return f"{out.name}: {mix.size / RATE / 60:.1f} min, {len(meeting['turns'])} turns"


def wanted() -> list[dict]:
    """The meetings named on the command line, or all of them."""
    ids = [a for a in sys.argv[1:] if not a.startswith("-") and a not in ("enroll", "transcribe", "correct", "check")]
    return [m for m in story("meetings") if not ids or m["id"] in ids]


def main() -> None:
    cfg()
    voices = {p["id"]: p["voice"] for p in story("cast")["people"]}
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(lambda m: build(m, voices), wanted()):
            print(line, flush=True)


if __name__ == "__main__":
    main()
