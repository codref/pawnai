"""Short-lived TTS worker: ``python -m pawn_core.tts_worker`` (docs/TTS.md).

Heavy engines (XTTS-v2) never stay resident in the server: the parent starts
this process for one job, it loads the model, speaks every chunk and exits, so
the OS takes all RAM and VRAM back. Protocol:

- stdin: one JSON job ``{engine, model, device, lang, speaker, speaker_wav,
  chunks, out_dir, accept_license}``.
- stdout: one JSON object per line: ``{"loaded": true}``, ``{"done": n,
  "total": m}`` and finally ``{"ok": true, "files": [...], "sample_rate": sr}``
  or ``{"error": "..."}``. Library logs go to stderr.

Each chunk becomes ``{out_dir}/{n:04d}.wav`` (mono). The parent joins them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

#: XTTS language ids that differ from the plain BCP-47 base code.
XTTS_LANG_IDS = {"zh": "zh-cn"}


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _write_wav(path: Path, samples: Any, rate: int) -> None:
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    data = np.asarray(samples, dtype="float32").reshape(-1)
    sf.write(str(path), data, rate, format="WAV", subtype="PCM_16")


Speak = Callable[[str], Any]
Loaded = tuple[Speak, int, dict[str, Any]]


def _fake_engine(job: dict[str, Any]) -> Loaded:
    """Test engine: a short tone per chunk, no ML imports."""
    import numpy as np  # noqa: PLC0415

    if job.get("fail"):
        raise RuntimeError(str(job["fail"]))
    if job.get("sleep"):
        import time  # noqa: PLC0415

        time.sleep(float(job["sleep"]))
    rate = 24000

    def speak(text: str) -> Any:
        n = int(rate * min(0.4, 0.01 * max(1, len(text))))
        t = np.arange(n, dtype="float32") / rate
        return 0.1 * np.sin(2 * math.pi * 220.0 * t)

    return speak, rate, {"speakers": ["Fake One", "Fake Two"]}


def _soundfile_loader() -> None:
    """Read reference clips with soundfile instead of ``torchaudio.load``.

    torchaudio 2.9 loads through torchcodec, which only supports FFmpeg 4–8;
    voice samples are always 24 kHz mono WAVs (``pawn_server.core.voices``),
    which soundfile reads without FFmpeg."""
    import soundfile as sf  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415
    from TTS.tts.models import xtts  # noqa: PLC0415

    def load_audio(audiopath: Any, sampling_rate: int) -> Any:
        data, rate = sf.read(str(audiopath), dtype="float32", always_2d=True)
        audio = torch.from_numpy(data.T.copy()).mean(dim=0, keepdim=True)
        if rate != sampling_rate:
            audio = torchaudio.functional.resample(audio, rate, sampling_rate)
        return audio.clip_(-1, 1)

    xtts.load_audio = load_audio


def _xtts_engine(job: dict[str, Any]) -> Loaded:
    if not job.get("accept_license"):
        raise RuntimeError(
            "XTTS-v2 is under the Coqui Public Model License (non-commercial); "
            "set tts.xtts.accept_license: true to use it"
        )
    os.environ["COQUI_TOS_AGREED"] = "1"
    from TTS.api import TTS  # noqa: PLC0415

    _soundfile_loader()

    device = job.get("device") or "cpu"
    if device.startswith("cuda"):
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            device = "cpu"
    api = TTS(
        job.get("model") or "tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False
    )
    api.to(device)
    model = api.synthesizer.tts_model
    wavs = [w for w in job.get("speaker_wav") or [] if w]
    speakers = model.speaker_manager.speakers if model.speaker_manager else {}
    if wavs:
        gpt_latent, speaker_emb = model.get_conditioning_latents(audio_path=wavs)
    else:
        name = job.get("speaker") or "Ana Florence"
        if name not in speakers:
            raise RuntimeError(f"unknown XTTS speaker {name!r}")
        gpt_latent, speaker_emb = speakers[name].values()
    lang = str(job.get("lang") or "en")
    lang = XTTS_LANG_IDS.get(lang, lang)
    rate = int(getattr(model.config.audio, "output_sample_rate", 24000) or 24000)
    opts = dict(job.get("options") or {})

    def speak(text: str) -> Any:
        out = model.inference(text, lang, gpt_latent, speaker_emb, **opts)
        wav = out["wav"]
        return wav.cpu().numpy() if hasattr(wav, "cpu") else wav

    return speak, rate, {"speakers": sorted(speakers), "device": device}


ENGINES: dict[str, Callable[[dict[str, Any]], Loaded]] = {
    "fake": _fake_engine,
    "xtts": _xtts_engine,
}


def run(job: dict[str, Any]) -> int:
    engine = str(job.get("engine") or "")
    if engine not in ENGINES:
        _emit({"error": f"unknown engine {engine!r}"})
        return 2
    chunks = [str(c) for c in job.get("chunks") or []]
    out_dir = Path(str(job.get("out_dir") or "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        speak, rate, info = ENGINES[engine](job)
        _emit({"loaded": True, **info})
        files: list[str] = []
        for i, text in enumerate(chunks, 1):
            path = out_dir / f"{i:04d}.wav"
            _write_wav(path, speak(text), rate)
            files.append(str(path))
            _emit({"done": i, "total": len(chunks)})
    except Exception as exc:  # noqa: BLE001 — reported to the parent
        logging.getLogger(__name__).exception("tts worker failed")
        _emit({"error": f"{type(exc).__name__}: {exc}"[:500]})
        return 1
    _emit({"ok": True, "files": files, "sample_rate": rate})
    return 0


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    try:
        job = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError as exc:
        _emit({"error": f"bad job: {exc}"})
        return 2
    return run(job)


if __name__ == "__main__":
    sys.exit(main())
