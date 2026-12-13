"""Speech engines next to Kokoro, and voice ids (docs/TTS.md).

Kokoro (:mod:`pawn_core.tts`) runs in-process and unloads after an idle
timeout. Heavier engines (XTTS-v2) run in :mod:`pawn_core.tts_worker`, one
short-lived process per job, so their weights never stay in RAM or VRAM.

A voice id is ``engine:voice`` (``xtts:davide``, ``kokoro:if_sara``,
``xtts:@Ana Florence`` for a built-in XTTS speaker). A plain value is a Kokoro
voice, which keeps old ``library.voices`` entries working.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ENGINES = ("kokoro", "xtts")

#: Languages Kokoro speaks (``pawn_core.tts._LANG_MAP`` base codes).
KOKORO_LANGS = ("en", "it", "fr", "es", "pt", "hi", "ja", "zh")
#: Languages XTTS-v2 speaks.
XTTS_LANGS = (
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "ja", "hu",
    "ko", "hi",
)  # fmt: skip
#: Kokoro voices offered per language (from Kokoro's VOICES.md; any id still works in config).
KOKORO_VOICES: dict[str, tuple[str, ...]] = {
    "en": ("af_heart", "af_bella", "af_nicole", "af_sarah", "am_michael", "am_fenrir", "am_puck"),
    "it": ("if_sara", "im_nicola"),
    "fr": ("ff_siwis",),
    "es": ("ef_dora", "em_alex", "em_santa"),
    "pt": ("pf_dora", "pm_alex", "pm_santa"),
    "hi": ("hf_alpha", "hf_beta", "hm_omega", "hm_psi"),
    "ja": ("jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"),
    "zh": ("zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi"),
}
#: XTTS per-language character limit is ~200–270 (Italian 213); stay under it.
XTTS_CHUNK_CHARS = 200

#: Built-in XTTS-v2 speakers (``speakers_xtts.pth`` of tts-hub/XTTS-v2).
XTTS_SPEAKERS: tuple[str, ...] = (
    "Aaron Dreschner",
    "Abrahan Mack",
    "Adde Michal",
    "Alexandra Hisakawa",
    "Alison Dietlinde",
    "Alma María",
    "Ana Florence",
    "Andrew Chipper",
    "Annmarie Nele",
    "Asya Anara",
    "Badr Odhiambo",
    "Baldur Sanjin",
    "Barbora MacLean",
    "Brenda Stern",
    "Camilla Holmström",
    "Chandra MacFarland",
    "Claribel Dervla",
    "Craig Gutsy",
    "Daisy Studious",
    "Damien Black",
    "Damjan Chapman",
    "Dionisio Schuyler",
    "Eugenio Mataracı",
    "Ferran Simen",
    "Filip Traverse",
    "Gilberto Mathias",
    "Gitta Nikolina",
    "Gracie Wise",
    "Henriette Usha",
    "Ige Behringer",
    "Ilkin Urbano",
    "Kazuhiko Atallah",
    "Kumar Dahl",
    "Lidiya Szekeres",
    "Lilya Stainthorpe",
    "Ludvig Milivoj",
    "Luis Moray",
    "Maja Ruoho",
    "Marcos Rudaski",
    "Narelle Moon",
    "Nova Hogarth",
    "Rosemary Okafor",
    "Royston Min",
    "Sofia Hellen",
    "Suad Qasim",
    "Szofi Granger",
    "Tammie Ema",
    "Tammy Grit",
    "Tanja Adelina",
    "Torcull Diarmuid",
    "Uta Obando",
    "Viktor Eka",
    "Viktor Menelaos",
    "Vjollca Johnnie",
    "Wulf Carlevaro",
    "Xavier Hayasaka",
    "Zacharie Aimilios",
    "Zofija Kendrick",
)
#: Built-in XTTS speakers are written ``xtts:@Name`` to tell them from cloned voices.
BUILTIN_PREFIX = "@"

_SEMAPHORES: dict[str, threading.Semaphore] = {}
_SEM_LOCK = threading.Lock()


class TTSWorkerError(RuntimeError):
    pass


def parse_voice(value: Optional[str]) -> tuple[str, str]:
    """``"xtts:davide"`` → ``("xtts", "davide")``; ``"af_heart"`` → ``("kokoro", "af_heart")``;
    ``""`` → ``("", "")``."""
    value = (value or "").strip()
    if not value:
        return "", ""
    engine, sep, voice = value.partition(":")
    if sep and engine.lower() in ENGINES:
        return engine.lower(), voice.strip()
    return "kokoro", value


def format_voice(engine: str, voice: str) -> str:
    return f"{engine}:{voice}" if voice else engine


def engine_langs(engine: str) -> tuple[str, ...]:
    return XTTS_LANGS if engine == "xtts" else KOKORO_LANGS


def chunk_chars(engine: str) -> int:
    return XTTS_CHUNK_CHARS if engine == "xtts" else 700


def _tts_cfg(cfg: Any) -> Any:
    return getattr(cfg, "tts", None)


def xtts_cfg(cfg: Any) -> Any:
    return getattr(_tts_cfg(cfg), "xtts", None)


def xtts_enabled(cfg: Any) -> bool:
    x = xtts_cfg(cfg)
    return bool(x is not None and getattr(x, "enabled", False))


def available_engines(cfg: Any) -> list[str]:
    """Engines a narration may use: Kokoro always, XTTS when enabled."""
    return ["kokoro"] + (["xtts"] if xtts_enabled(cfg) else [])


def worker_python(cfg: Any) -> str:
    x = xtts_cfg(cfg)
    return str(getattr(x, "python", "") or "") or sys.executable


def _semaphore(engine: str) -> threading.Semaphore:
    with _SEM_LOCK:
        return _SEMAPHORES.setdefault(engine, threading.Semaphore(1))


@dataclass
class WorkerResult:
    wavs: list[bytes]
    sample_rate: int
    info: dict[str, Any] = field(default_factory=dict)


class SubprocessTTS:
    """Runs one job in ``python -m pawn_core.tts_worker`` and waits for it.

    One job per engine at a time (a process-wide semaphore), so two
    narrations never load two copies of the model."""

    def __init__(
        self,
        engine: str,
        *,
        python: Optional[str] = None,
        model: str = "",
        device: str = "cpu",
        timeout_s: float = 1800.0,
        accept_license: bool = False,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        self.engine = engine
        self.python = python or sys.executable
        self.model = model
        self.device = device
        self.timeout_s = timeout_s
        self.accept_license = accept_license
        self.extra = dict(extra or {})

    def run(
        self,
        chunks: list[str],
        *,
        lang: str,
        speaker: str = "",
        speaker_wav: Optional[list[str]] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        on_loaded: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> WorkerResult:
        import soundfile as sf  # noqa: PLC0415

        sem = _semaphore(self.engine)
        with sem, tempfile.TemporaryDirectory(prefix="pawn-tts-") as tmp:
            job = {
                "engine": self.engine,
                "model": self.model,
                "device": self.device,
                "lang": lang,
                "speaker": speaker,
                "speaker_wav": list(speaker_wav or []),
                "chunks": list(chunks),
                "out_dir": tmp,
                "accept_license": self.accept_license,
                **self.extra,
            }
            env = dict(os.environ)
            env.setdefault("PYTHONUNBUFFERED", "1")
            proc = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
                [self.python, "-m", "pawn_core.tts_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            stderr_tail: list[str] = []

            def drain_stderr() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    stderr_tail.append(line.rstrip())
                    del stderr_tail[:-40]

            err_thread = threading.Thread(target=drain_stderr, daemon=True)
            err_thread.start()
            timer = threading.Timer(self.timeout_s, proc.kill)
            timer.start()
            started = time.monotonic()
            final: dict[str, Any] = {}
            info: dict[str, Any] = {}
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(job))
                proc.stdin.close()
                for line in proc.stdout:
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if msg.get("loaded"):
                        info = {k: v for k, v in msg.items() if k != "loaded"}
                        if on_loaded:
                            on_loaded(info)
                    elif "done" in msg and progress:
                        progress(int(msg["done"]), int(msg["total"]))
                    elif "ok" in msg or "error" in msg:
                        final = msg
                proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                err_thread.join(timeout=2)
            if final.get("error"):
                raise TTSWorkerError(str(final["error"]))
            if not final.get("ok"):
                if time.monotonic() - started >= self.timeout_s:
                    raise TTSWorkerError(
                        f"{self.engine} worker timed out after {self.timeout_s:.0f}s"
                    )
                tail = " | ".join(stderr_tail[-3:])
                raise TTSWorkerError(
                    f"{self.engine} worker exited with code {proc.returncode}"
                    + (f": {tail[-300:]}" if tail else "")
                )
            wavs: list[bytes] = []
            rate = int(final.get("sample_rate") or 24000)
            for path in final.get("files") or []:
                data, rate = sf.read(path, dtype="float32")
                buf = io.BytesIO()
                sf.write(buf, data, rate, format="WAV", subtype="PCM_16")
                wavs.append(buf.getvalue())
            return WorkerResult(wavs=wavs, sample_rate=rate, info=info)


def xtts_worker(cfg: Any) -> SubprocessTTS:
    """The XTTS worker configured under ``tts.xtts`` (sallama's, with
    ``models.speech_server``)."""
    x = xtts_cfg(cfg)
    if x is None or not getattr(x, "enabled", False):
        raise TTSWorkerError("XTTS is off; set tts.xtts.enabled: true")
    from pawn_core import speech_client  # noqa: PLC0415

    if speech_client.enabled():  # sallama runs it (tts/xtts-v2); the licence is accepted there
        return speech_client.RemoteXTTS()  # type: ignore[return-value]
    return SubprocessTTS(
        "xtts",
        python=worker_python(cfg),
        model=str(x.model),
        device=str(x.device or "cpu"),
        timeout_s=float(x.timeout_s or 1800),
        accept_license=bool(x.accept_license),
    )


def worker_for(cfg: Any, engine: str) -> SubprocessTTS:
    if engine == "xtts":
        return xtts_worker(cfg)
    raise TTSWorkerError(f"{engine} does not run in a worker")


def xtts_importable(python: Optional[str] = None) -> bool:
    """True when ``coqui-tts`` imports in ``python`` (cached per interpreter)."""
    python = python or sys.executable
    if python in _IMPORTABLE:
        return _IMPORTABLE[python]
    if python == sys.executable:
        import importlib.util  # noqa: PLC0415

        ok = importlib.util.find_spec("TTS") is not None
    else:
        try:
            ok = (
                subprocess.run(  # noqa: S603 — fixed argv
                    [
                        python,
                        "-c",
                        "import importlib.util,sys;"
                        "sys.exit(0 if importlib.util.find_spec('TTS') else 1)",
                    ],
                    capture_output=True,
                    timeout=30,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _IMPORTABLE[python] = ok
    return ok


_IMPORTABLE: dict[str, bool] = {}


def voices_dir(cfg: Any) -> Path:
    raw = str(getattr(_tts_cfg(cfg), "voices_dir", "") or "")
    if raw:
        return Path(raw).expanduser()
    from pawn_agent.utils.config import state_dir_of  # noqa: PLC0415

    return state_dir_of(cfg) / "voices"
