"""Transcription engine using Nvidia Parakeet (NeMo) or faster-whisper.

Moved here from pawn_diarize/core/transcription.py so both pawn_diarize and
pawn_agent can import it without duplication.  pawn_diarize re-exports this
module for backward compatibility.
"""

import contextlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

_NEMO_LOGGERS = (
    "nemo_logger",
    "nemo",
    "pytorch_lightning",
    "lightning",
    "lightning.pytorch",
    "torch",
)

_DEFAULT_TRANSCRIPTION_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
_DEFAULT_TRANSCRIPTION_BACKEND = "nemo"
_DEFAULT_WHISPER_MODEL = "large-v3"


def _is_oom(exc: Exception) -> bool:
    """Return True when *exc* is a CUDA out-of-memory error.

    Covers both ``torch.OutOfMemoryError`` (PyTorch >= 2.0) and the older
    ``RuntimeError: CUDA out of memory`` form.
    """
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _is_retryable_device_error(exc: Exception) -> bool:
    """True when falling through to the next CUDA device / CPU may help."""
    if _is_oom(exc):
        return True
    msg = str(exc).lower()
    return "unsupported device" in msg or "invalid device" in msg


def _whisper_device_kwargs(device: str) -> Dict[str, Any]:
    """Map ``cuda`` / ``cuda:N`` / ``cpu`` to faster-whisper constructor kwargs.

    CTranslate2 only accepts ``device`` in {``cuda``, ``cpu``}; multi-GPU uses
    ``device_index``. Passing ``cuda:1`` raises ``unsupported device cuda:1``.
    """
    if device == "cpu":
        return {"device": "cpu", "device_index": 0}
    if device == "cuda":
        return {"device": "cuda", "device_index": 0}
    if device.startswith("cuda:"):
        try:
            idx = int(device.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device id: {device!r}") from exc
        return {"device": "cuda", "device_index": idx}
    return {"device": device}


@contextlib.contextmanager  # type: ignore[misc]
def _quiet_nemo():  # type: ignore[return]
    """Suppress NeMo noise: redirect stdout/stderr to devnull and raise log levels.

    NeMo's Logger caches ``StreamHandler(sys.stderr)`` objects.  If those
    handlers are (re)created while stderr points at our temporary ``devnull``,
    they keep that closed file after we restore the real streams — every later
    ``logging.warning`` then raises ``ValueError: I/O operation on closed file``.
    Always rebind NeMo stream handlers to the live stdout/stderr before closing
    the temporary null device.
    """
    import logging

    for name in _NEMO_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)

    old_nemo_verbosity = None
    try:
        from nemo.utils import logging as nemo_logging  # noqa: PLC0415

        old_nemo_verbosity = nemo_logging.get_verbosity()
        nemo_logging.set_verbosity(logging.ERROR)
    except Exception:
        nemo_logging = None  # type: ignore[assignment]

    devnull = open(os.devnull, "w")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = devnull, devnull
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        # Rebind *before* closing null so handlers never keep a closed stream.
        _rebind_nemo_stream_handlers()
        try:
            devnull.close()
        except Exception:
            pass
        _rebind_nemo_stream_handlers()
        if nemo_logging is not None and old_nemo_verbosity is not None:
            try:
                nemo_logging.set_verbosity(old_nemo_verbosity)
            except Exception:
                pass
        for name in _NEMO_LOGGERS:
            logging.getLogger(name).setLevel(logging.ERROR)


def _rebind_nemo_stream_handlers() -> None:
    """Point NeMo / stdlib stream handlers at the current sys.stdout/stderr."""
    import logging

    try:
        from nemo.utils import logging as nemo_logging  # noqa: PLC0415

        if hasattr(nemo_logging, "remove_stream_handlers") and hasattr(
            nemo_logging, "add_stream_handlers"
        ):
            nemo_logging.remove_stream_handlers()
            nemo_logging.add_stream_handlers()
    except Exception:
        pass

    def _drop_closed(logger: logging.Logger) -> None:
        for handler in list(logger.handlers):
            stream = getattr(handler, "stream", None)
            if stream is not None and getattr(stream, "closed", False):
                try:
                    logger.removeHandler(handler)
                    handler.close()
                except Exception:
                    pass

    _drop_closed(logging.getLogger())
    for name in _NEMO_LOGGERS:
        _drop_closed(logging.getLogger(name))
    try:
        from nemo.utils import logging as nemo_logging  # noqa: PLC0415

        inner = getattr(nemo_logging, "_logger", None)
        if inner is not None:
            _drop_closed(inner)
    except Exception:
        pass


@contextlib.contextmanager  # type: ignore[misc]
def _maybe_quiet(verbose: bool):  # type: ignore[return]
    """Enter _quiet_nemo() only when verbose is False."""
    if verbose:
        yield
    else:
        with _quiet_nemo():
            yield


@contextlib.contextmanager  # type: ignore[misc]
def quiet_nemo_loggers(level: Optional[int] = None):  # type: ignore[return]
    """Raise NeMo logger levels without redirecting stdout/stderr.

    Use around Sortformer ``diarize()`` so Lhotse "ignored keys" warnings stay
    quiet while tqdm progress bars still render.
    """
    import logging

    target = logging.ERROR if level is None else level
    previous: Dict[str, int] = {}
    for name in _NEMO_LOGGERS:
        lg = logging.getLogger(name)
        previous[name] = lg.level
        lg.setLevel(target)

    old_nemo_verbosity = None
    nemo_logging = None
    try:
        from nemo.utils import logging as nemo_logging  # noqa: PLC0415

        old_nemo_verbosity = nemo_logging.get_verbosity()
        nemo_logging.set_verbosity(target)
    except Exception:
        pass

    _rebind_nemo_stream_handlers()
    try:
        yield
    finally:
        if nemo_logging is not None and old_nemo_verbosity is not None:
            try:
                nemo_logging.set_verbosity(old_nemo_verbosity)
            except Exception:
                pass
        for name, prev in previous.items():
            logging.getLogger(name).setLevel(prev)
        _rebind_nemo_stream_handlers()


class TranscriptionEngine:
    """Engine for audio transcription.

    Supports two backends selectable via the *backend* parameter:

    * ``"nemo"`` (default) — Nvidia NeMo Parakeet model.
    * ``"whisper"`` — faster-whisper (CTranslate2-based, word timestamps native).
    """

    def __init__(
        self,
        device: str = "cuda",
        verbose: bool = False,
        backend: str = _DEFAULT_TRANSCRIPTION_BACKEND,
        model_name: str = _DEFAULT_TRANSCRIPTION_MODEL,
        whisper_model_name: str = _DEFAULT_WHISPER_MODEL,
        language: Optional[str] = None,
    ):
        """Initialise the transcription engine.

        Args:
            device: Device to use (``"cuda"`` or ``"cpu"``)
            verbose: Show NeMo/library log output (default: suppressed)
            backend: Transcription backend — ``"nemo"`` (Parakeet) or
                ``"whisper"`` (faster-whisper).
            model_name: NeMo ASR model identifier (ignored for whisper backend).
            whisper_model_name: faster-whisper model size or path (ignored for
                nemo backend).
            language: Optional BCP-47 / Whisper language code (e.g. ``"it"``).
                Applied only for the whisper backend; NeMo auto-detects.
        """
        self.model: Optional[Any] = None          # NeMo model
        self.whisper_model: Optional[Any] = None  # faster-whisper model
        self.device = device
        self.verbose = verbose
        self.backend = backend.lower()
        self.model_name = model_name
        self.whisper_model_name = whisper_model_name
        self.language = (language or "").strip() or None
        if self.backend not in ("nemo", "whisper"):
            raise ValueError(
                f"Unknown transcription backend: {backend!r}. Choose 'nemo' or 'whisper'."
            )

    def _cuda_fallback_devices(self) -> List[str]:
        """Return an ordered list of CUDA devices to try, starting from self.device.

        If self.device is ``"cpu"`` the list contains only ``"cpu"``.  For any
        CUDA device the list starts with the configured device and continues
        with every other available GPU in index order so that a single OOM on
        the primary GPU automatically retries on the next one.
        """
        if self.device == "cpu":
            return ["cpu"]

        try:
            import torch  # noqa: PLC0415
            num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except ImportError:
            return [self.device]

        # Normalise "cuda" → "cuda:0"
        primary = "cuda:0" if self.device == "cuda" else self.device
        try:
            primary_idx = int(primary.split(":")[1])
        except (IndexError, ValueError):
            return [self.device]

        devices = [primary]
        for i in range(num_gpus):
            if i != primary_idx:
                devices.append(f"cuda:{i}")
        return devices

    def _initialize_model(self) -> None:
        """Load the NeMo transcription model (lazy loading)."""
        if self.model is not None:
            return

        from pawn_core import speech_client  # noqa: PLC0415

        if speech_client.enabled():
            self.model = speech_client.RemoteASRModel(self.model_name)
            self.device = "sallama"
            return

        with _maybe_quiet(self.verbose):
            import nemo.collections.asr as nemo_asr  # noqa: F401  # lazy import

        last_error: Optional[Exception] = None
        for device in self._cuda_fallback_devices():
            print(f"Loading transcription model: {self.model_name}")
            print(f"Using device: {device}")
            try:
                with _maybe_quiet(self.verbose):
                    self.model = nemo_asr.models.ASRModel.from_pretrained(
                        model_name=self.model_name,
                        map_location=device,
                    )

                if device == "cpu":
                    self.model = self.model.cpu()
                else:
                    self.model = self.model.to(device)

                self.device = device
                print("Transcription model loaded successfully")
                return
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                print(f"CUDA OOM on {device}, trying next available GPU…")
                self.model = None
                last_error = exc

        raise RuntimeError(
            "All CUDA devices exhausted (OOM on each). Last error: " + str(last_error)
        ) from last_error

    # ── Whisper backend ───────────────────────────────────────────────────────

    def _initialize_whisper_model(self) -> None:
        """Lazy-load the faster-whisper model."""
        if self.whisper_model is not None:
            return

        from pawn_core import speech_client  # noqa: PLC0415

        if speech_client.enabled():
            self.whisper_model = "sallama"  # _transcribe_whisper_single sends the audio there
            self.device = "sallama"
            return

        from faster_whisper import WhisperModel  # noqa: F401  # lazy import

        candidates = list(self._cuda_fallback_devices())
        if candidates[-1] != "cpu":
            candidates.append("cpu")

        last_error: Optional[Exception] = None
        for device in candidates:
            print(f"Loading Whisper model: {self.whisper_model_name}")
            print(f"Using device: {device}")
            fw_kwargs = _whisper_device_kwargs(device)
            compute_type = "float16" if fw_kwargs.get("device") != "cpu" else "int8"
            try:
                self.whisper_model = WhisperModel(
                    self.whisper_model_name,
                    compute_type=compute_type,
                    **fw_kwargs,
                )
                self.device = device
                print("Whisper model loaded successfully")
                return
            except Exception as exc:
                if not _is_retryable_device_error(exc):
                    raise
                print(
                    f"Whisper init failed on {device} ({exc}); trying next device…"
                )
                self.whisper_model = None
                last_error = exc

        raise RuntimeError(
            "All devices exhausted for Whisper. Last error: " + str(last_error)
        ) from last_error

    def _transcribe_whisper_single(
        self, audio_path: str, include_timestamps: bool = True
    ) -> Dict[str, Any]:
        """Transcribe one audio file via faster-whisper and normalise to the internal schema."""
        self._initialize_whisper_model()
        if self.whisper_model == "sallama":
            from pawn_core import speech_client  # noqa: PLC0415

            result = speech_client.transcribe_file(
                audio_path, self.whisper_model_name, self.language, include_timestamps
            )
            if include_timestamps:
                result["char_timestamps"] = []
            return result
        kwargs: Dict[str, Any] = {
            "word_timestamps": include_timestamps,
            "beam_size": 5,
        }
        if self.language:
            kwargs["language"] = self.language
        segments_gen, _ = self.whisper_model.transcribe(audio_path, **kwargs)

        segments = list(segments_gen)

        text = " ".join(seg.text.strip() for seg in segments)
        result: Dict[str, Any] = {"text": text}

        if include_timestamps:
            word_timestamps: List[Dict[str, Any]] = []
            segment_timestamps: List[Dict[str, Any]] = []
            for seg in segments:
                segment_timestamps.append(
                    {"start": seg.start, "end": seg.end, "segment": seg.text.strip()}
                )
                for w in (seg.words or []):
                    word_timestamps.append(
                        {"word": w.word.strip(), "start": w.start, "end": w.end}
                    )
            result["word_timestamps"] = word_timestamps
            result["segment_timestamps"] = segment_timestamps
            result["char_timestamps"] = []

        return result

    def _transcribe_whisper_batch(
        self,
        audio_paths: List[str],
        include_timestamps: bool = True,
    ) -> List[Dict[str, Any]]:
        """Transcribe a list of independent files with the Whisper backend."""
        self._initialize_whisper_model()
        print(f"Transcribing {len(audio_paths)} file(s) [whisper]...")
        all_results: List[Dict[str, Any]] = []
        for audio_path in audio_paths:
            chunk_paths = self._preprocess_audio(audio_path, chunk_duration=None)
            try:
                result = self._transcribe_whisper_single(chunk_paths[0], include_timestamps)
                all_results.append(result)
            finally:
                for cp in chunk_paths:
                    if cp != audio_path:
                        try:
                            os.unlink(cp)
                        except Exception:
                            pass
        return all_results

    def _transcribe_whisper_conversation(
        self,
        audio_paths: List[str],
        include_timestamps: bool = True,
    ) -> Dict[str, Any]:
        """Transcribe multiple files as one conversation with the Whisper backend."""
        self._initialize_whisper_model()
        combined_text: List[str] = []
        combined_words: List[Dict[str, Any]] = []
        combined_segs: List[Dict[str, Any]] = []
        file_offsets: List[Dict[str, Any]] = []
        time_offset = 0.0

        for file_idx, audio_path in enumerate(audio_paths):
            print(f"Transcribing file {file_idx + 1}/{len(audio_paths)}: {audio_path} [whisper]")
            audio_data, sr = sf.read(audio_path)
            file_duration = len(audio_data) / sr
            file_offset_start = time_offset

            chunk_paths = self._preprocess_audio(audio_path, chunk_duration=None)
            try:
                result = self._transcribe_whisper_single(chunk_paths[0], include_timestamps)
                combined_text.append(result["text"])
                if include_timestamps:
                    for w in result.get("word_timestamps", []):
                        wc = w.copy()
                        wc["start"] += time_offset
                        wc["end"] += time_offset
                        combined_words.append(wc)
                    for s in result.get("segment_timestamps", []):
                        sc = s.copy()
                        sc["start"] += time_offset
                        sc["end"] += time_offset
                        combined_segs.append(sc)
            finally:
                for cp in chunk_paths:
                    if cp != audio_path:
                        try:
                            os.unlink(cp)
                        except Exception:
                            pass

            file_offsets.append(
                {"path": audio_path, "start": file_offset_start, "end": file_offset_start + file_duration}
            )
            time_offset += file_duration

        result_dict: Dict[str, Any] = {
            "text": " ".join(combined_text),
            "file_offsets": file_offsets,
        }
        if include_timestamps:
            result_dict["word_timestamps"] = combined_words
            result_dict["segment_timestamps"] = combined_segs
            result_dict["char_timestamps"] = []
        return result_dict

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def _preprocess_audio(self, audio_path: str, chunk_duration: Optional[float] = None) -> List[str]:
        """Preprocess audio file to mono and optionally split into chunks.

        Args:
            audio_path: Path to input audio file
            chunk_duration: Duration of each chunk in seconds (None for no chunking)

        Returns:
            List of paths to processed audio chunks
        """
        audio, sample_rate = sf.read(audio_path)

        if audio.ndim == 1:
            duration = len(audio) / sample_rate
        else:
            duration = len(audio) / sample_rate

        if audio.ndim > 1 and audio.shape[1] > 1:
            print(f"Converting {audio.shape[1]}-channel audio to mono...")
            audio = np.mean(audio, axis=1)

        if not chunk_duration or duration <= chunk_duration:
            if audio.ndim > 1:
                temp_file = tempfile.NamedTemporaryFile(
                    delete=False, suffix=".wav", mode="wb"
                )
                temp_file.close()
                sf.write(temp_file.name, audio, sample_rate)
                return [temp_file.name]
            return [audio_path]

        print(f"Splitting audio ({duration:.1f}s) into chunks of {chunk_duration}s...")
        chunk_paths = []
        samples_per_chunk = int(chunk_duration * sample_rate)
        num_chunks = int(np.ceil(len(audio) / samples_per_chunk))

        for i in range(num_chunks):
            start_sample = i * samples_per_chunk
            end_sample = min((i + 1) * samples_per_chunk, len(audio))
            chunk = audio[start_sample:end_sample]

            temp_file = tempfile.NamedTemporaryFile(
                delete=False, suffix=f"_chunk_{i}.wav", mode="wb"
            )
            temp_file.close()
            sf.write(temp_file.name, chunk, sample_rate)
            chunk_paths.append(temp_file.name)
            print(f"  Chunk {i+1}/{num_chunks}: {len(chunk)/sample_rate:.1f}s")

        return chunk_paths

    def transcribe(
        self,
        audio_paths: List[str],
        include_timestamps: bool = True,
        chunk_duration: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Transcribe audio files.

        Args:
            audio_paths: List of paths to audio files
            include_timestamps: Whether to include word-level timestamps
            chunk_duration: Duration of each chunk in seconds (splits long files
                to avoid OOM).  Ignored by the ``whisper`` backend.

        Returns:
            List of transcription results with timestamps if requested
        """
        if self.backend == "whisper":
            return self._transcribe_whisper_batch(audio_paths, include_timestamps)

        self._initialize_model()
        print(f"Transcribing {len(audio_paths)} file(s)...")

        all_results = []

        for audio_path in audio_paths:
            chunk_paths = self._preprocess_audio(audio_path, chunk_duration=chunk_duration)

            try:
                if len(chunk_paths) == 1:
                    with _maybe_quiet(self.verbose):
                        output = self.model.transcribe(
                            chunk_paths, timestamps=include_timestamps, batch_size=1
                        )

                    result = output[0]
                    result_dict = {
                        "text": result.text if hasattr(result, "text") else str(result),
                    }

                    if include_timestamps and hasattr(result, "timestamp"):
                        result_dict["word_timestamps"] = result.timestamp.get("word", [])
                        result_dict["segment_timestamps"] = result.timestamp.get("segment", [])
                        result_dict["char_timestamps"] = result.timestamp.get("char", [])

                    all_results.append(result_dict)
                else:
                    print(f"Processing {len(chunk_paths)} chunks...")
                    combined_text = []
                    combined_word_timestamps = []
                    combined_segment_timestamps = []
                    combined_char_timestamps = []
                    time_offset = 0.0

                    for i, chunk_path in enumerate(chunk_paths):
                        print(f"  Transcribing chunk {i+1}/{len(chunk_paths)}...")
                        with _maybe_quiet(self.verbose):
                            output = self.model.transcribe(
                                [chunk_path], timestamps=include_timestamps, batch_size=1
                            )

                        result = output[0]
                        chunk_text = result.text if hasattr(result, "text") else str(result)
                        combined_text.append(chunk_text)

                        if include_timestamps and hasattr(result, "timestamp"):
                            for word in result.timestamp.get("word", []):
                                word_copy = word.copy()
                                word_copy["start"] = word.get("start", 0) + time_offset
                                word_copy["end"] = word.get("end", 0) + time_offset
                                combined_word_timestamps.append(word_copy)

                            for seg in result.timestamp.get("segment", []):
                                seg_copy = seg.copy()
                                seg_copy["start"] = seg.get("start", 0) + time_offset
                                seg_copy["end"] = seg.get("end", 0) + time_offset
                                combined_segment_timestamps.append(seg_copy)

                            for char in result.timestamp.get("char", []):
                                char_copy = char.copy()
                                char_copy["start"] = char.get("start", 0) + time_offset
                                char_copy["end"] = char.get("end", 0) + time_offset
                                combined_char_timestamps.append(char_copy)

                        time_offset += chunk_duration

                    result_dict = {"text": " ".join(combined_text)}

                    if include_timestamps:
                        result_dict["word_timestamps"] = combined_word_timestamps
                        result_dict["segment_timestamps"] = combined_segment_timestamps
                        result_dict["char_timestamps"] = combined_char_timestamps

                    all_results.append(result_dict)

            finally:
                for chunk_path in chunk_paths:
                    if chunk_path != audio_path:
                        try:
                            os.unlink(chunk_path)
                        except Exception:
                            pass

        return all_results

    def transcribe_conversation(
        self,
        audio_paths: List[str],
        include_timestamps: bool = True,
        chunk_duration: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Transcribe multiple audio files as a single ordered conversation.

        Each file is treated as the next sequential chunk of the same recording.
        Timestamps from later files are shifted by the cumulative duration of all
        preceding files so the merged result has a continuous timeline.

        Args:
            audio_paths: Ordered list of audio file paths
            include_timestamps: Whether to include word/segment-level timestamps
            chunk_duration: Per-file chunk splitting duration (to avoid OOM).
                Ignored by the ``whisper`` backend.

        Returns:
            Single transcription result dict with keys:
                - text: full concatenated transcript
                - word_timestamps, segment_timestamps, char_timestamps (if requested)
                - file_offsets: list of {path, start, end} per file
        """
        if self.backend == "whisper":
            return self._transcribe_whisper_conversation(audio_paths, include_timestamps)

        self._initialize_model()

        combined_text: List[str] = []
        combined_words: List[Dict[str, Any]] = []
        combined_segs: List[Dict[str, Any]] = []
        combined_chars: List[Dict[str, Any]] = []
        file_offsets: List[Dict[str, Any]] = []
        time_offset = 0.0

        for file_idx, audio_path in enumerate(audio_paths):
            print(f"Transcribing file {file_idx + 1}/{len(audio_paths)}: {audio_path}")

            audio_data, sr = sf.read(audio_path)
            file_duration = len(audio_data) / sr

            chunk_paths = self._preprocess_audio(audio_path, chunk_duration=chunk_duration)

            try:
                file_text: List[str] = []
                file_offset_start = time_offset

                if len(chunk_paths) == 1:
                    with _maybe_quiet(self.verbose):
                        output = self.model.transcribe(
                            chunk_paths, timestamps=include_timestamps, batch_size=1
                        )
                    result = output[0]
                    file_text.append(result.text if hasattr(result, "text") else str(result))

                    if include_timestamps and hasattr(result, "timestamp"):
                        for w in result.timestamp.get("word", []):
                            wc = w.copy()
                            wc["start"] = w.get("start", 0) + time_offset
                            wc["end"] = w.get("end", 0) + time_offset
                            combined_words.append(wc)
                        for s in result.timestamp.get("segment", []):
                            sc = s.copy()
                            sc["start"] = s.get("start", 0) + time_offset
                            sc["end"] = s.get("end", 0) + time_offset
                            combined_segs.append(sc)
                        for c in result.timestamp.get("char", []):
                            cc = c.copy()
                            cc["start"] = c.get("start", 0) + time_offset
                            cc["end"] = c.get("end", 0) + time_offset
                            combined_chars.append(cc)
                else:
                    inner_offset = time_offset
                    for i, chunk_path in enumerate(chunk_paths):
                        print(f"  Chunk {i + 1}/{len(chunk_paths)}…")
                        with _maybe_quiet(self.verbose):
                            output = self.model.transcribe(
                                [chunk_path], timestamps=include_timestamps, batch_size=1
                            )
                        result = output[0]
                        file_text.append(result.text if hasattr(result, "text") else str(result))

                        if include_timestamps and hasattr(result, "timestamp"):
                            for w in result.timestamp.get("word", []):
                                wc = w.copy()
                                wc["start"] = w.get("start", 0) + inner_offset
                                wc["end"] = w.get("end", 0) + inner_offset
                                combined_words.append(wc)
                            for s in result.timestamp.get("segment", []):
                                sc = s.copy()
                                sc["start"] = s.get("start", 0) + inner_offset
                                sc["end"] = s.get("end", 0) + inner_offset
                                combined_segs.append(sc)
                            for c in result.timestamp.get("char", []):
                                cc = c.copy()
                                cc["start"] = c.get("start", 0) + inner_offset
                                cc["end"] = c.get("end", 0) + inner_offset
                                combined_chars.append(cc)

                        inner_offset += chunk_duration or file_duration
            finally:
                for chunk_path in chunk_paths:
                    if chunk_path != audio_path:
                        try:
                            os.unlink(chunk_path)
                        except Exception:
                            pass

            combined_text.append(" ".join(file_text))
            file_offsets.append(
                {"path": audio_path, "start": file_offset_start, "end": file_offset_start + file_duration}
            )
            time_offset += file_duration

        result_dict: Dict[str, Any] = {
            "text": " ".join(combined_text),
            "file_offsets": file_offsets,
        }
        if include_timestamps:
            result_dict["word_timestamps"] = combined_words
            result_dict["segment_timestamps"] = combined_segs
            result_dict["char_timestamps"] = combined_chars

        return result_dict

    def transcribe_with_segments(
        self, audio_path: str, chunk_duration: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Transcribe audio and return segment-level results.

        Args:
            audio_path: Path to audio file
            chunk_duration: Duration of each chunk in seconds (splits long files
                to avoid OOM).  Ignored by the ``whisper`` backend.

        Returns:
            List of segment dictionaries with timing and text
        """
        if self.backend == "whisper":
            result = self._transcribe_whisper_single(audio_path, include_timestamps=True)
            return result.get("segment_timestamps", [])

        self._initialize_model()

        chunk_paths = self._preprocess_audio(audio_path, chunk_duration=chunk_duration)

        try:
            if len(chunk_paths) == 1:
                with _maybe_quiet(self.verbose):
                    output = self.model.transcribe([chunk_paths[0]], timestamps=True)

                if not output or not hasattr(output[0], "timestamp"):
                    return []

                return output[0].timestamp.get("segment", [])
            else:
                all_segments = []
                time_offset = 0.0

                for chunk_path in chunk_paths:
                    with _maybe_quiet(self.verbose):
                        output = self.model.transcribe([chunk_path], timestamps=True)

                    if output and hasattr(output[0], "timestamp"):
                        for seg in output[0].timestamp.get("segment", []):
                            seg_copy = seg.copy()
                            seg_copy["start"] = seg.get("start", 0) + time_offset
                            seg_copy["end"] = seg.get("end", 0) + time_offset
                            all_segments.append(seg_copy)

                    time_offset += chunk_duration

                return all_segments
        finally:
            for chunk_path in chunk_paths:
                if chunk_path != audio_path:
                    try:
                        os.unlink(chunk_path)
                    except Exception:
                        pass
