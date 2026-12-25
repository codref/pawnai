"""Queue listener for Pawn Diarize.

Consumes messages from a pawn-queue topic and dispatches them to the
appropriate core function.  Each message payload is a structured dict with at
minimum a ``command`` key whose value matches a Pawn Diarize CLI command name
(e.g. ``transcribe-diarize``).  Additional keys are the command's parameters.
Unrecognised keys are silently ignored; omitted parameters fall back to the
per-command defaults defined in :data:`COMMAND_DEFAULTS`.

Concurrency / long-running jobs
---------------------------------
pawn-queue's ``consumer.listen()`` keeps the lease alive via a background
``_lease_refresher`` task, so jobs that take several minutes (e.g. CPU-based
diarization) will not be re-queued while the handler is executing.  Set
``visibility_timeout_seconds`` to at least as long as your longest expected
job in the ``diarize_queue:`` section of ``pawnai.yaml``.

Usage::

    import asyncio
    from pawn_diarize.core.config import AppConfig
    from pawn_diarize.core.queue_listener import start_listener

    asyncio.run(start_listener(AppConfig()))
"""

from __future__ import annotations

import asyncio
import gc
import logging
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Model cache — keeps loaded engine instances alive between jobs and releases
# them after a configurable idle period.
# ──────────────────────────────────────────────────────────────────────────────


class ModelCache:
    """Cache loaded ML engine instances between queue jobs.

    Engines are created on first use and reused for subsequent jobs with
    matching parameters.  Call :meth:`release` to free GPU/CPU memory.
    """

    def __init__(self) -> None:
        self._transcription_engine: Optional[Any] = None
        self._transcription_key: Optional[Tuple[str, str]] = None
        self._diarization_engine: Optional[Any] = None
        self._diarization_key: Optional[Optional[str]] = None

    @property
    def has_models(self) -> bool:
        return self._transcription_engine is not None or self._diarization_engine is not None

    def get_transcription_engine(
        self, device: str, backend: str, language: Optional[str] = None
    ) -> Any:
        """Return a cached (or newly created) :class:`TranscriptionEngine`."""
        key: Tuple[str, str] = (device, backend)
        if self._transcription_engine is None or self._transcription_key != key:
            from .transcription import TranscriptionEngine

            logger.info(
                "ModelCache: loading TranscriptionEngine (device=%s, backend=%s)",
                device,
                backend,
            )
            self._transcription_engine = TranscriptionEngine(device=device, backend=backend)
            self._transcription_key = key
        lang = (language or "").strip() or None
        self._transcription_engine.language = lang
        return self._transcription_engine

    def get_diarization_engine(self, device: str) -> Any:
        """Return a cached (or newly created) :class:`DiarizationEngine`."""
        diarize_device: Optional[str] = device if device != "cpu" else None
        if self._diarization_engine is None or self._diarization_key != diarize_device:
            from .diarization import DiarizationEngine

            logger.info(
                "ModelCache: loading DiarizationEngine (device=%s)",
                diarize_device,
            )
            self._diarization_engine = DiarizationEngine(device=diarize_device)
            self._diarization_key = diarize_device
        return self._diarization_engine

    def release(self) -> None:
        """Drop all cached engine references and free GPU memory."""
        if not self.has_models:
            return
        logger.info("ModelCache: releasing ML models from memory")
        self._transcription_engine = None
        self._transcription_key = None
        self._diarization_engine = None
        self._diarization_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("ModelCache: CUDA memory cache cleared")
        except ImportError:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Per-command parameter defaults
# These mirror the Typer CLI option defaults so producers only need to supply
# values that deviate from the defaults.
# ──────────────────────────────────────────────────────────────────────────────

COMMAND_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "transcribe-diarize": {
        "audio_paths": [],  # required — producer MUST supply this
        "output": None,
        "session": None,
        "db_dsn": None,  # None → AppConfig default
        "threshold": 0.7,
        "store_new": False,
        "device": "cuda",
        "chunk_duration": None,
        "cross_file_threshold": 0.55,
        "no_timestamps": False,
        "verbose": False,
        "backend": "nemo",
        "language": None,  # Whisper only; ignored for nemo
        # None = config fallback; False = skip (intermediate chunks);
        # dict e.g. {"command": "session_completed"} = finalize; True/str = legacy.
        "chain_agent": None,
        # "manual" | "ambient"; None = keep what session_state already says.
        # Forwarded on the chained message so the agent can skip extraction.
        "kind": None,
    },
    "transcribe": {
        "audio_paths": [],
        "output": None,
        "session": None,
        "db_dsn": None,
        "timestamps": True,
        "device": "cuda",
        "chunk_duration": None,
        "backend": "nemo",
        "language": None,
    },
    "rediarize": {
        "session": None,  # required
        "db_dsn": None,
        "threshold": 0.7,
        "cross_file_threshold": 0.55,
        "margin": None,
        "device": "auto",
        "push_vault": True,
    },
    "retranscribe": {
        "session": None,  # required
        "db_dsn": None,
        "threshold": 0.7,
        "cross_file_threshold": 0.55,
        "device": "cuda",
        "chunk_duration": None,
        "backend": "nemo",
        "language": None,
        "no_timestamps": False,
        "verbose": False,
        "push_vault": True,
    },
    "diarize": {
        "audio_paths": [],
        "output": None,
        "db_dsn": None,
        "threshold": 0.7,
        "store_new": False,
    },
    "embed": {
        "audio_paths": [],
        "speaker_id": None,  # required for embed
        "db_dsn": None,
    },
    "push-vault": {
        "session": None,
        "all_sessions": False,
        "since": None,
        "latest": False,
        "dry_run": False,
        "db_dsn": None,
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _merge_params(command: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Merge *payload* over the defaults for *command*.

    Args:
        command: Normalised command name (e.g. ``"transcribe-diarize"``).
        payload: Raw message payload dict (``command`` key already removed).

    Returns:
        Merged parameter dict ready for the dispatch function.
    """
    defaults = dict(COMMAND_DEFAULTS.get(command, {}))
    defaults.update(payload)
    return defaults


# param → (default, SpeakersConfig field that holds its floor)
_THRESHOLDS = {
    "threshold": (0.7, "min_identify_threshold"),
    "cross_file_threshold": (0.55, "min_cross_file_threshold"),
}


def _threshold(params: Dict[str, Any], cfg: Any, name: str) -> float:
    """Similarity threshold of a job, raised to the configured floor.

    Recorders send their own values; a config that once asked for 0.2 put
    people's names on strangers.
    """
    from pawn_core.config import SpeakersConfig

    default, floor_field = _THRESHOLDS[name]
    raw = params.get(name)
    value = default if raw is None else float(raw)
    speakers = cfg.get("speakers") if hasattr(cfg, "get") else None
    floor = speakers.get(floor_field) if isinstance(speakers, dict) else None
    if not isinstance(floor, (int, float)):
        floor = getattr(SpeakersConfig(), floor_field)
    if value < floor:
        logger.warning("%s %.2f from the job is too low; using %.2f", name, value, floor)
        return float(floor)
    return value


def _resolve_db_dsn(params: Dict[str, Any], cfg: Any) -> str:
    """Return the DB DSN from *params* or fall back to the AppConfig default."""
    from .config import DEFAULT_DB_DSN

    return params.get("db_dsn") or cfg.get("db_dsn") or DEFAULT_DB_DSN


# ──────────────────────────────────────────────────────────────────────────────
# Command dispatch
# ──────────────────────────────────────────────────────────────────────────────


async def dispatch(
    command: str,
    params: Dict[str, Any],
    cfg: Any,
    model_cache: Optional[ModelCache] = None,
) -> None:
    """Dispatch a single command to the appropriate core function.

    All execution is synchronous inside the core modules, so the heavy call is
    run in a thread executor to avoid blocking the asyncio event loop.

    Args:
        command: Pawn Diarize command name (e.g. ``"transcribe-diarize"``),
        params: Merged parameter dict (defaults already applied).
        cfg: :class:`~pawn_diarize.core.config.AppConfig` instance.
        model_cache: Optional :class:`ModelCache` for reusing loaded engines
            across jobs and releasing them after an idle period.

    Raises:
        ValueError: If *command* is not supported.
        Exception: Re-raises any exception from the underlying core function.
    """
    loop = asyncio.get_event_loop()

    if command == "transcribe-diarize":
        await loop.run_in_executor(None, _run_transcribe_diarize, params, cfg, model_cache)
    elif command == "transcribe":
        await loop.run_in_executor(None, _run_transcribe, params, cfg, model_cache)
    elif command == "diarize":
        await loop.run_in_executor(None, _run_diarize, params, cfg, model_cache)
    elif command == "embed":
        await loop.run_in_executor(None, _run_embed, params, cfg)
    elif command == "push-vault":
        await loop.run_in_executor(None, _run_push_vault, params, cfg)
    elif command == "rediarize":
        await loop.run_in_executor(None, _run_rediarize, params, cfg, model_cache)
    elif command == "retranscribe":
        await loop.run_in_executor(None, _run_retranscribe, params, cfg, model_cache)
    else:
        raise ValueError(f"Unsupported command: {command!r}")


# ──────────────────────────────────────────────────────────────────────────────
# Per-command runners  (synchronous — called via run_in_executor)
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_audio_paths(paths: List[str], cfg: Any) -> tuple[List[str], List[str], Dict[str, str]]:
    """Download any s3:// paths and return (resolved_local, temp_dirs, path_map).

    *path_map* maps each local temp path → the original ``s3://`` URI so
    callers can persist canonical object keys instead of ``/tmp/...``.
    """
    import tempfile
    from pathlib import Path

    from .s3 import S3Client, expand_s3_glob, is_s3_path, parse_s3_uri

    if not any(is_s3_path(p) for p in paths):
        return paths, [], {p: p for p in paths}

    s3_cfg = cfg.get_s3_config()
    if s3_cfg is None:
        raise RuntimeError(
            "Message contains s3:// paths but no 's3:' section is configured in .pawn-diarize.yml"
        )

    client = S3Client.from_dict(s3_cfg)
    dl_dir = s3_cfg.get("download_dir")
    base_dir = Path(dl_dir) if dl_dir else None
    if base_dir:
        base_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(
        tempfile.mkdtemp(prefix="pawn_diarize_queue_", dir=str(base_dir) if base_dir else None)
    )

    expanded: List[str] = []
    for path in paths:
        if is_s3_path(path) and any(c in path for c in ("*", "?", "[")):
            matches = expand_s3_glob(path, client)
            expanded.extend(matches)
        else:
            expanded.append(path)

    resolved: List[str] = []
    path_map: Dict[str, str] = {}
    for path in expanded:
        if not is_s3_path(path):
            path_map[path] = path
            resolved.append(path)
            continue
        bucket, key = parse_s3_uri(path, configured_bucket=client.bucket)
        local_path = tmp_dir / Path(key).name
        logger.info("Downloading s3://%s/%s → %s", bucket, key, local_path)
        client.download_file(key, str(local_path), bucket=bucket)
        path_map[str(local_path)] = path
        resolved.append(str(local_path))

    return resolved, [str(tmp_dir)], path_map


def _cleanup(temp_dirs: List[str]) -> None:
    import shutil

    for d in temp_dirs:
        try:
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


def _pending_audio_paths(
    audio_paths: List[str], processed_files: List[str]
) -> Tuple[List[str], int]:
    """Drop paths already listed in ``session_state.processed_files``.

    Recorders finalize by re-publishing the last chunk URI with
    ``chain_agent: {command: session_completed}``. Skipping those paths
    avoids duplicate segments while still letting the job succeed so the
    chain runs.
    """
    if not processed_files:
        return list(audio_paths), 0
    processed_set = {str(p) for p in processed_files}
    pending = [p for p in audio_paths if str(p) not in processed_set]
    return pending, len(audio_paths) - len(pending)


def _post_session_side_effects(
    cfg: Any,
    session: str,
    db_dsn: str,
    engine: Any,
    *,
    time_cursor: float,
    audio_end: Optional[float] = None,
    assign_offsets: bool = False,
) -> None:
    """Screenshot vision + vault push (+ optional capture offset assign)."""
    if assign_offsets:
        try:
            from .session_captures import assign_audio_offsets

            end = float(time_cursor if audio_end is None else audio_end)
            assign_audio_offsets(
                engine,
                session,
                audio_start=float(time_cursor),
                audio_end=end,
            )
        except Exception as exc:
            logger.warning(
                "session capture offsets failed for %r (non-fatal): %s",
                session,
                exc,
            )
    try:
        from pawn_agent.core.screenshot_vision import maybe_summarize_screenshots

        maybe_summarize_screenshots(cfg, session, db_dsn)
    except Exception as exc:
        logger.warning(
            "screenshot vision failed for %r (non-fatal): %s",
            session,
            exc,
        )

    from .vault_transcript import maybe_push_transcript_to_vault

    maybe_push_transcript_to_vault(session, cfg, db_dsn=db_dsn)


def _run_transcribe_diarize(
    params: Dict[str, Any], cfg: Any, model_cache: Optional[ModelCache] = None
) -> None:
    import json as _json
    from pathlib import Path as _Path

    from .combined import format_transcript_with_speakers, transcribe_with_diarization
    from .database import (
        get_engine,
        init_db,
        load_session_state,
        save_session_state,
        save_transcription_segments,
    )

    audio_paths: List[str] = list(params.get("audio_paths") or [])
    if not audio_paths:
        raise ValueError("transcribe-diarize: 'audio_paths' is required")

    db_dsn = _resolve_db_dsn(params, cfg)
    session = params.get("session")
    threshold = _threshold(params, cfg, "threshold")
    store_new = bool(params.get("store_new", False))
    device = params.get("device", "cuda")
    chunk_duration = params.get("chunk_duration")
    cross_file_threshold = _threshold(params, cfg, "cross_file_threshold")
    no_timestamps = bool(params.get("no_timestamps", False))
    verbose = bool(params.get("verbose", False))
    backend = params.get("backend", "nemo")
    language = params.get("language")
    output = params.get("output")

    engine = get_engine(db_dsn)
    init_db(engine)

    prior_embeddings: Optional[Dict[str, Any]] = None
    time_cursor: float = 0.0
    processed_files: List[str] = []
    prior_segment_count: int = 0

    if session:
        # load_session_state returns (embeddings, time_cursor, processed_files, segment_count)
        prior_embeddings, time_cursor, processed_files, prior_segment_count = load_session_state(
            session, engine
        )
        kind = params.get("kind")
        if kind:
            from .database import set_session_kind

            try:
                set_session_kind(session, str(kind), engine)
            except ValueError as exc:
                logger.warning("session %r: %s (ignored)", session, exc)
        audio_paths, skipped = _pending_audio_paths(audio_paths, processed_files)
        if skipped:
            logger.info(
                "session %r: skipping %d already-processed audio path(s)",
                session,
                skipped,
            )
        # Persist notes/screenshots before transcription so a retry of this
        # message cannot duplicate them, and a later vault push still sees them.
        # Also covers finalize re-publishes that carry leftover captures only.
        try:
            from datetime import datetime, timezone

            from .session_captures import ingest_session_captures

            ingest_session_captures(
                engine,
                session,
                params,
                chunk_audio_start=float(time_cursor),
                received_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.warning(
                "session captures ingest failed for %r (non-fatal): %s",
                session,
                exc,
            )

    if not audio_paths:
        # Finalize re-publish of the last chunk URI: nothing new to diarize.
        # Job still succeeds so chain_agent (session_completed) can run.
        logger.info(
            "session %r: all audio paths already processed — skipping transcription",
            session,
        )
        if session:
            _post_session_side_effects(cfg, session, db_dsn, engine, time_cursor=time_cursor)
        return

    resolved, temps, path_map = _resolve_audio_paths(audio_paths, cfg)
    try:
        result = transcribe_with_diarization(
            audio_path=resolved if len(resolved) > 1 else resolved[0],
            db_dsn=db_dsn,
            similarity_threshold=threshold,
            store_new_speakers=store_new,
            device=device,
            chunk_duration=chunk_duration,
            cross_file_threshold=cross_file_threshold,
            verbose=verbose,
            backend=backend,
            language=language,
            prior_speaker_embeddings=prior_embeddings,
            time_cursor=time_cursor,
            source_map=path_map,
            session_id=session,
            transcription_engine=(
                model_cache.get_transcription_engine(device, backend, language=language)
                if model_cache is not None
                else None
            ),
            diarization_engine=(
                model_cache.get_diarization_engine(device) if model_cache is not None else None
            ),
        )

        # Save session state
        if session and result:
            from .s3 import to_canonical_paths

            # Persist canonical s3:// URIs (not /tmp downloads) in processed_files.
            new_processed = processed_files + to_canonical_paths(resolved, path_map)
            from .database import canonical_file_offsets, stored_file_offsets

            offset_rows = canonical_file_offsets(result.get("file_offsets"), path_map)
            if offset_rows:
                offset_rows = stored_file_offsets(session, engine) + offset_rows
            save_session_state(
                session,
                result.get("session_speaker_embeddings") or {},
                result.get("new_time_cursor", 0.0),
                new_processed,
                engine,
                **({"file_offsets": offset_rows} if offset_rows else {}),
            )
            if result.get("segments"):
                save_transcription_segments(
                    result["segments"], session, engine, start_index=prior_segment_count
                )

        # Format and write output
        text = format_transcript_with_speakers(result, include_timestamps=not no_timestamps)
        if output:
            out_path = _Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if output.endswith(".json"):
                out_path.write_text(_json.dumps(result, indent=2, default=str))
            else:
                out_path.write_text(text)
            logger.info("Output written to %s", output)
        else:
            logger.info("Transcript:\n%s", text)

        if session:
            raw_end = result.get("new_time_cursor") if result else None
            _post_session_side_effects(
                cfg,
                session,
                db_dsn,
                engine,
                time_cursor=time_cursor,
                audio_end=float(raw_end) if raw_end is not None else None,
                assign_offsets=True,
            )

    finally:
        _cleanup(temps)


def _run_push_vault(params: Dict[str, Any], cfg: Any) -> None:
    from .database import get_engine, init_db
    from .vault_transcript import (
        list_session_ids_with_segments,
        parse_since,
        push_session_transcript,
    )

    db_dsn = _resolve_db_dsn(params, cfg)
    session = params.get("session")
    all_sessions = bool(params.get("all_sessions", False))
    latest = bool(params.get("latest", False))
    since_raw = params.get("since")
    dry_run = bool(params.get("dry_run", False))

    modes = sum(bool(x) for x in (session, latest, all_sessions, since_raw))
    if modes != 1:
        raise ValueError(
            "push-vault: provide exactly one of session, latest, all_sessions, or since"
        )

    since_dt = None
    if since_raw:
        since_dt = parse_since(str(since_raw))

    engine = get_engine(db_dsn)
    init_db(engine)

    if session:
        session_ids = [session]
    elif latest:
        session_ids = list_session_ids_with_segments(engine, latest=True)
    elif since_dt is not None:
        session_ids = list_session_ids_with_segments(engine, since=since_dt)
    else:
        session_ids = list_session_ids_with_segments(engine, latest=False)

    if not session_ids:
        logger.info("push-vault: no sessions with segments found")
        return

    for sid in session_ids:
        status = push_session_transcript(
            sid,
            db_dsn=db_dsn,
            cfg=cfg,
            dry_run=dry_run,
        )
        logger.info("push-vault: %s", status)


def _run_transcribe(
    params: Dict[str, Any], cfg: Any, model_cache: Optional[ModelCache] = None
) -> None:
    import json as _json
    from pathlib import Path as _Path

    audio_paths: List[str] = params.get("audio_paths") or []
    if not audio_paths:
        raise ValueError("transcribe: 'audio_paths' is required")

    resolved, temps, _path_map = _resolve_audio_paths(audio_paths, cfg)
    try:
        device = params.get("device", "cuda")
        backend = params.get("backend", "nemo")
        language = params.get("language")
        timestamps = bool(params.get("timestamps", True))
        chunk_duration = params.get("chunk_duration")
        output = params.get("output")

        if model_cache is not None:
            engine = model_cache.get_transcription_engine(device, backend, language=language)
        else:
            from .transcription import TranscriptionEngine

            engine = TranscriptionEngine(device=device, backend=backend, language=language)
        results = engine.transcribe(
            resolved,
            include_timestamps=timestamps,
            chunk_duration=chunk_duration,
        )
        combined = " ".join(r.get("text", "") if isinstance(r, dict) else str(r) for r in results)

        if output:
            _Path(output).parent.mkdir(parents=True, exist_ok=True)
            _Path(output).write_text(combined)
            logger.info("Transcription written to %s", output)
        else:
            logger.info("Transcription:\n%s", combined)
    finally:
        _cleanup(temps)


def _run_diarize(
    params: Dict[str, Any], cfg: Any, model_cache: Optional[ModelCache] = None
) -> None:
    import json as _json
    from pathlib import Path as _Path

    audio_paths: List[str] = params.get("audio_paths") or []
    if not audio_paths:
        raise ValueError("diarize: 'audio_paths' is required")

    resolved, temps, path_map = _resolve_audio_paths(audio_paths, cfg)
    try:
        db_dsn = _resolve_db_dsn(params, cfg)
        threshold = _threshold(params, cfg, "threshold")
        store_new = bool(params.get("store_new", False))
        output = params.get("output")
        device = params.get("device", "cuda")

        if model_cache is not None:
            engine = model_cache.get_diarization_engine(device)
        else:
            from .diarization import DiarizationEngine

            engine = DiarizationEngine()
        result = engine.diarize(
            resolved,
            db_dsn=db_dsn,
            similarity_threshold=threshold,
            store_new_speakers=store_new,
            source_map=path_map,
        )

        text = _json.dumps(result, indent=2, default=str)
        if output:
            _Path(output).parent.mkdir(parents=True, exist_ok=True)
            _Path(output).write_text(text)
            logger.info("Diarization written to %s", output)
        else:
            logger.info("Diarization result:\n%s", text)
    finally:
        _cleanup(temps)


def _settle_reprocess(
    session_id: str,
    job_id: Any,
    *,
    db_dsn: str,
    ok: bool,
    error: str = "",
) -> None:
    """Clear the processing marker and close the vault job, if one was queued."""
    from types import SimpleNamespace

    from .database import get_engine, set_session_processing

    try:
        set_session_processing(session_id, None, get_engine(db_dsn))
    except Exception:
        logger.exception("clear processing failed for %s", session_id)
    if not job_id:
        return
    try:
        from pawn_server.core.jobs import finish_session_reprocess_job

        finish_session_reprocess_job(
            SimpleNamespace(db_dsn=db_dsn),
            str(job_id),
            status="done" if ok else "blocked",
            result=(error or f"Reprocess finished for {session_id}")[:2000],
            error_code=None if ok else "reprocess_failed",
        )
    except Exception:
        logger.exception("reprocess job update failed for %s", session_id)


def _run_rediarize(
    params: Dict[str, Any], cfg: Any, model_cache: Optional[ModelCache] = None
) -> None:
    from .reprocess import rediarize_session_job

    session = params.get("session")
    if not session:
        raise ValueError("rediarize: 'session' is required")
    db_dsn = _resolve_db_dsn(params, cfg)
    margin = params.get("margin")
    try:
        rediarize_session_job(
            str(session),
            db_dsn,
            cfg,
            threshold=_threshold(params, cfg, "threshold"),
            cross_file_threshold=_threshold(params, cfg, "cross_file_threshold"),
            margin=float(margin) if margin is not None else None,
            device=str(params.get("device") or "auto"),
            push_vault=bool(params.get("push_vault", True)),
            resolve_audio=_resolve_audio_paths,
            cleanup_temps=_cleanup,
        )
    except Exception as exc:
        _settle_reprocess(
            str(session), params.get("job_id"), db_dsn=db_dsn, ok=False, error=str(exc)
        )
        raise
    _settle_reprocess(str(session), params.get("job_id"), db_dsn=db_dsn, ok=True)
    _ = model_cache  # reserved for future diarization engine reuse


def _run_retranscribe(
    params: Dict[str, Any], cfg: Any, model_cache: Optional[ModelCache] = None
) -> None:
    from .reprocess import retranscribe_session

    session = params.get("session")
    if not session:
        raise ValueError("retranscribe: 'session' is required")
    db_dsn = _resolve_db_dsn(params, cfg)
    device = str(params.get("device") or "cuda")
    backend = str(params.get("backend") or "nemo")
    language = params.get("language")
    transcription_engine = None
    diarization_engine = None
    if model_cache is not None:
        transcription_engine = model_cache.get_transcription_engine(
            device, backend, language=language
        )
        diarization_engine = model_cache.get_diarization_engine(device)
    try:
        retranscribe_session(
            str(session),
            db_dsn,
            cfg,
            backend=backend,
            language=language,
            threshold=_threshold(params, cfg, "threshold"),
            cross_file_threshold=_threshold(params, cfg, "cross_file_threshold"),
            device=device,
            chunk_duration=params.get("chunk_duration"),
            verbose=bool(params.get("verbose", False)),
            push_vault=bool(params.get("push_vault", True)),
            resolve_audio=_resolve_audio_paths,
            cleanup_temps=_cleanup,
            transcription_engine=transcription_engine,
            diarization_engine=diarization_engine,
        )
    except Exception as exc:
        _settle_reprocess(
            str(session), params.get("job_id"), db_dsn=db_dsn, ok=False, error=str(exc)
        )
        raise
    _settle_reprocess(str(session), params.get("job_id"), db_dsn=db_dsn, ok=True)


def _run_embed(params: Dict[str, Any], cfg: Any) -> None:
    from .embeddings import EmbeddingManager

    audio_paths: List[str] = params.get("audio_paths") or []
    speaker_id: Optional[str] = params.get("speaker_id")
    if not audio_paths:
        raise ValueError("embed: 'audio_paths' is required")
    if not speaker_id:
        raise ValueError("embed: 'speaker_id' is required")

    resolved, temps, path_map = _resolve_audio_paths(audio_paths, cfg)
    try:
        db_dsn = _resolve_db_dsn(params, cfg)
        manager = EmbeddingManager(db_dsn=db_dsn)
        for path in resolved:
            canonical = path_map.get(path, path)
            from .diarization import DiarizationEngine
            from .s3 import to_canonical_paths

            eng = DiarizationEngine()
            emb = eng.extract_embeddings(path)
            canonical = to_canonical_paths([path], path_map)[0]
            manager.add_embedding(speaker_id, emb, canonical)
            logger.info("Embedding stored for speaker '%s' from %s", speaker_id, canonical)
    finally:
        _cleanup(temps)


# ──────────────────────────────────────────────────────────────────────────────
# Message handler
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_chain_cfg(
    params: Dict[str, Any], queue_cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Return effective chain-agent config, or *None* to skip chaining.

    Resolution order (first match wins):
    - ``params["chain_agent"] is False``  → skip (intermediate recorder chunks)
    - ``params["chain_agent"]`` is a dict → use it (finalize:
      ``{"command": "session_completed"}``)
    - ``params["chain_agent"]`` is a str  → use as prompt
    - ``params["chain_agent"] is True``   → use config default prompt
    - ``params["chain_agent"] is None``   → fall back to ``queue_cfg["chain_agent"]``
    - ``queue_cfg["chain_agent"]["enabled"]`` is falsy → skip

    Chunked recorders should send ``false`` on every per-chunk upload and only
    attach ``{"command": "session_completed"}`` on stop/finalize. One-shot
    uploads may chain on the single message.
    """
    msg_override = params.get("chain_agent")
    config_chain: Dict[str, Any] = queue_cfg.get("chain_agent") or {}

    if msg_override is False or str(msg_override).lower() == "false":
        return None
    if isinstance(msg_override, dict):
        return {
            "prompt": msg_override.get("prompt")
            or config_chain.get("prompt", "Analyze this session."),
            "command": msg_override.get("command") or config_chain.get("command") or "run",
        }
    if not msg_override and not config_chain.get("enabled"):
        return None

    prompt = (
        msg_override
        if isinstance(msg_override, str)
        else config_chain.get("prompt", "Analyze this session.")
    )
    return {"prompt": prompt, "command": config_chain.get("command") or "run"}


def make_message_handler(
    cfg: Any,
    model_cache: Optional[ModelCache] = None,
    model_idle_timeout_seconds: float = 600.0,
    publisher: Optional[Any] = None,
    agent_topic: Optional[str] = None,
) -> Callable[..., Coroutine[Any, Any, None]]:
    """Return the async message handler coroutine for pawn-queue.

    The handler:
    1. Reads ``payload["command"]`` to determine which function to call.
    2. Merges the remaining payload keys over per-command defaults.
    3. Calls :func:`dispatch` (CPU-bound work runs in a thread executor).
    4. Acks the message on success, nacks (dead-letters) on failure.
    5. After each successful job, resets the model idle timer.  When no job
       arrives within *model_idle_timeout_seconds*, :meth:`ModelCache.release`
       is called to free GPU/CPU memory.
    6. If *publisher* and *agent_topic* are set, a successful
       ``transcribe-diarize`` job publishes a ``run`` message to *agent_topic*
       so ``pawn-agent listen`` can pick it up automatically.

    Args:
        cfg: :class:`~pawn_diarize.core.config.AppConfig` instance.
        model_cache: Optional :class:`ModelCache` for engine reuse and
            idle-based release.  When *None* each job creates its own engines.
        model_idle_timeout_seconds: Seconds of inactivity after which cached
            models are released.  Defaults to 600 (10 minutes).
        publisher: Optional :class:`pawn_queue.PawnQueue` instance used to
            publish chained agent jobs.  Passed in from :func:`start_listener`
            when ``chain_agent.enabled`` is set in ``pawnai.yaml``.
        agent_topic: Topic name to publish agent jobs to.

    Returns:
        Async callable suitable for ``consumer.listen(handler)``.
    """
    _idle_task: Optional[asyncio.Task] = None  # type: ignore[type-arg]

    async def _idle_timeout() -> None:
        try:
            await asyncio.sleep(model_idle_timeout_seconds)
            if model_cache is not None and model_cache.has_models:
                logger.info(
                    "Model idle timeout (%.0f s) reached — releasing models from memory",
                    model_idle_timeout_seconds,
                )
                model_cache.release()
        except asyncio.CancelledError:
            pass

    def _reset_idle_timer() -> None:
        nonlocal _idle_task
        if model_cache is None:
            return
        if _idle_task is not None and not _idle_task.done():
            _idle_task.cancel()
        _idle_task = asyncio.create_task(_idle_timeout())

    async def handler(msg: Any) -> None:  # msg: pawn_queue.Message
        payload: Dict[str, Any] = dict(msg.payload)
        command: Optional[str] = payload.pop("command", None)

        if not command:
            logger.error("Message %s has no 'command' key — sending to dead-letter", msg.id)
            await msg.nack()
            return

        command = command.strip().lower()
        if command not in COMMAND_DEFAULTS:
            logger.error(
                "Message %s: unsupported command %r — sending to dead-letter",
                msg.id,
                command,
            )
            await msg.nack()
            return

        params = _merge_params(command, payload)
        logger.info("Processing message %s: command=%r", msg.id, command)

        try:
            await dispatch(command, params, cfg, model_cache)
            logger.info("Message %s completed successfully — ack", msg.id)
            await msg.ack()
            _reset_idle_timer()

            # Chain to pawn-agent if configured and the job has a session
            if command == "transcribe-diarize" and publisher and agent_topic:
                session = params.get("session")
                queue_cfg = cfg.get_queue_config() or {}
                chain_cfg = _resolve_chain_cfg(params, queue_cfg)
                if chain_cfg and session:
                    command_name = chain_cfg.get("command") or "run"
                    agent_payload = {
                        "command": command_name,
                        "session_id": session,
                    }
                    if command_name == "run":
                        agent_payload["prompt"] = chain_cfg["prompt"]
                    if params.get("kind"):
                        agent_payload["kind"] = params["kind"]
                    try:
                        await publisher.publish(agent_topic, agent_payload)
                        logger.info(
                            "Chained agent job for session %r on topic %r",
                            session,
                            agent_topic,
                        )
                    except Exception as chain_exc:
                        # Diarize job already succeeded — log but don't nack
                        logger.error(
                            "Failed to publish agent chain job for session %r: %s",
                            session,
                            chain_exc,
                        )
                elif chain_cfg and not session:
                    logger.debug("chain_agent is enabled but message has no 'session' — skipping")

        except Exception as exc:
            logger.error(
                "Message %s failed: %s — sending to dead-letter",
                msg.id,
                exc,
                exc_info=True,
            )
            await msg.nack()

    return handler


# ──────────────────────────────────────────────────────────────────────────────
# Listener bootstrap
# ──────────────────────────────────────────────────────────────────────────────

#: Default topic name when none is configured.
DEFAULT_TOPIC = "pawn-diarize-jobs"
#: Default consumer registration name.
DEFAULT_CONSUMER_NAME = "pawn-diarize-listener"


async def start_listener(
    cfg: Any,
    topic_override: Optional[str] = None,
    consumer_name_override: Optional[str] = None,
) -> None:
    """Set up pawn-queue and block until cancelled.

    Reads the ``diarize_queue:`` section of :class:`~pawn_diarize.core.config.AppConfig` to
    build the :class:`pawn_queue.PawnQueue` instance, registers a consumer,
    and calls ``consumer.listen(handler)`` which blocks until the asyncio task
    is cancelled (e.g. via ``KeyboardInterrupt``).

    Args:
        cfg: Active :class:`~pawn_diarize.core.config.AppConfig` instance.
        topic_override: When supplied, overrides the topic name from config.
        consumer_name_override: When supplied, overrides the consumer name.

    Raises:
        RuntimeError: If the ``diarize_queue:`` section is missing from ``pawnai.yaml``.
    """
    try:
        from pawn_queue import PawnQueueBuilder
    except ImportError as exc:
        raise ImportError("pawn-queue is not installed. Run: uv pip install pawn-queue") from exc

    queue_cfg: Optional[Dict[str, Any]] = cfg.get_queue_config()
    if queue_cfg is None:
        raise RuntimeError(
            "No 'diarize_queue:' section found in pawnai.yaml. "
            "Add a diarize_queue: section with at minimum 'bucket_name'. "
            "S3 credentials are read from the top-level 's3:' section."
        )

    # S3 credentials come from the shared top-level s3: section.
    s3_cfg: Dict[str, Any] = cfg.get_s3_config() or {}
    if not s3_cfg:
        raise RuntimeError(
            "No 's3:' section found in .pawn-diarize.yml. "
            "The queue listener requires S3 credentials in the top-level 's3:' section."
        )

    topic = topic_override or queue_cfg.get("topic", DEFAULT_TOPIC)
    consumer_name = consumer_name_override or queue_cfg.get("consumer_name", DEFAULT_CONSUMER_NAME)

    # Queue-specific settings: bucket_name, polling, concurrency
    bucket_name: str = queue_cfg.get("bucket_name", "pawn-diarize-queue")
    polling_section: Dict[str, Any] = queue_cfg.get("polling", {})
    concurrency_section: Dict[str, Any] = queue_cfg.get("concurrency", {})

    # Map pawn-diarize s3 field names → pawn-queue builder parameters
    endpoint_url: str = s3_cfg.get("endpoint_url", "http://localhost:9000")
    use_ssl: bool = bool(s3_cfg.get("verify_ssl", s3_cfg.get("use_ssl", False)))

    builder = PawnQueueBuilder()
    builder = builder.s3(
        endpoint_url=endpoint_url,
        bucket_name=bucket_name,
        access_key=s3_cfg.get("access_key", s3_cfg.get("aws_access_key_id", "")),
        secret_key=s3_cfg.get("secret_key", s3_cfg.get("aws_secret_access_key", "")),
        region_name=s3_cfg.get("region", s3_cfg.get("region_name", "us-east-1")),
        use_ssl=use_ssl,
    )

    if polling_section:
        builder = builder.polling(
            **{
                k: v
                for k, v in polling_section.items()
                if k
                in (
                    "interval_seconds",
                    "max_messages_per_poll",
                    "visibility_timeout_seconds",
                    "lease_refresh_interval_seconds",
                    "jitter_max_ms",
                )
            }
        )

    if concurrency_section.get("strategy"):
        builder = builder.concurrency(strategy=concurrency_section["strategy"])

    # Model idle timeout: release loaded engines after N minutes of inactivity.
    # Configured under models.model_idle_timeout_minutes in pawnai.yaml.
    model_idle_timeout_minutes: float = float(cfg.get("model_idle_timeout_minutes", 10))
    model_idle_timeout_seconds: float = model_idle_timeout_minutes * 60.0
    model_cache = ModelCache()

    logger.info(
        "Starting pawn-queue listener | topic=%r consumer=%r endpoint=%s bucket=%s "
        "model_idle_timeout=%.0f min",
        topic,
        consumer_name,
        endpoint_url,
        bucket_name,
        model_idle_timeout_minutes,
    )

    async with await builder.build() as pq:
        # Create topic if it doesn't exist yet
        try:
            await pq.create_topic(topic)
            logger.info("Topic %r created (or already exists)", topic)
        except Exception as exc:
            logger.warning("Could not create topic %r: %s", topic, exc)

        # Detect chain_agent config: after a successful transcribe-diarize job,
        # publish a "run" message to the agent queue topic automatically.
        chain_section: Dict[str, Any] = queue_cfg.get("chain_agent") or {}
        agent_topic_for_chain: Optional[str] = None
        if chain_section.get("enabled"):
            agent_queue_cfg: Dict[str, Any] = cfg.get("agent_queue") or {}
            agent_topic_for_chain = (
                chain_section.get("topic") or agent_queue_cfg.get("topic") or "pawn-agent-jobs"
            )
            try:
                await pq.create_topic(agent_topic_for_chain)
                logger.info("chain_agent enabled — agent topic %r ready", agent_topic_for_chain)
            except Exception as exc:
                logger.warning(
                    "Could not create agent chain topic %r: %s", agent_topic_for_chain, exc
                )

        consumer = await pq.register_consumer(consumer_name, topics=[topic])
        producer = (
            await pq.register_producer(f"{consumer_name}-chain") if agent_topic_for_chain else None
        )
        handler = make_message_handler(
            cfg,
            model_cache=model_cache,
            model_idle_timeout_seconds=model_idle_timeout_seconds,
            publisher=producer,
            agent_topic=agent_topic_for_chain,
        )

        logger.info("Listening on topic %r as consumer %r …", topic, consumer_name)
        try:
            from pawn_core.queue_control import listen_respecting_pause  # noqa: PLC0415

            await listen_respecting_pause(consumer, handler, pq._client, topic)
        except asyncio.CancelledError:
            logger.info("Listener cancelled — shutting down cleanly")
            model_cache.release()
