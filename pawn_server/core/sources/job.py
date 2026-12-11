"""The ``source_save`` background job: resolve a link and save what it points to.

Runs in a worker thread inside ``pawn-server`` (``POST /v1/portal/sources/save``,
:func:`pawn_server.core.jobs.create_source_save_job`), or as a detached
process (``python -m pawn_server.core.sources.job JOB_ID``) when started from
a CliTool or the CLI, which must return before a long download ends. Either
way the job is a ``vault_tasks`` row, so it shows in the Jobs list.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

from pawn_agent.utils.db import get_vault_task, update_vault_task
from pawn_server.core.job_events import publish_job_event
from pawn_server.core.sources.bundle import SourceError

logger = logging.getLogger(__name__)

KIND = "source_save"


def new_job_id() -> str:
    import uuid  # noqa: PLC0415

    return f"src-{uuid.uuid4().hex[:12]}"


def create_row(
    cfg: Any,
    *,
    url: str,
    title: str = "",
    guid: str = "",
    feed_url: str = "",
    collection: str = "",
    tags: Optional[list[str]] = None,
    conversation: Optional[str] = None,
    origin: Optional[dict[str, Any]] = None,
    job_id: Optional[str] = None,
) -> str:
    from pawn_server.core.jobs import _new_side_job  # noqa: PLC0415

    jid = job_id or new_job_id()
    return _new_side_job(
        cfg,
        job_id=jid,
        kind=KIND,
        title=f"Save: {title or url}"[:200],
        conversation=conversation or f"source:{jid}",
        note_path=None,
        payload={
            "url": url,
            **({"guid": guid, "feed_url": feed_url} if guid and feed_url else {}),
            **({"collection": collection} if collection else {}),
            **({"tags": list(tags)} if tags else {}),
            **({"origin": origin} if origin else {}),
            "title": title,
        },
    )


def run(cfg: Any, job_id: str) -> Optional[dict[str, Any]]:
    """Do the job (blocking). Returns the saved library item, None on failure."""
    from pawn_server.core import sources  # noqa: PLC0415
    from pawn_server.core.sources.save import save_bundle  # noqa: PLC0415

    row = get_vault_task(cfg.db_dsn, job_id)
    if row is None:
        raise SourceError(f"no job {job_id}", status_code=404)
    payload = dict(row.payload or {})
    conv = row.conversation_id
    update_vault_task(cfg.db_dsn, job_id, status="running")
    publish_job_event(job_id, "running", kind=KIND, conversation=conv)
    last = [0.0]

    def progress(step: str, info: dict[str, Any]) -> None:
        now = time.monotonic()
        if step == "downloading" and now - last[0] < 2.0 and info.get("done"):
            return
        last[0] = now
        payload["progress"] = {"step": step, **info}
        try:
            update_vault_task(cfg.db_dsn, job_id, payload=payload)
        except Exception as exc:  # noqa: BLE001 — progress is best effort
            logger.debug("source job %s: progress not saved: %s", job_id, exc)
        publish_job_event(job_id, "running", kind=KIND, conversation=conv)

    try:
        progress("resolving", {})
        bundle = sources.resolve(
            str(payload.get("url") or ""),
            cfg,
            guid=str(payload.get("guid") or ""),
            feed_url=str(payload.get("feed_url") or ""),
        )
        item, created = save_bundle(
            cfg,
            bundle,
            collection=str(payload.get("collection") or ""),
            tags=list(payload.get("tags") or []),
            origin=payload.get("origin") or None,
            progress=progress,
        )
    except Exception as exc:  # noqa: BLE001 — reported on the job
        logger.warning(
            "source job %s failed: %s", job_id, exc, exc_info=not isinstance(exc, SourceError)
        )
        payload.pop("progress", None)
        _finish(cfg, job_id, "blocked", conv, str(exc)[:2000], "source_failed", payload)
        return None
    payload.pop("progress", None)
    payload.update({"item_id": item["id"], "note_path": item["note_path"], "created": created})
    note = item["note_path"].removesuffix(".md")
    verb = "Saved" if created else "Already in the library:"
    _finish(cfg, job_id, "done", conv, f"{verb} [[{note}|{item['title']}]]", None, payload)
    try:
        from pawn_server.core.vault_events import publish_vault_event  # noqa: PLC0415

        publish_vault_event([item["note_path"]], source="job")
    except Exception:  # noqa: BLE001
        pass
    return item


def _finish(
    cfg: Any,
    job_id: str,
    status: str,
    conv: Optional[str],
    result: str,
    error_code: Optional[str],
    payload: dict[str, Any],
) -> None:
    update_vault_task(
        cfg.db_dsn,
        job_id,
        status=status,
        result_text=result,
        error_code=error_code,
        payload=payload,
    )
    publish_job_event(job_id, status, kind=KIND, conversation=conv, error_code=error_code)


def spawn_detached(cfg: Any, job_id: str, *, config_path: Optional[str] = None) -> int:
    """Run the job in its own process that outlives the caller (CliTools)."""
    try:
        root = Path(str(cfg.agent.sallm.state_dir or ".sallm"))
    except AttributeError:
        root = Path(".sallm")
    logs = root / "sources" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "pawn_server.core.sources.job", job_id]
    if config_path:
        argv += ["--config", config_path]
    with open(logs / f"{job_id}.log", "ab") as log:
        proc = subprocess.Popen(  # noqa: S603 — our own module, fixed argv
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=os.environ.copy(),
        )
    return proc.pid


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pawn-source-job")
    parser.add_argument("job_id")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from pawn_agent.utils.config import load_config  # noqa: PLC0415

    cfg = load_config(args.config)
    return 0 if run(cfg, args.job_id) is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
