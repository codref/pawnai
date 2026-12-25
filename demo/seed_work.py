"""Vault notes, then each meeting through the real coworker loop at its own date.

    demo/run.py python demo/seed_work.py vault
    demo/run.py python demo/seed_work.py sessions [ID ...]

``sessions`` skips the meetings it has finished.
"""

from __future__ import annotations

import asyncio
import faulthandler
import re
import signal
import sys
import time
from datetime import date, timedelta
from typing import Any

from common import RUNTIME, STORY, at, cfg, clock, ensure_buckets, story, workday
from sqlalchemy import create_engine, text


def fill_dates(body: str) -> str:
    """``{{d-7}}`` → the workday seven days ago, as YYYY-MM-DD."""
    return re.sub(r"\{\{d([+-]\d+)\}\}", lambda m: workday(int(m.group(1))).isoformat(), body)


def vault_store(c: Any) -> Any:
    from pawn_core.vault_config import vault_store_from_config

    return vault_store_from_config(c)


def seed_vault() -> int:
    c = cfg()
    ensure_buckets()
    store = vault_store(c)
    client, bucket = store._client, store.bucket  # the guards do not apply to the user's own notes
    root = STORY / "vault"
    for path in sorted(root.rglob("*.md")):
        key = path.relative_to(root).as_posix()
        client.put_object(
            Bucket=bucket, Key=key, Body=fill_dates(path.read_text()).encode(), ContentType="text/markdown"
        )
        print(key)
    return 0


def date_note(db: Any, store: Any, sid: str, day: date) -> None:
    """Rename a transcript note that transcription filed under the day it ran."""
    with db.begin() as conn:
        key = conn.execute(text("select key from vault_notes where session_id=:s"), {"s": sid}).scalar()
        if not key:
            return
        new = re.sub(r"\d{4}-\d\d-\d\d", day.isoformat(), key, count=1)
        if new == key:
            return
        client, bucket = store._client, store.bucket
        client.copy_object(Bucket=bucket, Key=new, CopySource={"Bucket": bucket, "Key": key})
        client.delete_object(Bucket=bucket, Key=key)
        conn.execute(text("update vault_notes set key=:k where session_id=:s"), {"k": new, "s": sid})


async def one_session(c: Any, sid: str, title: str, has_items: bool) -> dict[str, Any]:
    from pawn_agent.core.coworker.pipeline import process_session
    from pawn_agent.core.people.refresh import refresh_people_for_session
    from pawn_agent.tools.analyze_summary import analyze_summary_impl
    from pawn_diarize.core.vault_transcript import push_session_transcript

    if has_items:  # an earlier run stopped before the People notes
        return await refresh_people_for_session(c, sid, force=True)
    push_session_transcript(sid, db_dsn=c.db_dsn, cfg=c)
    await analyze_summary_impl(c, sid, save=True, title=title)
    print(f"{sid}: summary written", flush=True)
    result = await process_session(c, sid)
    print(f"{sid}: items written", flush=True)
    await refresh_people_for_session(c, sid, force=True)
    return result


def seed_sessions(only: list[str]) -> int:
    c = cfg()
    db = create_engine(c.db_dsn)
    failed = 0
    for m in story("meetings"):
        sid = m["id"]
        if only and sid not in only:
            continue
        with db.connect() as conn:
            done = conn.execute(
                text("select 1 from coworker_items where source_ref=:s limit 1"), {"s": sid}
            ).first()
        marker = RUNTIME / "state" / f"seeded-{sid}"
        if marker.exists() and not only:
            print(f"{sid}: kept", flush=True)
            continue
        started = time.monotonic()
        moment = at(m["day"], m["time"]) + timedelta(minutes=50)
        date_note(db, vault_store(c), sid, moment.date())
        try:
            with clock(moment):
                out = asyncio.run(one_session(c, sid, m["title"], bool(done)))
            keep = {k: v for k, v in out.items() if isinstance(v, (int, str, bool))}
            marker.touch()
            print(f"{sid}: {time.monotonic() - started:.0f}s {keep}", flush=True)
        except Exception as exc:  # noqa: BLE001 - report and go on with the next meeting
            failed += 1
            print(f"{sid}: FAILED {type(exc).__name__}: {exc}", flush=True)
    return failed


if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1)  # kill -USR1 prints where it is
    what, rest = sys.argv[1], sys.argv[2:]
    raise SystemExit(seed_vault() if what == "vault" else seed_sessions(rest))
