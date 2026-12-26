"""Shared helpers of the demo seeder. Import only from scripts run by demo/run.py."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parent.parent
STORY = REPO / "demo/story"
RUNTIME = Path(os.environ["PAWN_DEMO_HOME"])
TZ = ZoneInfo("Europe/Rome")
API = "http://127.0.0.1:8100"
HEADERS = {"Authorization": "Bearer pawn-demo"}

sys.path.append(str(RUNTIME / "pylib"))


def story(name: str) -> Any:
    return json.loads((STORY / f"{name}.json").read_text())


def cfg() -> Any:
    from pawn_agent.utils.config import load_config

    return load_config()


def workday(offset: int, today: date | None = None) -> date:
    """*offset* days from today, moved off the weekend (earlier in the past, later ahead)."""
    day = (today or datetime.now(TZ).date()) + timedelta(days=offset)
    step = 1 if offset > 0 else -1
    while day.weekday() > 4:
        day += timedelta(days=step)
    return day


def at(offset: int, hhmm: str) -> datetime:
    """Local, timezone-aware moment on the workday *offset* days from today."""
    hour, minute = (int(x) for x in hhmm.split(":"))
    return datetime.combine(workday(offset), time(hour, minute), TZ)


def s3_client() -> Any:
    import boto3
    from botocore.config import Config

    c = cfg().s3
    return boto3.client(
        "s3",
        endpoint_url=c.endpoint_url,
        aws_access_key_id=c.access_key,
        aws_secret_access_key=c.secret_key,
        region_name=c.region,
        config=Config(s3={"addressing_style": "path"}),
    )


def ensure_buckets() -> None:
    client = s3_client()
    have = {b["Name"] for b in client.list_buckets().get("Buckets", [])}
    for name in ("demo-audio", "demo-vault"):
        if name not in have:
            client.create_bucket(Bucket=name)


@contextmanager
def clock(moment: datetime) -> Iterator[None]:
    """Run a block as if it were *moment* (ticking), except for S3 signing and HTTP."""
    import botocore.auth
    import botocore.signers
    import botocore.utils
    import freezegun
    import lancedb  # noqa: F401 - importing it (and pyarrow) under a simulated clock deadlocks

    real = freezegun.api.real_datetime

    def now(remove_tzinfo: bool = True) -> datetime:
        value = real.now(ZoneInfo("UTC"))
        return value.replace(tzinfo=None) if remove_tzinfo else value

    for module in (botocore.auth, botocore.signers, botocore.utils):
        module.get_current_datetime = now  # signatures need the real time
    freezegun.configure(extend_ignore_list=["botocore", "boto3", "urllib3", "httpx", "httpcore", "litellm", "asyncio"])
    utc = moment.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
    offset = moment.utcoffset() or timedelta(0)
    with freezegun.freeze_time(utc, tz_offset=offset, tick=True, real_asyncio=True):
        yield
