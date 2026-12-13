"""Settings → Diagnostics → Usage & analytics (``/v1/portal/settings/analytics``).

Reads the usage ledger (``usage_llm_calls`` / ``usage_tool_calls``, written by
``pawn_agent/core/usage.py``) and tables that already record activity:
``agent_runs``, ``vault_tasks``, ``device_commands``, ``browse_pulse_runs``,
``browse_workflow_runs`` and the Trail (``web_visits`` / ``web_pages``).

Queries are plain range selects and the aggregation happens in Python, so the
same code runs on Postgres and on the SQLite test databases. Payloads are
cached for :data:`CACHE_TTL_S` per range.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

RANGES: dict[str, tuple[timedelta, str]] = {
    "24h": (timedelta(hours=24), "hour"),
    "7d": (timedelta(days=7), "day"),
    "30d": (timedelta(days=30), "day"),
    "90d": (timedelta(days=90), "day"),
}
CACHE_TTL_S = 60.0
TOP_SERIES_MODELS = 5
BROWSER_TOOL_PREFIXES = ("browse", "connector")
FINAL_FAIL = {"error", "denied", "expired"}

_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _naive(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _clip(text: Optional[str], n: int = 300) -> Optional[str]:
    if text is None:
        return None
    text = str(text).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def percentile(values: Iterable[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (``q`` in 0..1); None for no values."""
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    k = max(0, min(len(data) - 1, int(round(q * (len(data) - 1)))))
    return round(float(data[k]), 1)


def _avg(values: list[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 1) if vals else None


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


# ── pricing ──────────────────────────────────────────────────────────────────


def price_table(cfg: Any) -> dict[str, tuple[float, float]]:
    """``{catalog id: (input, output)}`` per 1M tokens, for priced models only."""
    try:
        from pawn_agent.utils.model_catalog import catalog_entries  # noqa: PLC0415

        entries = catalog_entries(cfg)
    except Exception:  # noqa: BLE001 - no catalog: nothing is priced
        return {}
    out: dict[str, tuple[float, float]] = {}
    for e in entries:
        if e.price_input is None and e.price_output is None:
            continue
        out[e.id] = (float(e.price_input or 0.0), float(e.price_output or 0.0))
    return out


def call_cost(prices: dict[str, tuple[float, float]], model: str, tin: int, tout: int) -> float:
    price = prices.get(model)
    if not price:
        return 0.0
    return (tin * price[0] + tout * price[1]) / 1_000_000


# ── buckets ──────────────────────────────────────────────────────────────────


def _tz(cfg: Any) -> Any:
    from zoneinfo import ZoneInfo  # noqa: PLC0415

    name = getattr(getattr(cfg, "agent_scheduler", None), "timezone", None) or "UTC"
    try:
        return ZoneInfo(str(name))
    except Exception:  # noqa: BLE001
        return timezone.utc


def bucket_starts(since: datetime, until: datetime, bucket: str, tz: Any) -> list[datetime]:
    """Bucket starts (naive UTC) covering ``[since, until)``, aligned in *tz*."""
    local = since.replace(tzinfo=timezone.utc).astimezone(tz)
    if bucket == "hour":
        local = local.replace(minute=0, second=0, microsecond=0)
        step = timedelta(hours=1)
    else:
        local = local.replace(hour=0, minute=0, second=0, microsecond=0)
        step = timedelta(days=1)
    out: list[datetime] = []
    end = until.replace(tzinfo=timezone.utc)
    cur = local
    while cur < end:
        out.append(cur.astimezone(timezone.utc).replace(tzinfo=None))
        # Re-localise each step so day buckets follow DST changes.
        cur = (cur + step).astimezone(tz)
        if bucket == "day":
            cur = cur.replace(hour=0, minute=0, second=0, microsecond=0)
    return out


def _bucket_index(starts: list[datetime]) -> Callable[[datetime], int]:
    import bisect  # noqa: PLC0415

    def index(ts: datetime) -> int:
        return max(0, bisect.bisect_right(starts, ts) - 1)

    return index


# ── loaders (one select each; the tests seed these tables) ───────────────────


def _load(db: Any, stmt: Any) -> list[Any]:
    try:
        return list(db.execute(stmt).all())
    except Exception as exc:  # noqa: BLE001 - a missing table (old DB) is an empty section
        logger.debug("analytics query failed: %s", exc)
        db.rollback()
        return []


def _llm_rows(db: Any, since: datetime, until: datetime) -> list[Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import UsageLlmCall as T  # noqa: PLC0415

    return _load(
        db,
        sa.select(
            T.ts,
            T.model,
            T.source,
            T.purpose,
            T.conversation,
            T.run_id,
            T.prompt_tokens,
            T.completion_tokens,
            T.reasoning_tokens,
            T.elapsed_ms,
            T.ok,
        ).where(T.ts >= since, T.ts < until),
    )


def _tool_rows(db: Any, since: datetime, until: datetime) -> list[Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import UsageToolCall as T  # noqa: PLC0415

    return _load(
        db,
        sa.select(
            T.ts, T.tool, T.skill, T.source, T.run_id, T.ok, T.elapsed_ms, T.output_chars
        ).where(T.ts >= since, T.ts < until),
    )


def _run_rows(db: Any, since: datetime, until: datetime) -> list[Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import AgentRun as T  # noqa: PLC0415

    return _load(
        db,
        sa.select(
            T.id,
            T.created_at,
            T.started_at,
            T.completed_at,
            T.source,
            T.model,
            T.status,
            T.session_id,
            T.error,
            T.response,
        ).where(T.created_at >= since, T.created_at < until),
    )


# ── sections ─────────────────────────────────────────────────────────────────


def llm_section(
    rows: list[Any],
    prices: dict[str, tuple[float, float]],
    starts: list[datetime],
) -> dict[str, Any]:
    """Totals, per-model, per-source and series over ledger LLM rows."""
    index = _bucket_index(starts)
    models: dict[str, dict[str, Any]] = {}
    latencies: dict[str, list[float]] = defaultdict(list)
    sources: dict[tuple[str, str], dict[str, Any]] = {}
    convs: dict[str, dict[str, Any]] = {}
    by_bucket: list[Counter] = [Counter() for _ in starts]
    calls_bucket = [0] * len(starts)
    model_tokens: Counter = Counter()
    tot: Counter = Counter()
    cost_total = 0.0
    for r in rows:
        model = r.model or "?"
        tin, tout, treas = (
            int(r.prompt_tokens or 0),
            int(r.completion_tokens or 0),
            int(r.reasoning_tokens or 0),
        )
        tokens = tin + tout
        cost = call_cost(prices, model, tin, tout)
        cost_total += cost
        tot["calls"] += 1
        tot["prompt_tokens"] += tin
        tot["completion_tokens"] += tout
        tot["reasoning_tokens"] += treas
        if not r.ok:
            tot["errors"] += 1
        m = models.setdefault(
            model,
            {
                "model": model,
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "errors": 0,
                "cost": 0.0,
                "last_used": None,
            },
        )
        m["calls"] += 1
        m["prompt_tokens"] += tin
        m["completion_tokens"] += tout
        m["reasoning_tokens"] += treas
        m["errors"] += 0 if r.ok else 1
        m["cost"] += cost
        if m["last_used"] is None or r.ts > m["last_used"]:
            m["last_used"] = r.ts
        latencies[model].append(float(r.elapsed_ms or 0.0))
        model_tokens[model] += tokens

        key = (r.source or "other", r.purpose or "")
        s = sources.setdefault(
            key,
            {
                "source": key[0],
                "purpose": key[1] or None,
                "calls": 0,
                "tokens": 0,
                "runs": set(),
                "cost": 0.0,
            },
        )
        s["calls"] += 1
        s["tokens"] += tokens
        s["cost"] += cost
        if r.run_id:
            s["runs"].add(r.run_id)

        if r.conversation:
            c = convs.setdefault(
                r.conversation,
                {
                    "conversation": r.conversation,
                    "calls": 0,
                    "tokens": 0,
                    "cost": 0.0,
                    "last": None,
                },
            )
            c["calls"] += 1
            c["tokens"] += tokens
            c["cost"] += cost
            if c["last"] is None or r.ts > c["last"]:
                c["last"] = r.ts

        if starts:
            i = index(r.ts)
            by_bucket[i][model] += tokens
            calls_bucket[i] += 1

    top = [m for m, _ in model_tokens.most_common(TOP_SERIES_MODELS)]
    series_models = list(top)
    has_other = len(model_tokens) > len(top)
    if has_other:
        series_models.append("other")
    series = []
    for i, start in enumerate(starts):
        counts = by_bucket[i]
        values = {m: counts.get(m, 0) for m in top}
        if has_other:
            values["other"] = sum(v for k, v in counts.items() if k not in top)
        series.append({"t": _iso(start), "tokens": values, "calls": calls_bucket[i]})

    model_list = []
    for m in models.values():
        lat = latencies[m["model"]]
        m["avg_ms"] = _avg(lat)
        m["p95_ms"] = percentile(lat, 0.95)
        m["tokens"] = m["prompt_tokens"] + m["completion_tokens"]
        m["cost"] = round(m["cost"], 4)
        m["priced"] = m["model"] in prices
        m["last_used"] = _iso(m["last_used"])
        model_list.append(m)
    model_list.sort(key=lambda m: (-m["tokens"], -m["calls"]))

    source_list = []
    for s in sources.values():
        s["runs"] = len(s["runs"])
        s["cost"] = round(s["cost"], 4)
        source_list.append(s)
    source_list.sort(key=lambda s: (-s["tokens"], -s["calls"]))

    conv_list = sorted(convs.values(), key=lambda c: -c["tokens"])[:10]
    for c in conv_list:
        c["last"] = _iso(c["last"])
        c["cost"] = round(c["cost"], 4)

    totals = {
        "llm_calls": tot["calls"],
        "prompt_tokens": tot["prompt_tokens"],
        "completion_tokens": tot["completion_tokens"],
        "reasoning_tokens": tot["reasoning_tokens"],
        "tokens": tot["prompt_tokens"] + tot["completion_tokens"],
        "llm_errors": tot["errors"],
        "avg_latency_ms": _avg([float(r.elapsed_ms or 0.0) for r in rows]),
        "cost": round(cost_total, 4),
    }
    return {
        "totals": totals,
        "models": model_list,
        "sources": source_list,
        "conversations": conv_list,
        "series": series,
        "series_models": series_models,
    }


def tool_section(rows: list[Any], starts: list[datetime]) -> dict[str, Any]:
    index = _bucket_index(starts)
    tools: dict[str, dict[str, Any]] = {}
    lat: dict[str, list[float]] = defaultdict(list)
    out_chars: dict[str, list[float]] = defaultdict(list)
    per_bucket = [0] * len(starts)
    failures = 0
    for r in rows:
        t = tools.setdefault(
            r.tool,
            {
                "tool": r.tool,
                "calls": 0,
                "failures": 0,
                "last_used": None,
                "last_error_run_id": None,
                "skills": Counter(),
            },
        )
        t["calls"] += 1
        if not r.ok:
            t["failures"] += 1
            failures += 1
            t["last_error_run_id"] = r.run_id or t["last_error_run_id"]
        if r.elapsed_ms is not None:
            lat[r.tool].append(float(r.elapsed_ms))
        out_chars[r.tool].append(float(r.output_chars or 0))
        if r.skill:
            t["skills"][r.skill] += 1
        if t["last_used"] is None or r.ts > t["last_used"]:
            t["last_used"] = r.ts
        if starts:
            per_bucket[index(r.ts)] += 1
    out = []
    for t in tools.values():
        t["fail_rate"] = _rate(t["failures"], t["calls"])
        t["avg_ms"] = _avg(lat[t["tool"]])
        t["p95_ms"] = percentile(lat[t["tool"]], 0.95)
        t["avg_output_chars"] = int(_avg(out_chars[t["tool"]]) or 0)
        t["top_skill"] = t["skills"].most_common(1)[0][0] if t["skills"] else None
        del t["skills"]
        t["last_used"] = _iso(t["last_used"])
        out.append(t)
    out.sort(key=lambda t: -t["calls"])
    return {
        "tools": out,
        "per_bucket": per_bucket,
        "totals": {
            "tool_calls": len(rows),
            "tool_failures": failures,
            "tool_fail_rate": _rate(failures, len(rows)),
        },
    }


def runs_section(rows: list[Any], starts: list[datetime]) -> dict[str, Any]:
    index = _bucket_index(starts)
    by_source: dict[str, dict[str, Any]] = {}
    durations: dict[str, list[float]] = defaultdict(list)
    per_bucket = [0] * len(starts)
    failures = []
    step_limit = 0
    for r in rows:
        s = by_source.setdefault(
            r.source or "?",
            {
                "source": r.source or "?",
                "total": 0,
                "completed": 0,
                "failed": 0,
                "running": 0,
                "other": 0,
            },
        )
        s["total"] += 1
        status = r.status or ""
        if status in ("completed", "failed", "running"):
            s[status] += 1
        else:
            s["other"] += 1
        if r.started_at and r.completed_at:
            durations[s["source"]].append((r.completed_at - r.started_at).total_seconds())
        if "Stopped at the step limit" in (r.response or ""):
            step_limit += 1
        if status == "failed":
            failures.append(r)
        if starts and r.created_at:
            per_bucket[index(r.created_at)] += 1
    source_list = []
    for s in by_source.values():
        s["avg_s"] = _avg(durations[s["source"]])
        s["p95_s"] = percentile(durations[s["source"]], 0.95)
        s["fail_rate"] = _rate(s["failed"], s["total"])
        source_list.append(s)
    source_list.sort(key=lambda s: -s["total"])
    failures.sort(key=lambda r: r.created_at or datetime.min, reverse=True)
    total = len(rows)
    failed = sum(s["failed"] for s in source_list)
    return {
        "by_source": source_list,
        "failures": [
            {
                "id": r.id,
                "source": r.source,
                "model": r.model,
                "session_id": r.session_id,
                "error": _clip(r.error, 300),
                "created_at": _iso(r.created_at),
            }
            for r in failures[:20]
        ],
        "per_bucket": per_bucket,
        "totals": {"turns": total, "turn_failures": failed, "step_limit_stops": step_limit},
    }


def jobs_section(db: Any, since: datetime, until: datetime) -> dict[str, Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import VaultTask as T  # noqa: PLC0415

    rows = _load(db, sa.select(T.kind, T.status).where(T.created_at >= since, T.created_at < until))
    kinds: dict[str, dict[str, Any]] = {}
    for kind, status in rows:
        k = kinds.setdefault(kind or "?", {"kind": kind or "?", "total": 0, "by_status": Counter()})
        k["total"] += 1
        k["by_status"][status or "?"] += 1
    out = []
    for k in kinds.values():
        k["by_status"] = dict(k["by_status"])
        out.append(k)
    out.sort(key=lambda k: -k["total"])
    return {"kinds": out, "totals": {"jobs": len(rows)}}


def browser_section(db: Any, since: datetime, until: datetime) -> dict[str, Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import (  # noqa: PLC0415
        BrowsePulse,
        BrowsePulseRun,
        BrowseWorkflowRun,
        Device,
        DeviceCommand,
    )

    names = {d_id: name for d_id, name in _load(db, sa.select(Device.id, Device.name))}
    cmds = _load(
        db,
        sa.select(
            DeviceCommand.device_id,
            DeviceCommand.tool,
            DeviceCommand.status,
            DeviceCommand.created_at,
            DeviceCommand.completed_at,
        ).where(DeviceCommand.created_at >= since, DeviceCommand.created_at < until),
    )
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    lat: dict[tuple[str, str], list[float]] = defaultdict(list)
    browser_total = browser_failed = 0
    for device_id, tool, status, created, completed in cmds:
        key = (device_id, tool)
        g = groups.setdefault(
            key,
            {
                "device_id": device_id,
                "device": names.get(device_id) or device_id,
                "tool": tool,
                "browser": str(tool).startswith(BROWSER_TOOL_PREFIXES),
                "total": 0,
                "ok": 0,
                "failed": 0,
                "expired": 0,
                "pending": 0,
            },
        )
        g["total"] += 1
        if status == "ok":
            g["ok"] += 1
        elif status == "expired":
            g["expired"] += 1
        elif status in FINAL_FAIL:
            g["failed"] += 1
        else:
            g["pending"] += 1
        if created and completed:
            done, start = _naive(completed), _naive(created)
            if done and start:
                lat[key].append((done - start).total_seconds() * 1000)
        if g["browser"]:
            browser_total += 1
            browser_failed += 1 if status in FINAL_FAIL else 0
    commands = []
    for key, g in groups.items():
        g["avg_ms"] = _avg(lat[key])
        g["p95_ms"] = percentile(lat[key], 0.95)
        commands.append(g)
    commands.sort(key=lambda g: (not g["browser"], -g["total"]))

    pulse_names = {
        pid: name for pid, name in _load(db, sa.select(BrowsePulse.id, BrowsePulse.name))
    }
    pulse_runs = _load(
        db,
        sa.select(
            BrowsePulseRun.pulse_id,
            BrowsePulseRun.new,
            BrowsePulseRun.changed,
            BrowsePulseRun.alerted,
        ).where(BrowsePulseRun.run_at >= since, BrowsePulseRun.run_at < until),
    )
    by_pulse: dict[str, dict[str, Any]] = {}
    for pid, new, changed, alerted in pulse_runs:
        p = by_pulse.setdefault(
            pid,
            {
                "pulse_id": pid,
                "name": pulse_names.get(pid) or pid,
                "runs": 0,
                "new": 0,
                "changed": 0,
                "alerted": 0,
            },
        )
        p["runs"] += 1
        p["new"] += int(new or 0)
        p["changed"] += int(changed or 0)
        p["alerted"] += int(alerted or 0)
    pulses = sorted(by_pulse.values(), key=lambda p: -p["runs"])

    wf_rows = _load(
        db,
        sa.select(BrowseWorkflowRun.slug, BrowseWorkflowRun.op, BrowseWorkflowRun.status).where(
            BrowseWorkflowRun.created_at >= since.replace(tzinfo=timezone.utc),
            BrowseWorkflowRun.created_at < until.replace(tzinfo=timezone.utc),
        ),
    )
    wf: dict[str, dict[str, Any]] = {}
    for slug, op, status in wf_rows:
        w = wf.setdefault(
            slug, {"slug": slug, "total": 0, "by_status": Counter(), "ops": Counter()}
        )
        w["total"] += 1
        w["by_status"][status or "?"] += 1
        w["ops"][op or "?"] += 1
    workflows = []
    for w in wf.values():
        w["by_status"] = dict(w["by_status"])
        w["ops"] = dict(w["ops"])
        workflows.append(w)
    workflows.sort(key=lambda w: -w["total"])

    return {
        "commands": commands,
        "pulses": pulses,
        "workflows": workflows,
        "trail": trail_section(db, since, until),
        "totals": {
            "device_commands": len(cmds),
            "browser_commands": browser_total,
            "browser_failures": browser_failed,
            "pulse_runs": len(pulse_runs),
            "pulse_alerts": sum(p["alerted"] for p in pulses),
            "workflow_actions": len(wf_rows),
        },
    }


def trail_section(db: Any, since: datetime, until: datetime) -> dict[str, Any]:
    import sqlalchemy as sa  # noqa: PLC0415

    try:
        from pawn_server.core.portal_models import WebPage, WebVisit  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {"visits": 0, "pages": 0, "dwell_s": 0, "top_hosts": []}
    rows = _load(
        db,
        sa.select(WebVisit.page_id, WebVisit.dwell_s, WebPage.domain)
        .join(WebPage, WebPage.id == WebVisit.page_id)
        .where(WebVisit.visited_at >= since, WebVisit.visited_at < until),
    )
    hosts: dict[str, dict[str, Any]] = {}
    pages: set[str] = set()
    dwell = 0
    for page_id, dwell_s, domain in rows:
        pages.add(page_id)
        dwell += int(dwell_s or 0)
        h = hosts.setdefault(domain or "?", {"domain": domain or "?", "visits": 0, "dwell_s": 0})
        h["visits"] += 1
        h["dwell_s"] += int(dwell_s or 0)
    top = sorted(hosts.values(), key=lambda h: (-h["dwell_s"], -h["visits"]))[:10]
    return {"visits": len(rows), "pages": len(pages), "dwell_s": dwell, "top_hosts": top}


def _chat_titles(db: Any, keys: list[str]) -> dict[str, tuple[str, str]]:
    if not keys:
        return {}
    import sqlalchemy as sa  # noqa: PLC0415

    try:
        from pawn_server.core.portal_models import PortalChat  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {}
    rows = _load(
        db,
        sa.select(PortalChat.conversation_key, PortalChat.id, PortalChat.title).where(
            PortalChat.conversation_key.in_(keys)
        ),
    )
    return {key: (cid, title) for key, cid, title in rows}


# ── payload ──────────────────────────────────────────────────────────────────


def _window(range_key: str, now: Optional[datetime] = None) -> tuple[datetime, datetime, str]:
    span, bucket = RANGES.get(range_key) or RANGES["7d"]
    until = now or _now()
    return until - span, until, bucket


def _period_totals(
    db: Any, since: datetime, until: datetime, prices: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    """Headline numbers only, for the previous-period comparison."""
    llm = llm_section(_llm_rows(db, since, until), prices, [])
    tools = tool_section(_tool_rows(db, since, until), [])
    runs = runs_section(_run_rows(db, since, until), [])
    return {**llm["totals"], **tools["totals"], **runs["totals"]}


def analytics_payload(
    cfg: Any, range_key: str = "7d", *, now: Optional[datetime] = None
) -> dict[str, Any]:
    """Everything the Usage & analytics page shows for one range."""
    from pawn_agent.utils.db import _get_session  # noqa: PLC0415

    if range_key not in RANGES:
        range_key = "7d"
    since, until, bucket = _window(range_key, now)
    tz = _tz(cfg)
    starts = bucket_starts(since, until, bucket, tz)
    prices = price_table(cfg)
    section = getattr(cfg, "analytics", None)

    with _get_session(cfg.db_dsn) as db:
        llm = llm_section(_llm_rows(db, since, until), prices, starts)
        tools = tool_section(_tool_rows(db, since, until), starts)
        runs = runs_section(_run_rows(db, since, until), starts)
        jobs = jobs_section(db, since, until)
        browser = browser_section(db, since, until)
        prev = _period_totals(db, since - (until - since), since, prices)
        titles = _chat_titles(db, [c["conversation"] for c in llm["conversations"]])
        first = _first_ledger_row(db)

    for c in llm["conversations"]:
        hit = titles.get(c["conversation"])
        c["chat_id"] = hit[0] if hit else None
        c["title"] = hit[1] if hit else None

    series = []
    for i, point in enumerate(llm["series"]):
        series.append(
            {
                **point,
                "turns": runs["per_bucket"][i] if i < len(runs["per_bucket"]) else 0,
                "tool_calls": tools["per_bucket"][i] if i < len(tools["per_bucket"]) else 0,
            }
        )

    totals = {
        **llm["totals"],
        **tools["totals"],
        **runs["totals"],
        **jobs["totals"],
        **browser["totals"],
    }
    return {
        "range": range_key,
        "bucket": bucket,
        "since": _iso(since),
        "until": _iso(until),
        "timezone": str(getattr(tz, "key", "UTC")),
        "generated_at": _iso(_now()),
        "recording": bool(getattr(section, "enabled", True)) if section is not None else True,
        "ledger_since": _iso(first),
        "priced": bool(prices),
        "totals": totals,
        "previous": prev,
        "series": series,
        "series_models": llm["series_models"],
        "models": llm["models"],
        "sources": llm["sources"],
        "conversations": llm["conversations"],
        "tools": tools["tools"],
        "runs": {"by_source": runs["by_source"], "failures": runs["failures"]},
        "jobs": jobs["kinds"],
        "browser": {k: browser[k] for k in ("commands", "pulses", "workflows", "trail")},
    }


def _first_ledger_row(db: Any) -> Optional[datetime]:
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import UsageLlmCall  # noqa: PLC0415

    rows = _load(db, sa.select(sa.func.min(UsageLlmCall.ts)))
    return rows[0][0] if rows and rows[0][0] else None


def cached_payload(cfg: Any, range_key: str, *, refresh: bool = False) -> dict[str, Any]:
    with _cache_lock:
        hit = _cache.get(range_key)
        if hit and not refresh and time.monotonic() - hit[0] < CACHE_TTL_S:
            return hit[1]
    payload = analytics_payload(cfg, range_key)
    with _cache_lock:
        _cache[range_key] = (time.monotonic(), payload)
    return payload


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


# ── drill-down ───────────────────────────────────────────────────────────────


def calls_payload(
    cfg: Any,
    *,
    kind: str = "llm",
    range_key: str = "7d",
    model: Optional[str] = None,
    source: Optional[str] = None,
    purpose: Optional[str] = None,
    tool: Optional[str] = None,
    run_id: Optional[str] = None,
    conversation: Optional[str] = None,
    failed: bool = False,
    limit: int = 100,
) -> dict[str, Any]:
    """Raw ledger rows behind a table row, newest first."""
    import sqlalchemy as sa  # noqa: PLC0415

    from pawn_agent.utils.db import UsageLlmCall, UsageToolCall, _get_session  # noqa: PLC0415

    since, until, _bucket = _window(range_key)
    limit = max(1, min(int(limit or 100), 500))
    prices = price_table(cfg)
    T: Any = UsageToolCall if kind == "tool" else UsageLlmCall
    stmt = sa.select(T).where(T.ts >= since, T.ts < until)
    if run_id:
        stmt = stmt.where(T.run_id == run_id)
    if source:
        stmt = stmt.where(T.source == source)
    if conversation:
        stmt = stmt.where(T.conversation == conversation)
    if failed:
        stmt = stmt.where(T.ok.is_(False))
    if kind == "tool":
        if tool:
            stmt = stmt.where(T.tool == tool)
    else:
        if model:
            stmt = stmt.where(T.model == model)
        if purpose:
            stmt = stmt.where(T.purpose == purpose)
    stmt = stmt.order_by(T.ts.desc()).limit(limit)
    with _get_session(cfg.db_dsn) as db:
        rows = list(db.scalars(stmt).all())
        run_ids = sorted({r.run_id for r in rows if r.run_id})
        chats = _run_chats(db, run_ids)
        return {
            "kind": "tool" if kind == "tool" else "llm",
            "items": _call_items(rows, kind, chats, prices),
        }


def _call_items(
    rows: list[Any], kind: str, chats: dict[str, str], prices: dict[str, tuple[float, float]]
) -> list[dict[str, Any]]:
    items = []
    for r in rows:
        item: dict[str, Any] = {
            "id": r.id,
            "ts": _iso(r.ts),
            "source": r.source,
            "run_id": r.run_id,
            "conversation": r.conversation,
            "ok": bool(r.ok),
            "elapsed_ms": r.elapsed_ms,
            "chat_id": chats.get(r.run_id) if r.run_id else None,
        }
        if kind == "tool":
            item.update(
                {
                    "tool": r.tool,
                    "skill": r.skill,
                    "returncode": r.returncode,
                    "output_chars": r.output_chars,
                }
            )
        else:
            item.update(
                {
                    "model": r.model,
                    "purpose": r.purpose,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "reasoning_tokens": r.reasoning_tokens,
                    "error_kind": r.error_kind,
                    "cost": round(
                        call_cost(prices, r.model, r.prompt_tokens, r.completion_tokens), 6
                    ),
                }
            )
        items.append(item)
    return items


def _run_chats(db: Any, run_ids: list[str]) -> dict[str, str]:
    """``{run id: portal chat id}`` for runs that answered in a portal chat."""
    if not run_ids:
        return {}
    import sqlalchemy as sa  # noqa: PLC0415

    try:
        from pawn_server.core.portal_models import PortalMessage  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {}
    rows = _load(
        db,
        sa.select(PortalMessage.run_id, PortalMessage.chat_id).where(
            PortalMessage.run_id.in_(run_ids)
        ),
    )
    return {run_id: chat_id for run_id, chat_id in rows}
