"""Pulses: run a recipe on a schedule and alert when its output changes.

A pulse firing costs no tokens unless its condition is ``llm`` or the recipe
breaks: the device runs the approved script (``browse_run``), this module
compares the JSON with the last run in code and checks the condition.

- ``new``: list entries whose id was never seen (one object: any change).
- ``changed``: new entries plus entries whose fields changed.
- ``code``: a small expression over each new or changed entry, e.g.
  ``num(price) < 200`` or ``num(price) < num(prev.price)``.
- ``llm``: the background model picks the new or changed entries that match
  the pulse's criteria.

The first successful run only records a baseline. Matches become one Item
(kind ``pulse``); ``interrupt`` pulses also notify (Matrix / ntfy).

When the recipe breaks, the background model rewrites the script from the
recipe's own steps and a fresh outline of the start page. A read-only recipe
whose new script returns valid data is used straight away (same origins, so
nothing new is allowed); otherwise the new hash waits for approval. After
``browse.pulses.max_repairs`` failed repairs the pulse pauses with an Item.
See docs/BROWSE.md.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import operator
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import select

from pawn_agent.utils.db import BrowsePulse, _get_session

logger = logging.getLogger(__name__)

CONDITION_KINDS = ("new", "changed", "code", "llm")
LIVE = ("active", "paused")
_EVERY_RE = re.compile(r"^\s*(\d+)\s*(s|sec|m|min|h|hr|hour|d|day)s?\s*$", re.I)
_UNIT_S = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600, "hour": 3600}
_UNIT_S.update({"d": 86400, "day": 86400})


class PulseError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── Rows ──────────────────────────────────────────────────────────────────


def pulse_view(row: BrowsePulse) -> dict[str, Any]:
    state = dict(row.state or {})
    return {
        "id": row.id,
        "name": row.name,
        "recipe": row.recipe,
        "sha256": row.sha256,
        "pending_sha256": row.pending_sha256,
        "device": row.device,
        "schedule": (
            f"every {_human_seconds(row.interval_seconds or 0)}"
            if row.schedule_kind == "interval"
            else f"cron {row.cron_expression} ({row.timezone})"
        ),
        "condition_kind": row.condition_kind,
        "condition": row.condition,
        "interrupt": bool(row.interrupt),
        "status": row.status,
        "paused_reason": row.paused_reason,
        "failures": row.failures,
        "repairs": row.repairs,
        "entries": state.get("count"),
        "last_error": state.get("last_error"),
        "next_run_at": row.next_run_at.isoformat() if row.next_run_at else None,
        "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
        "last_alert_at": row.last_alert_at.isoformat() if row.last_alert_at else None,
    }


def _human_seconds(seconds: int) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def parse_every(text: str) -> int:
    match = _EVERY_RE.match(text or "")
    if not match:
        raise PulseError("every must look like 30m, 2h or 1d")
    return int(match.group(1)) * _UNIT_S[match.group(2).lower()]


def next_run(row: BrowsePulse, after: Optional[datetime] = None) -> datetime:
    from pawn_agent.core.scheduler import calculate_next_run_at  # noqa: PLC0415

    when = calculate_next_run_at(
        schedule_kind=row.schedule_kind,
        timezone_name=row.timezone or "UTC",
        after=(after or _now()).replace(tzinfo=timezone.utc),
        interval_seconds=row.interval_seconds,
        cron_expression=row.cron_expression,
    )
    assert when is not None
    return when.astimezone(timezone.utc).replace(tzinfo=None)


def create_pulse(
    dsn: str,
    *,
    name: str,
    recipe: str,
    sha256: str,
    device: str,
    every: Optional[str] = None,
    cron: Optional[str] = None,
    timezone_name: str = "UTC",
    condition_kind: str = "new",
    condition: Optional[str] = None,
    interrupt: bool = False,
    min_interval_s: int = 300,
) -> dict[str, Any]:
    """Record a proposed pulse. Nothing runs until :func:`approve_pulse`."""
    if condition_kind not in CONDITION_KINDS:
        raise PulseError(f"condition must be one of {', '.join(CONDITION_KINDS)}")
    if condition_kind == "code":
        compile_condition(condition or "")
    if condition_kind == "llm" and not (condition or "").strip():
        raise PulseError("an llm condition needs criteria text")
    if bool(every) == bool(cron):
        raise PulseError("give exactly one of every (30m, 1h, 1d) or cron")
    interval = parse_every(every) if every else None
    if interval is not None and interval < min_interval_s:
        raise PulseError(f"pulses run at most every {_human_seconds(min_interval_s)}")
    if cron:
        from croniter import croniter  # type: ignore[import-untyped]  # noqa: PLC0415

        if not croniter.is_valid(cron):
            raise PulseError(f"invalid cron expression {cron!r}")
    now = _now()
    row = BrowsePulse(
        id=uuid.uuid4().hex[:10],
        name=(name or recipe).strip()[:120],
        recipe=recipe,
        sha256=sha256,
        device=device,
        schedule_kind="interval" if interval else "cron",
        interval_seconds=interval,
        cron_expression=cron,
        timezone=timezone_name or "UTC",
        condition_kind=condition_kind,
        condition=(condition or "").strip() or None,
        interrupt=bool(interrupt),
        status="proposed",
        state={},
        failures=0,
        repairs=0,
        created_at=now,
        updated_at=now,
    )
    with _get_session(dsn) as db:
        db.add(row)
        db.flush()
        return pulse_view(row)


def _get(db: Any, pulse_id: str) -> BrowsePulse:
    row = db.get(BrowsePulse, pulse_id)
    if row is None:
        rows = db.scalars(select(BrowsePulse).where(BrowsePulse.id.like(f"{pulse_id}%"))).all()
        if len(rows) == 1:
            row = rows[0]
    assert row is None or isinstance(row, BrowsePulse)
    if row is None:
        raise PulseError(f"no pulse {pulse_id!r}")
    return row


def get_pulse(dsn: str, pulse_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        return pulse_view(_get(db, pulse_id))


def list_pulses(dsn: str, *, include_rejected: bool = False) -> list[dict[str, Any]]:
    with _get_session(dsn) as db:
        query = select(BrowsePulse).order_by(BrowsePulse.created_at)
        if not include_rejected:
            query = query.where(BrowsePulse.status != "rejected")
        return [pulse_view(r) for r in db.scalars(query).all()]


def approve_pulse(dsn: str, pulse_id: str) -> dict[str, Any]:
    """Start the pulse, approving its recipe hash (or the pending one)."""
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if row.status == "rejected":
            raise PulseError(f"pulse {row.id} was rejected")
        if row.pending_sha256:
            row.sha256 = row.pending_sha256
            row.pending_sha256 = None
        row.status = "active"
        row.paused_reason = None
        row.failures = 0
        row.approved_at = _now()
        row.next_run_at = _now()
        row.updated_at = _now()
        return pulse_view(row)


def set_status(dsn: str, pulse_id: str, status: str, reason: Optional[str] = None) -> dict:
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        if status == "active" and row.approved_at is None:
            raise PulseError(f"pulse {row.id} was never approved")
        if status == "active" and row.pending_sha256:
            raise PulseError(f"pulse {row.id} has a changed recipe waiting for approval")
        row.status = status
        row.paused_reason = reason if status == "paused" else None
        if status == "active":
            row.failures = 0
            row.next_run_at = _now()
        row.updated_at = _now()
        return pulse_view(row)


def delete_pulse(dsn: str, pulse_id: str) -> None:
    with _get_session(dsn) as db:
        db.delete(_get(db, pulse_id))


def is_approved(dsn: str, recipe: str, sha256: str) -> bool:
    """True when some approved pulse runs this exact recipe hash."""
    with _get_session(dsn) as db:
        return (
            db.scalar(
                select(BrowsePulse.id).where(
                    BrowsePulse.recipe == recipe,
                    BrowsePulse.sha256 == sha256,
                    BrowsePulse.status.in_(LIVE),
                    BrowsePulse.approved_at.is_not(None),
                )
            )
            is not None
        )


def due_pulses(dsn: str, now: Optional[datetime] = None, limit: int = 10) -> list[str]:
    with _get_session(dsn) as db:
        return list(
            db.scalars(
                select(BrowsePulse.id)
                .where(BrowsePulse.status == "active", BrowsePulse.next_run_at <= (now or _now()))
                .order_by(BrowsePulse.next_run_at)
                .limit(limit)
            ).all()
        )


# ── Comparing runs ────────────────────────────────────────────────────────


def _key(entry: Any, id_field: str) -> str:
    return str(entry.get(id_field)) if isinstance(entry, dict) else ""


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def diff(
    output: Any, state: dict[str, Any], id_field: str
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Return ``(new, changed)``; ``changed`` pairs are ``(entry, previous)``.

    One object counts as a single entry keyed ``_page``.
    """
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    field = id_field if isinstance(output, list) else "_page"
    last: dict[str, Any] = dict(state.get("last") or {})
    seen = set(state.get("seen") or [])
    new: list[dict[str, Any]] = []
    changed: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for entry in entries:
        key = _key(entry, field)
        if not key:
            continue
        previous = last.get(key)
        if key not in seen and previous is None:
            new.append(entry)
        elif previous is not None and _digest(previous) != _digest(entry):
            changed.append((entry, previous))
    return new, changed


def next_state(output: Any, state: dict[str, Any], id_field: str, keep: int = 2000) -> dict:
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    field = id_field if isinstance(output, list) else "_page"
    last = {_key(e, field): e for e in entries if _key(e, field)}
    seen = list(dict.fromkeys([*(state.get("seen") or []), *last]))[-keep:]
    return {**state, "last": last, "seen": seen, "count": len(last), "baseline": True}


# ── Conditions ────────────────────────────────────────────────────────────


def num(value: Any) -> float:
    """A number out of text like '€ 1.299,00', '$1,299.99', '12 GB' (nan if none)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"-?\d[\d.,']*", str(value or ""))
    if not match:
        return float("nan")
    raw = match.group(0).replace("'", "")
    if "," in raw and "." in raw:
        decimal = "," if raw.rfind(",") > raw.rfind(".") else "."
        raw = raw.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in raw:
        head, _, tail = raw.rpartition(",")
        raw = raw.replace(",", "") if len(tail) == 3 and head else raw.replace(",", ".")
    elif raw.count(".") > 1 or (raw.count(".") == 1 and len(raw.rpartition(".")[2]) == 3):
        raw = raw.replace(".", "")
    try:
        return float(raw.rstrip("."))
    except ValueError:
        return float("nan")


class _Fields:
    """Attribute access over a dict (``prev.price``); missing keys are None."""

    def __init__(self, data: Optional[dict[str, Any]]) -> None:
        self._data = data or {}

    def get(self, name: str) -> Any:
        return self._data.get(name)


_FUNCS: dict[str, Callable[..., Any]] = {
    "num": num,
    "len": lambda v: len(v) if v is not None else 0,
    "lower": lambda v: str(v or "").lower(),
    "contains": lambda a, b: str(b or "").lower() in str(a or "").lower(),
}
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def compile_condition(text: str) -> ast.Expression:
    """Parse a ``code`` condition, allowing only simple, safe expressions."""
    try:
        tree = ast.parse((text or "").strip(), mode="eval")
    except SyntaxError as exc:
        raise PulseError(f"condition is not a valid expression: {exc.msg}") from exc
    allowed = (
        ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
        ast.BinOp, ast.Compare, ast.Name, ast.Load, ast.Constant, ast.Attribute,
        ast.Call, ast.List, ast.Tuple, *_BINOPS, *_CMPOPS,
    )  # fmt: skip
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise PulseError(f"conditions cannot use {type(node).__name__}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in _FUNCS
        ):
            raise PulseError(f"conditions may only call {', '.join(_FUNCS)}")
        if isinstance(node, ast.Attribute) and not (
            isinstance(node.value, ast.Name) and node.value.id in ("prev", "item")
        ):
            raise PulseError("only prev.<field> and item.<field> may use dots")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PulseError("fields cannot start with _")
    return tree


def evaluate(tree: ast.Expression, entry: dict[str, Any], prev: Optional[dict]) -> bool:
    item, before = _Fields(entry), _Fields(prev)

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            return item.get(node.id)
        if isinstance(node, ast.Attribute):
            source = before if node.value.id == "prev" else item  # type: ignore[attr-defined]
            return source.get(node.attr)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.BoolOp):
            values = (ev(v) for v in node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.UnaryOp):
            value = ev(node.operand)
            return (not value) if isinstance(node.op, ast.Not) else -value
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp)
                if not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])  # type: ignore[attr-defined]
        raise PulseError(f"unsupported {type(node).__name__}")

    try:
        return bool(ev(tree))
    except Exception:  # noqa: BLE001 — a missing field or bad value means "no match"
        return False


def examples_block(examples: list[dict[str, Any]]) -> str:
    """Earlier verdicts on this pulse's alerts, for the ``llm`` prompt."""
    if not examples:
        return ""
    lines = [
        "Earlier alerts from this watch and what the user did with them "
        "(kept = wanted, dropped = should not have alerted):"
    ]
    for ex in examples:
        lines.append(f"- {'kept' if ex['verdict'] == 'accept' else 'dropped'}: {ex['entry']}")
    return "\n".join(lines) + "\n\n"


def llm_matches(
    cfg: Any,
    criteria: str,
    candidates: list[tuple[dict[str, Any], Optional[dict]]],
    key: str,
    examples: Optional[list[dict[str, Any]]] = None,
) -> list[tuple[dict[str, Any], str]]:
    """Ask the background model which candidates match *criteria*.

    *examples* are the user's verdicts on earlier alerts (``pulse_examples``).
    """
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    rows: list[dict[str, Any]] = [
        {"key": _key(e, key) or str(i), "entry": e, **({"before": p} if p else {})}
        for i, (e, p) in enumerate(candidates)
    ]
    prompt = (
        "You watch a web page for the user. Below are entries that are new or changed "
        "since the last check. Pick the ones that match the user's criteria.\n\n"
        f"Criteria: {criteria}\n\n"
        + examples_block(examples or [])
        + "Entries (JSON):\n"
        + json.dumps(rows, ensure_ascii=False, default=str)[:30000]
        + '\n\nAnswer with JSON only: {"matches": [{"key": "...", "why": "one short '
        'sentence"}]}. Use an empty list when nothing matches. Never invent keys.'
    )
    raw = complete_text(cfg, [{"role": "user", "content": prompt}], session="pulse-condition")
    picked = parse_json_object(raw).get("matches") or []
    by_key: dict[str, dict[str, Any]] = {str(r["key"]): r["entry"] for r in rows}
    out: list[tuple[dict[str, Any], str]] = []
    for match in picked if isinstance(picked, list) else []:
        if isinstance(match, dict) and str(match.get("key")) in by_key:
            out.append((by_key[str(match["key"])], str(match.get("why") or "")[:300]))
    return out


def find_matches(
    cfg: Any,
    kind: str,
    condition: Optional[str],
    new: list[dict[str, Any]],
    changed: list[tuple[dict[str, Any], dict[str, Any]]],
    id_field: str,
    pulse_id: Optional[str] = None,
) -> list[tuple[dict[str, Any], str]]:
    """Entries that should alert, each with a short reason."""
    if kind == "new":
        return [(e, "new") for e in new]
    if kind == "changed":
        return [(e, "new") for e in new] + [(e, "changed") for e, _ in changed]
    candidates: list[tuple[dict[str, Any], Optional[dict]]] = [(e, None) for e in new]
    candidates += [(e, p) for e, p in changed]
    if not candidates:
        return []
    if kind == "code":
        tree = compile_condition(condition or "")
        return [
            (e, "new" if p is None else "changed") for e, p in candidates if evaluate(tree, e, p)
        ]
    examples: list[dict[str, Any]] = []
    if pulse_id:
        from pawn_agent.core.emergence.labels import pulse_examples  # noqa: PLC0415

        examples = pulse_examples(cfg.db_dsn, pulse_id)
    return llm_matches(cfg, condition or "", candidates, id_field, examples)


def only_new_matches(
    output: Any,
    state: dict[str, Any],
    id_field: str,
    new: list[dict[str, Any]],
    changed: list[tuple[dict[str, Any], dict[str, Any]]],
    matches: list[tuple[dict[str, Any], str]],
) -> tuple[list[tuple[dict[str, Any], str]], list[str]]:
    """Alert once when an entry starts matching, not on every later change.

    ``state["alerted"]`` holds the keys that matched and were alerted. A key
    leaves it when the entry disappears or changes without matching, so it can
    alert again the next time it crosses. Returns ``(matches, alerted)``.
    """
    field = id_field if isinstance(output, list) else "_page"
    entries = output if isinstance(output, list) else [{"_page": True, **(output or {})}]
    current = {_key(e, field) for e in entries}
    looked_at = {_key(e, field) for e in new} | {_key(e, field) for e, _ in changed}
    matched = {_key(e, field) for e, _ in matches}
    before = set(state.get("alerted") or [])
    fresh = [(e, why) for e, why in matches if _key(e, field) not in before]
    alerted = ((before & current) - (looked_at - matched)) | matched
    return fresh, sorted(alerted)


def condition_fields(kind: str, condition: Optional[str]) -> list[str]:
    """Entry fields a ``code`` condition reads, in the order it reads them."""
    if kind != "code" or not condition:
        return []
    found: list[tuple[int, str]] = []
    for node in ast.walk(compile_condition(condition)):
        if isinstance(node, ast.Name) and node.id not in (*_FUNCS, "prev", "item"):
            found.append((node.col_offset, node.id))
        elif isinstance(node, ast.Attribute):
            found.append((node.col_offset, node.attr))
    names = [n for _, n in sorted(found) if n not in ("True", "False", "None")]
    return list(dict.fromkeys(names))


# ── Alerts ────────────────────────────────────────────────────────────────


def _short_url(value: Any) -> str:
    text = re.sub(r"^https?://(www\.)?", "", str(value))
    return text if len(text) <= 60 else text[:57] + "…"


def _entry_label(entry: dict[str, Any], fields: tuple[str, ...] = ()) -> str:
    for field in ("title", "name", "summary", "text", "id"):
        value = entry.get(field)
        if value not in (None, ""):
            label = str(value)
            break
    else:
        label = json.dumps({k: v for k, v in entry.items() if k != "_page"}, default=str)
    keys = list(dict.fromkeys([*fields, "price", "status", "severity", "score", "date"]))
    extras = [
        f"{k}: {entry[k]}"
        for k in keys
        if entry.get(k) not in (None, "") and str(entry[k]) not in label
    ]
    if not extras and entry.get("url"):
        extras.append(_short_url(entry["url"]))
    return label[:160] + (f" ({', '.join(extras)[:160]})" if extras else "")


def make_item(
    cfg: Any, pulse: dict[str, Any], matches: list[tuple[dict[str, Any], str]], url: str
) -> dict[str, Any]:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    count = len(matches)
    fields = tuple(condition_fields(pulse["condition_kind"], pulse["condition"]))
    head = _entry_label(matches[0][0], fields)
    text = f"{pulse['name']}: {head}" + (f" (+{count - 1} more)" if count > 1 else "")
    lines = [
        f"- {_entry_label(e, fields)} — {why}"
        + (f" — {e['url']}" if isinstance(e.get("url"), str) else "")
        for e, why in matches[:20]
    ]
    if count > 20:
        lines.append(f"- … and {count - 20} more")
    keys = ",".join(sorted(_digest(e) for e, _ in matches))
    return itemdb.insert_item(
        cfg.db_dsn,
        source_kind="pulse",
        source_ref=pulse["id"],
        kind="pulse",
        text=text[:500],
        context="\n".join(lines),
        reason=f"Pulse {pulse['name']} ({pulse['condition_kind']}) on {url}",
        fingerprint=hashlib.sha256(f"{pulse['id']}:{keys}".encode()).hexdigest(),
        interrupt=bool(pulse["interrupt"]),
        status="new",
        payload={
            "pulse_id": pulse["id"],
            "recipe": pulse["recipe"],
            "url": url,
            "matches": [e for e, _ in matches[:50]],
        },
    )


def proposal_item(cfg: Any, pulse: dict[str, Any], text: str, reason: str) -> Optional[dict]:
    """An inbox item the user can approve (kind ``pulse_proposal``)."""
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    sha = pulse.get("pending_sha256") or pulse["sha256"]
    try:
        return itemdb.insert_item(
            cfg.db_dsn,
            source_kind="pulse",
            source_ref=pulse["id"],
            kind="pulse_proposal",
            text=text[:500],
            reason=reason,
            fingerprint=hashlib.sha256(f"{pulse['id']}:{sha}".encode()).hexdigest(),
            interrupt=False,
            status="new",
            payload={"pulse_id": pulse["id"], "recipe": pulse["recipe"], "sha256": sha},
        )
    except Exception as exc:  # noqa: BLE001 — approval still works from the CLI
        logger.info("pulse proposal item skipped: %s", exc)
        return None


def info_item(cfg: Any, pulse: dict[str, Any], text: str, reason: str) -> None:
    from pawn_agent.core.coworker import db as itemdb  # noqa: PLC0415

    try:
        itemdb.insert_item(
            cfg.db_dsn,
            source_kind="pulse",
            source_ref=pulse["id"],
            kind="pulse",
            text=text[:500],
            reason=reason,
            fingerprint=hashlib.sha256(
                f"{pulse['id']}:{text}:{_now():%Y%m%d}".encode()
            ).hexdigest(),
            interrupt=False,
            status="new",
            payload={"pulse_id": pulse["id"], "recipe": pulse["recipe"]},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("pulse item failed: %s", exc)


# ── Firing ────────────────────────────────────────────────────────────────

RunCommand = Callable[..., dict[str, Any]]


def _device_for(cfg: Any, pulse_device: str, tool: str = "browse_run") -> str:
    """The device id for this run (``server`` / ``my-browser`` / ``any`` / a name).

    Raises ``CommandError`` when no such browser is online; callers treat that
    as an offline run.
    """
    from pawn_server.core.browser.routing import resolve_browser  # noqa: PLC0415

    return resolve_browser(cfg, pulse_device, tool)


def _save(dsn: str, pulse_id: str, **fields: Any) -> dict[str, Any]:
    with _get_session(dsn) as db:
        row = _get(db, pulse_id)
        for key, value in fields.items():
            setattr(row, key, value)
        row.updated_at = _now()
        return pulse_view(row)


def _state(dsn: str, pulse_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        return dict(_get(db, pulse_id).state or {})


async def fire_pulse(
    cfg: Any, pulse_id: str, *, run: Optional[RunCommand] = None
) -> dict[str, Any]:
    """Run one pulse now. Returns ``{"outcome": …}`` (never raises for run errors)."""
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.recipes import load_recipe, shape_error  # noqa: PLC0415

    run = run or device_commands.run_command
    settings = cfg.browse.pulses
    pulse = await asyncio.to_thread(get_pulse, cfg.db_dsn, pulse_id)
    state = await asyncio.to_thread(_state, cfg.db_dsn, pulse["id"])
    started = _now()
    with _get_session(cfg.db_dsn) as db:
        upcoming = next_run(_get(db, pulse["id"]), started)
    await asyncio.to_thread(
        _save, cfg.db_dsn, pulse["id"], last_run_at=started, next_run_at=upcoming
    )

    try:
        view = await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_run",
            {
                "recipe": pulse["recipe"],
                "sha256": pulse["sha256"],
                "timeout_s": int(settings.run_timeout_s),
            },
            device=_device_for(cfg, pulse["device"]),
            timeout_s=float(settings.run_timeout_s) + 15,
            fresh_s=float(cfg.devices.presence_fresh_s),
        )
    except device_commands.CommandError as exc:
        view = {"status": "error", "result": {"code": "device_offline", "message": str(exc)}}

    result = view.get("result") or {}
    status = view.get("status")
    if status in ("expired", "delivered") or result.get("code") in (
        "device_offline",
        "browse_not_running",
    ):
        offline = int(state.get("offline") or 0) + 1
        await asyncio.to_thread(
            _save,
            cfg.db_dsn,
            pulse["id"],
            state={**state, "offline": offline, "last_error": result.get("message") or status},
        )
        if offline == int(settings.offline_alert_after):
            info_item(
                cfg,
                pulse,
                f"Pulse {pulse['name']} could not reach its browser",
                f"{offline} runs in a row: {result.get('message') or status}",
            )
        return {"outcome": "offline", "message": result.get("message") or status}

    error: Optional[str] = None
    recipe: Any = None
    code = result.get("code") or ""
    output = result.get("output")
    if status != "ok":
        error = result.get("message") or f"the browser answered {status}"
    else:
        recipe = await asyncio.to_thread(_load, cfg, pulse["recipe"], load_recipe)
        error = shape_error(
            output, recipe.id_field if recipe else "id", recipe.schema if recipe else None
        )
    if code == "recipe_changed":
        return await _recipe_changed(cfg, pulse, state, error or "")
    if error:
        return await _failed(cfg, pulse, state, error)

    id_field = recipe.id_field if recipe else "id"
    baseline = bool(state.get("baseline"))
    new, changed = diff(output, state, id_field)
    matches: list[tuple[dict[str, Any], str]] = []
    if baseline and (new or changed):
        try:
            matches = await asyncio.to_thread(
                find_matches,
                cfg,
                pulse["condition_kind"],
                pulse["condition"],
                new,
                changed,
                id_field,
                pulse["id"],
            )
        except Exception as exc:  # noqa: BLE001 — keep the state; try again next time
            logger.warning("pulse %s condition failed: %s", pulse["id"], exc)
            return {"outcome": "condition_failed", "message": str(exc)}
    alerted: list[str] = []
    if pulse["condition_kind"] in ("code", "llm"):
        matches, alerted = only_new_matches(output, state, id_field, new, changed, matches)
    fresh = next_state(output, state, id_field)
    fresh.update(offline=0, last_error=None)
    if pulse["condition_kind"] in ("code", "llm"):
        fresh["alerted"] = alerted
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], state=fresh, failures=0, repairs=0)
    if recipe is not None and not recipe.schema:
        # Recipes saved before schemas existed learn one from their first good run.
        await asyncio.to_thread(_learn_schema, cfg, recipe, output)
    if not matches:
        return {
            "outcome": "baseline" if not baseline else "quiet",
            "new": len(new),
            "changed": len(changed),
        }
    url = str(result.get("url") or "")
    item = await asyncio.to_thread(make_item, cfg, pulse, matches, url)
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], last_alert_at=_now())
    if pulse["interrupt"]:
        from pawn_server.core.notify import notify  # noqa: PLC0415

        await notify(cfg, kind="pulse", text=item["text"], link=url, item_id=item["id"])
    return {"outcome": "alert", "matches": len(matches), "item": item["short_id"]}


def _load(cfg: Any, slug: str, loader: Callable[..., Any]) -> Any:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

    try:
        return loader(cfg, vault_store_from_config(cfg), slug)
    except Exception:  # noqa: BLE001
        return None


def _learn_schema(cfg: Any, recipe: Any, output: Any) -> None:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser.recipes import infer_schema, save_recipe  # noqa: PLC0415

    schema = infer_schema(output)
    if not schema:
        return
    recipe.schema = schema
    try:
        save_recipe(cfg, vault_store_from_config(cfg), recipe)
    except Exception as exc:  # noqa: BLE001 — the check just stays off
        logger.info("pulse recipe %s: schema not saved: %s", recipe.slug, exc)


async def _recipe_changed(cfg: Any, pulse: dict, state: dict, message: str) -> dict[str, Any]:
    """The note was edited: hold the pulse until the new hash is approved."""
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser.recipes import load_recipe  # noqa: PLC0415

    recipe = await asyncio.to_thread(
        load_recipe, cfg, vault_store_from_config(cfg), pulse["recipe"]
    )
    updated = await asyncio.to_thread(
        _save,
        cfg.db_dsn,
        pulse["id"],
        status="paused",
        pending_sha256=recipe.sha256,
        paused_reason="the recipe note changed; approve the new version",
        state={**state, "last_error": message},
    )
    proposal_item(
        cfg,
        updated,
        f"Approve the edited recipe for pulse {pulse['name']}?",
        f"Recipe {pulse['recipe']} changed (new hash {recipe.sha256[:12]}).",
    )
    return {"outcome": "recipe_changed"}


async def _failed(cfg: Any, pulse: dict, state: dict, error: str) -> dict[str, Any]:
    failures = pulse["failures"] + 1
    state = {**state, "last_error": error[:1000], "offline": 0}
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], failures=failures, state=state)
    settings = cfg.browse.pulses
    if pulse["repairs"] < int(settings.max_repairs):
        try:
            return await repair_pulse(cfg, pulse["id"], error)
        except Exception as exc:  # noqa: BLE001
            logger.warning("pulse %s repair failed: %s", pulse["id"], exc)
            error = f"{error}; repair failed: {exc}"
    if failures >= int(settings.pause_after_failures):
        await asyncio.to_thread(set_status, cfg.db_dsn, pulse["id"], "paused", error[:500])
        info_item(
            cfg, pulse, f"Pulse {pulse['name']} is paused: its recipe stopped working", error[:500]
        )
        return {"outcome": "paused", "message": error}
    return {"outcome": "failed", "message": error}


# ── Repair ────────────────────────────────────────────────────────────────

_JS_BLOCK = re.compile(r"```(?:js|javascript)[^\n]*\n(.*?)\n```", re.S)


def repair_prompt(recipe: Any, error: str, outline: str) -> str:
    return "\n".join(
        [
            "A saved browser recipe stopped working. Write a new script for it.",
            "",
            f"Recipe: {recipe.name}",
            f"Start page: {recipe.start_url}",
            "What it does (the user's own steps):",
            recipe.steps or "(not described)",
            "",
            f"It must return JSON: a list of objects, each with a stable {recipe.id_field!r} "
            "field (or one object).",
            *(
                [
                    "It must fit this JSON Schema (same field names and types as before):",
                    json.dumps(recipe.schema, ensure_ascii=False),
                ]
                if recipe.schema
                else []
            ),
            "",
            f"Error from the last run: {error}",
            "",
            "Old script:",
            "```js",
            recipe.script,
            "```",
            "",
            "Outline of the start page now (refs are not usable in scripts; use CSS "
            "selectors, text or roles with page.$$eval / page.locator / page.evaluate):",
            outline[:15000],
            "",
            "Rules: the script is the body of an async function with `page` already on "
            "the start page. Use only `page` (no context, newPage, browse.*, fetch to other "
            "sites). Answer with one ```js block and nothing else.",
        ]
    )


async def repair_pulse(
    cfg: Any, pulse_id: str, error: str, *, run: Optional[RunCommand] = None
) -> dict[str, Any]:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.background_llm import complete_text  # noqa: PLC0415
    from pawn_server.core.browser.recipes import (  # noqa: PLC0415
        RecipeError,
        check_script,
        load_recipe,
        save_recipe,
        shape_error,
    )

    run = run or device_commands.run_command
    pulse = await asyncio.to_thread(get_pulse, cfg.db_dsn, pulse_id)
    store = vault_store_from_config(cfg)
    recipe = await asyncio.to_thread(load_recipe, cfg, store, pulse["recipe"])
    device = _device_for(cfg, pulse["device"])
    timeout = float(cfg.browse.command_timeout_s)
    await asyncio.to_thread(_save, cfg.db_dsn, pulse["id"], repairs=pulse["repairs"] + 1)

    outline_view = await asyncio.to_thread(
        run,
        cfg.db_dsn,
        "browse_read",
        {"op": "open", "url": recipe.start_url, "text": False},
        device=device,
        timeout_s=timeout,
    )
    tab = (outline_view.get("result") or {}).get("tab")
    outline = ""
    if outline_view.get("status") == "ok" and tab:
        snap = await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_read",
            {"op": "snapshot", "tab": tab, "max_chars": 15000},
            device=device,
            timeout_s=timeout,
        )
        outline = str((snap.get("result") or {}).get("text") or "")
        await asyncio.to_thread(
            run,
            cfg.db_dsn,
            "browse_read",
            {"op": "close", "tab": tab},
            device=device,
            timeout_s=timeout,
        )
    raw = await asyncio.to_thread(
        complete_text,
        cfg,
        [{"role": "user", "content": repair_prompt(recipe, error, outline)}],
        session=f"pulse-repair-{pulse['id']}",
    )
    match = _JS_BLOCK.search(raw or "")
    if not match:
        raise PulseError("the model did not return a script")
    new_script = match.group(1).strip()
    try:
        check_script(new_script)
    except RecipeError as exc:
        raise PulseError(f"the repaired script is not allowed: {exc}") from exc
    recipe.script = new_script
    recipe.extra["repaired"] = _now().strftime("%Y-%m-%dT%H:%M:%SZ")
    await asyncio.to_thread(save_recipe, cfg, store, recipe)
    view = await asyncio.to_thread(
        run,
        cfg.db_dsn,
        "browse_run",
        {
            "recipe": recipe.slug,
            "sha256": recipe.sha256,
            "dry_run": True,
            "timeout_s": int(cfg.browse.pulses.run_timeout_s),
        },
        device=device,
        timeout_s=float(cfg.browse.pulses.run_timeout_s) + 15,
    )
    result = view.get("result") or {}
    problem = (
        shape_error(result.get("output"), recipe.id_field, recipe.schema)
        if view.get("status") == "ok"
        else (result.get("message") or "dry run failed")
    )
    if problem:
        raise PulseError(f"the repaired script does not work either: {problem}")
    if recipe.read_only:
        # Same origins, read-only tab: the repair cannot do anything the
        # approved recipe could not, so it runs without a new approval.
        updated = await asyncio.to_thread(
            _save, cfg.db_dsn, pulse["id"], sha256=recipe.sha256, pending_sha256=None, failures=0
        )
        info_item(
            cfg,
            updated,
            f"Pawn repaired the recipe for pulse {pulse['name']}",
            f"Last error: {error[:300]}. The new script returned valid data.",
        )
        return {"outcome": "repaired"}
    updated = await asyncio.to_thread(
        _save,
        cfg.db_dsn,
        pulse["id"],
        status="paused",
        pending_sha256=recipe.sha256,
        paused_reason="repaired script waits for approval",
    )
    proposal_item(
        cfg,
        updated,
        f"Approve the repaired recipe for pulse {pulse['name']}?",
        f"Last error: {error[:300]}. The recipe can act on pages, so it needs you.",
    )
    return {"outcome": "repair_pending"}


# ── Loop ──────────────────────────────────────────────────────────────────


async def run_pulse_tick(cfg: Any) -> int:
    fired = 0
    for pulse_id in await asyncio.to_thread(due_pulses, cfg.db_dsn):
        try:
            outcome = await fire_pulse(cfg, pulse_id)
            logger.info("pulse %s: %s", pulse_id, outcome)
        except Exception:  # noqa: BLE001 — one broken pulse must not stop the others
            logger.exception("pulse %s failed", pulse_id)
        fired += 1
    return fired


async def start_pulse_loop(cfg: Any) -> None:
    """Fire due pulses every ``browse.pulses.poll_s`` seconds, forever."""
    poll = max(5.0, float(cfg.browse.pulses.poll_s))
    while True:
        try:
            await run_pulse_tick(cfg)
        except Exception:  # noqa: BLE001
            logger.exception("pulse tick failed")
        await asyncio.sleep(poll)
