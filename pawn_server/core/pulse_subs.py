"""Pulse subscriptions: who else gets a pulse's news (docs/BROWSE.md#feeds).

The chat that proposed a pulse always gets its alert cards (no row needed).
A subscription adds a *target* — another chat or a board — with a *mode*:

- ``alert``: every alert is delivered as it happens.
- ``digest``: unread entries are batched and delivered on a cron.

With ``react`` the target also *consumes* the news: a chat runs one agent turn
about the entries (reads the links when useful, says what matters); a board
runs one board-chat turn that may only propose ghosts (strings from the wire
cards to its subjects), which the user accepts or burns as usual. Reactions
are rate-limited per subscription (``browse.pulses.react_min_interval_s``).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from sqlalchemy import func, select

from pawn_agent.utils.db import BrowsePulse, BrowsePulseSubscription, _get_session

logger = logging.getLogger(__name__)

TARGET_KINDS = ("chat", "board")
MODES = ("alert", "digest")
DIGEST_MAX = 30
#: Background reaction tasks (kept so they are not garbage-collected).
_TASKS: set[asyncio.Task] = set()

Turn = Callable[..., Awaitable[Any]]


class SubscriptionError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def subscription_view(row: BrowsePulseSubscription) -> dict[str, Any]:
    return {
        "id": row.id,
        "pulse_id": row.pulse_id,
        "target_kind": row.target_kind,
        "target_ref": row.target_ref,
        "mode": row.mode,
        "cron_expression": row.cron_expression,
        "react": bool(row.react),
        "last_delivered_at": _iso(row.last_delivered_at),
        "next_digest_at": _iso(row.next_digest_at),
        "created_at": _iso(row.created_at),
    }


def _next_digest(cron: str, tz: str, after: Optional[datetime] = None) -> datetime:
    from pawn_agent.core.scheduler import calculate_next_run_at  # noqa: PLC0415

    when = calculate_next_run_at(
        schedule_kind="cron",
        timezone_name=tz or "UTC",
        after=(after or _now()).replace(tzinfo=timezone.utc),
        interval_seconds=None,
        cron_expression=cron,
    )
    assert when is not None
    return when.astimezone(timezone.utc).replace(tzinfo=None)


def _resolve_chat(dsn: str, ref: str) -> str:
    """A portal chat id or a conversation key → the conversation key."""
    ref = (ref or "").strip()
    if not ref:
        raise SubscriptionError("a chat subscription needs the chat")
    if ":" in ref:
        return ref
    try:
        from pawn_server.core.portal_models import PortalChat  # noqa: PLC0415

        with _get_session(dsn) as db:
            chat = db.get(PortalChat, ref)
            if chat is not None:
                return str(chat.conversation_key)
    except Exception:  # noqa: BLE001 — no portal tables
        pass
    raise SubscriptionError(f"no chat {ref!r}")


def subscribe(
    dsn: str,
    pulse_id: str,
    target_kind: str,
    target_ref: str,
    *,
    mode: str = "alert",
    cron: Optional[str] = None,
    react: bool = False,
    timezone_name: str = "UTC",
) -> dict[str, Any]:
    """Add (or change) a subscription; one per pulse and target."""
    if target_kind not in TARGET_KINDS:
        raise SubscriptionError("target must be chat or board")
    if mode not in MODES:
        raise SubscriptionError("mode must be alert or digest")
    if mode == "digest" and not (cron or "").strip():
        cron = "0 8 * * *"
    if target_kind == "chat":
        target_ref = _resolve_chat(dsn, target_ref)
    else:
        from pawn_server.core import boards  # noqa: PLC0415

        target_ref = (target_ref or "").strip()
        if not target_ref or not boards.exists(dsn, target_ref):
            raise SubscriptionError(f"no board {target_ref!r}")
    with _get_session(dsn) as db:
        pulse = db.get(BrowsePulse, pulse_id)
        if pulse is None:
            matches = db.scalars(
                select(BrowsePulse).where(BrowsePulse.id.like(f"{pulse_id}%"))
            ).all()
            if len(matches) != 1:
                raise SubscriptionError(f"no pulse {pulse_id!r}")
            pulse = matches[0]
        row = db.scalar(
            select(BrowsePulseSubscription).where(
                BrowsePulseSubscription.pulse_id == pulse.id,
                BrowsePulseSubscription.target_kind == target_kind,
                BrowsePulseSubscription.target_ref == target_ref,
            )
        )
        if row is None:
            row = BrowsePulseSubscription(
                id=uuid.uuid4().hex[:12],
                pulse_id=pulse.id,
                target_kind=target_kind,
                target_ref=target_ref,
                created_at=_now(),
            )
            db.add(row)
        if row.mode and row.mode != mode:
            row.last_delivered_at = None  # a new mode starts from what is unread now
        row.mode = mode
        row.react = bool(react)
        row.cron_expression = ((cron or "").strip() or None) if mode == "digest" else None
        if mode == "digest":
            try:
                row.next_digest_at = _next_digest(row.cron_expression or "", timezone_name)
            except Exception as exc:  # noqa: BLE001 — croniter's errors vary
                raise SubscriptionError(f"bad digest cron: {exc}") from exc
        else:
            row.next_digest_at = None
        db.flush()
        return subscription_view(row)


def unsubscribe(dsn: str, sub_id: str) -> dict[str, Any]:
    with _get_session(dsn) as db:
        row = db.get(BrowsePulseSubscription, sub_id)
        if row is None:
            raise SubscriptionError(f"no subscription {sub_id!r}")
        view = subscription_view(row)
        db.delete(row)
        return view


def list_subscriptions(
    dsn: str,
    *,
    pulse_id: Optional[str] = None,
    target_kind: Optional[str] = None,
    target_ref: Optional[str] = None,
) -> list[dict[str, Any]]:
    try:
        with _get_session(dsn) as db:
            query = select(BrowsePulseSubscription)
            if pulse_id:
                query = query.where(BrowsePulseSubscription.pulse_id == pulse_id)
            if target_kind:
                query = query.where(BrowsePulseSubscription.target_kind == target_kind)
            if target_ref:
                query = query.where(BrowsePulseSubscription.target_ref == target_ref)
            rows = db.scalars(query.order_by(BrowsePulseSubscription.created_at)).all()
            return [subscription_view(r) for r in rows]
    except Exception:  # noqa: BLE001 — no subscription table yet
        return []


def forget(dsn: str, pulse_id: str) -> None:
    try:
        with _get_session(dsn) as db:
            for row in db.scalars(
                select(BrowsePulseSubscription).where(BrowsePulseSubscription.pulse_id == pulse_id)
            ).all():
                db.delete(row)
    except Exception:  # noqa: BLE001
        pass


def board_pulses(dsn: str, board: str) -> list[str]:
    """Pulse ids a board subscribes to."""
    return [s["pulse_id"] for s in list_subscriptions(dsn, target_kind="board", target_ref=board)]


def chat_count(dsn: str, conversation: str) -> int:
    """Live pulses a chat subscribes to (for the chat's pulse dock)."""
    try:
        with _get_session(dsn) as db:
            return int(
                db.scalar(
                    select(func.count())
                    .select_from(BrowsePulseSubscription)
                    .join(BrowsePulse, BrowsePulse.id == BrowsePulseSubscription.pulse_id)
                    .where(
                        BrowsePulseSubscription.target_kind == "chat",
                        BrowsePulseSubscription.target_ref == conversation,
                        BrowsePulse.status != "rejected",
                    )
                )
                or 0
            )
    except Exception:  # noqa: BLE001
        return 0


# ── Delivery ──────────────────────────────────────────────────────────────


def _post(
    dsn: str,
    conversation: str,
    content: str,
    context: dict[str, Any],
    *,
    model: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Optional[str]:
    """Append an assistant message to the portal chat for *conversation* (with the model and
    run of the agent turn that wrote it, when there was one)."""
    try:
        from pawn_server.core.portal_models import PortalChat, PortalMessage  # noqa: PLC0415

        with _get_session(dsn) as db:
            chat = db.scalar(select(PortalChat).where(PortalChat.conversation_key == conversation))
            if chat is None:
                return None
            last = db.scalar(
                select(func.max(PortalMessage.seq)).where(PortalMessage.chat_id == chat.id)
            )
            now = _now()
            msg = PortalMessage(
                id=uuid.uuid4().hex,
                chat_id=chat.id,
                seq=(last + 1) if last is not None else 0,
                role="assistant",
                content=content,
                context=context,
                model=model,
                run_id=run_id,
                created_at=now,
            )
            db.add(msg)
            chat.last_message_at = now
            chat.updated_at = now
            db.flush()
            return msg.id
    except Exception as exc:  # noqa: BLE001
        logger.info("pulse message for %s not posted: %s", conversation, exc)
        return None


def _board_conversation(dsn: str, board: str) -> Optional[str]:
    try:
        from pawn_server.core import boards  # noqa: PLC0415

        return str(boards.ensure_chat(dsn, board)["conversation_key"])
    except Exception as exc:  # noqa: BLE001
        logger.info("board %s has no chat: %s", board, exc)
        return None


def _lines(entries: list[dict[str, Any]], display: Optional[dict[str, Any]]) -> list[str]:
    from pawn_server.core.pulse_feed import entry_line  # noqa: PLC0415

    return [f"- {entry_line(e, display)}" for e in entries if isinstance(e, dict)]


def react_prompt(pulse: dict[str, Any], entries: list[dict[str, Any]], *, board: str = "") -> str:
    head = (
        f"Pulse {pulse['name']} (`{pulse['id']}`) brought {len(entries)} "
        f"{'entry' if len(entries) == 1 else 'entries'}:"
    )
    body = "\n".join(_lines(entries[:DIGEST_MAX], pulse.get("display")))
    if board:
        ask = (
            "This board watches that pulse. Read what matters (browser_read on a link when "
            "the title is not enough; pulse_feed for more), then propose only what really "
            "connects to this board: board_propose strings or cards from these entries to "
            "the board's subjects and items. Say in two or three lines what you proposed and "
            "why; if nothing connects, say so in one line."
        )
    else:
        ask = (
            "Read what matters (browser_read on a link when the title is not enough; "
            f"pulse_feed --pulse {pulse['id']} for more), then tell me briefly which of these "
            "are worth my time and why, in light of what you know about me and this chat. "
            "Skip the rest in one line. Mark what you covered with pulse_mark --read."
        )
    return f"{head}\n{body}\n\n{ask}"


def _turn_meta(result: Any) -> dict[str, Any]:
    """``model`` / ``run_id`` of an agent turn result for :func:`_post` (stubs may lack them)."""
    return {"model": getattr(result, "model", None), "run_id": getattr(result, "run_id", None)}


async def _default_turn(cfg: Any, **kwargs: Any) -> Any:
    from pawn_agent.core.agent_runner import run_agent_turn  # noqa: PLC0415
    from pawn_agent.core.sallm_registry import SallmSessionRegistry  # noqa: PLC0415

    return await run_agent_turn(cfg=cfg, registry=SallmSessionRegistry(), **kwargs)


async def react_chat(
    cfg: Any,
    pulse: dict[str, Any],
    conversation: str,
    entries: list[dict[str, Any]],
    *,
    turn: Optional[Turn] = None,
) -> Optional[str]:
    """One agent turn in *conversation* about *entries*; its answer lands in the chat."""
    result = await (turn or _default_turn)(
        cfg,
        prompt=react_prompt(pulse, entries),
        session_id=conversation,
        source="pulse",
        command="pulse_react",
    )
    return await asyncio.to_thread(
        _post,
        cfg.db_dsn,
        conversation,
        result.response,
        {"pulse_react": {"id": pulse["id"], "name": pulse["name"], "entries": len(entries)}},
        **_turn_meta(result),
    )


async def react_board(
    cfg: Any,
    pulse: dict[str, Any],
    board: str,
    entries: list[dict[str, Any]],
    *,
    turn: Optional[Turn] = None,
) -> Optional[str]:
    """One board-chat turn (BoardProfile: it may only propose) about *entries*."""
    from pawn_agent.core.board_profile import BoardProfile  # noqa: PLC0415
    from pawn_server.core import boards  # noqa: PLC0415

    conversation = await asyncio.to_thread(_board_conversation, cfg.db_dsn, board)
    if not conversation:
        return None
    try:
        snap = await asyncio.to_thread(boards.snapshot, cfg, board, [])
    except Exception as exc:  # noqa: BLE001 — the turn still runs without it
        logger.warning("board snapshot failed for %s: %s", board, exc)
        snap = ""
    prompt = react_prompt(pulse, entries, board=board)
    if snap:
        prompt = f"## Board\n{snap}\n\n{prompt}"
    result = await (turn or _default_turn)(
        cfg,
        prompt=prompt,
        session_id=conversation,
        source="pulse",
        command="pulse_react",
        voice=BoardProfile(board),
    )
    proposals: list[str] = []
    try:
        proposals = [p["id"] for p in boards.proposals_for_run(cfg.db_dsn, result.run_id)]
    except Exception:  # noqa: BLE001
        pass
    context: dict[str, Any] = {"pulse_react": {"id": pulse["id"], "name": pulse["name"]}}
    if proposals:
        context["board_proposals"] = proposals
    return await asyncio.to_thread(
        _post, cfg.db_dsn, conversation, result.response, context, **_turn_meta(result)
    )


def _spawn(coro: Awaitable[Any], what: str) -> None:
    async def run() -> None:
        try:
            await coro
        except Exception as exc:  # noqa: BLE001 — a reaction never breaks the pulse
            logger.warning("pulse reaction (%s) failed: %s", what, exc)

    task = asyncio.ensure_future(run())
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


def _may_react(cfg: Any, sub: dict[str, Any], now: datetime) -> bool:
    if not sub["react"]:
        return False
    gap = float(
        getattr(getattr(getattr(cfg, "browse", None), "pulses", None), "react_min_interval_s", 1800)
        or 0
    )
    last = sub.get("last_delivered_at")
    return not last or (now - datetime.fromisoformat(last)).total_seconds() >= gap


def _touch(dsn: str, sub_id: str, **fields: Any) -> None:
    with _get_session(dsn) as db:
        row = db.get(BrowsePulseSubscription, sub_id)
        if row is not None:
            for key, value in fields.items():
                setattr(row, key, value)


def _card(pulse: dict[str, Any], kind: str, text: str, item_id: Optional[str]) -> dict[str, Any]:
    return {"pulse": {"id": pulse["id"], "name": pulse["name"], "kind": kind, "item_id": item_id}}


async def deliver_alert(
    cfg: Any,
    pulse: dict[str, Any],
    entries: list[dict[str, Any]],
    *,
    event: Optional[dict[str, Any]] = None,
    item_id: Optional[str] = None,
    turn: Optional[Turn] = None,
    wait: bool = False,
) -> list[dict[str, Any]]:
    """Hand an alert to every ``alert`` subscriber. Returns what was done.

    Reactions run in the background unless *wait* (tests, CLI).
    """
    subs = [
        s
        for s in await asyncio.to_thread(list_subscriptions, cfg.db_dsn, pulse_id=pulse["id"])
        if s["mode"] == "alert"
    ]
    now = _now()
    done: list[dict[str, Any]] = []
    pending: list[Awaitable[Any]] = []
    text = (event or {}).get("text") or f"{len(entries)} entries"
    for sub in subs:
        react = _may_react(cfg, sub, now)
        if sub["target_kind"] == "chat":
            conversation = sub["target_ref"]
            if conversation != pulse.get("origin_conversation"):
                context = _card(pulse, "alert", text, item_id)
                context["pulse"]["event_id"] = (event or {}).get("id")
                await asyncio.to_thread(
                    _post,
                    cfg.db_dsn,
                    conversation,
                    f"**Pulse {pulse['name']}** · alert: {text}",
                    context,
                )
            if react:
                pending.append(react_chat(cfg, pulse, conversation, entries, turn=turn))
        else:
            board = sub["target_ref"]
            conversation = await asyncio.to_thread(_board_conversation, cfg.db_dsn, board)
            if conversation:
                context = _card(pulse, "alert", text, item_id)
                context["pulse"]["event_id"] = (event or {}).get("id")
                await asyncio.to_thread(
                    _post,
                    cfg.db_dsn,
                    conversation,
                    f"**Pulse {pulse['name']}** · alert: {text}",
                    context,
                )
            if react:
                pending.append(react_board(cfg, pulse, board, entries, turn=turn))
        await asyncio.to_thread(_touch, cfg.db_dsn, sub["id"], last_delivered_at=now)
        done.append({"subscription": sub["id"], "target": sub["target_ref"], "react": react})
    if wait:
        for coro in pending:
            try:
                await coro
            except Exception as exc:  # noqa: BLE001
                logger.warning("pulse reaction failed: %s", exc)
    else:
        for coro in pending:
            _spawn(coro, pulse["id"])
    return done


async def run_digests(
    cfg: Any, *, now: Optional[datetime] = None, turn: Optional[Turn] = None, wait: bool = False
) -> int:
    """Deliver due digests (unread entries since the last one). Returns how many went out."""
    from pawn_server.core import pulse_feed, pulses  # noqa: PLC0415

    now = now or _now()
    try:
        with _get_session(cfg.db_dsn) as db:
            due = [
                subscription_view(r)
                for r in db.scalars(
                    select(BrowsePulseSubscription).where(
                        BrowsePulseSubscription.mode == "digest",
                        BrowsePulseSubscription.next_digest_at.is_not(None),
                        BrowsePulseSubscription.next_digest_at <= now,
                    )
                ).all()
            ]
    except Exception:  # noqa: BLE001 — no subscription table
        return 0
    tz = getattr(getattr(cfg, "agent_scheduler", None), "default_timezone", "UTC") or "UTC"
    sent = 0
    for sub in due:
        try:
            pulse = pulses.get_pulse(cfg.db_dsn, sub["pulse_id"])
        except pulses.PulseError:
            unsubscribe(cfg.db_dsn, sub["id"])
            continue
        since = (
            datetime.fromisoformat(sub["last_delivered_at"]) if sub["last_delivered_at"] else None
        )
        found = pulse_feed.list_entries(cfg.db_dsn, pulse["id"], status="unread", since=since)
        entries = [e["data"] for e in found["entries"][:DIGEST_MAX]]
        nxt = _next_digest(sub["cron_expression"] or "0 8 * * *", tz, now)
        if not entries:
            _touch(cfg.db_dsn, sub["id"], next_digest_at=nxt)
            continue
        lines = "\n".join(_lines(entries, pulse.get("display")))
        more = found["total"] - len(entries)
        text = f"**Pulse {pulse['name']}** · digest: {found['total']} unread\n\n{lines}"
        if more > 0:
            text += f"\n- … {more} more in the feed"
        context = {
            "pulse_digest": {"id": pulse["id"], "name": pulse["name"], "count": found["total"]}
        }
        if sub["target_kind"] == "chat":
            conversation: Optional[str] = sub["target_ref"]
        else:
            conversation = _board_conversation(cfg.db_dsn, sub["target_ref"])
        if conversation:
            _post(cfg.db_dsn, conversation, text, context)
        if sub["react"]:
            coro = (
                react_chat(cfg, pulse, sub["target_ref"], entries, turn=turn)
                if sub["target_kind"] == "chat"
                else react_board(cfg, pulse, sub["target_ref"], entries, turn=turn)
            )
            if wait:
                await coro
            else:
                _spawn(coro, pulse["id"])
        _touch(cfg.db_dsn, sub["id"], last_delivered_at=now, next_digest_at=nxt)
        sent += 1
    return sent


def describe(sub: dict[str, Any]) -> str:
    target = f"{sub['target_kind']} {sub['target_ref']}"
    mode = "every alert" if sub["mode"] == "alert" else f"digest ({sub['cron_expression']})"
    return (
        f"{target}: {mode}"
        + (", Pawn reacts" if sub["react"] else "")
        + (f" · last {sub['last_delivered_at'][:16]}" if sub.get("last_delivered_at") else "")
    )
