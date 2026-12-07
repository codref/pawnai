"""End-to-end coworker pass for one transcript session or vault note."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.coworker.extract import (
    ANNOTATIONS_HEADING,
    TRANSCRIPT_HEADING,
    extract_items,
)
from pawn_agent.core.coworker.notes import render_item_note, render_today
from pawn_agent.core.coworker.policy import PolicyContext, apply_policy, fingerprint
from pawn_agent.core.coworker.score import score_items
from pawn_agent.utils.config import AgentConfig
from pawn_agent.utils.db import create_agent_run, update_agent_run
from pawn_core.goals import Goals, load_goals_text, slugify

logger = logging.getLogger(__name__)


class _NoNote(Exception):
    """Internal: skip the item note (``coworker.item_notes: none``)."""


def _model_name(cfg: AgentConfig) -> str:
    return getattr(cfg, "chat_model_id", None) or "coworker"


def _audit(cfg: AgentConfig, command: str, prompt: str, session_id: str) -> str:
    run_id = create_agent_run(
        cfg.db_dsn,
        source="coworker",
        command=command,
        prompt=prompt[:4000],
        session_id=session_id,
        model=_model_name(cfg),
    )
    update_agent_run(cfg.db_dsn, run_id, "running")
    return run_id


def _finish(cfg: AgentConfig, run_id: str, response: str) -> None:
    update_agent_run(cfg.db_dsn, run_id, "completed", response=response[:4000])


def _fail(cfg: AgentConfig, run_id: str, exc: BaseException) -> None:
    update_agent_run(cfg.db_dsn, run_id, "failed", error=str(exc)[:2000])


def _read_goals(cfg: AgentConfig, store: Any) -> Goals:
    try:
        text = store.read(cfg.coworker.goals_path)
    except Exception:
        text = None
    return load_goals_text(text)


def _vault_note_key(cfg: AgentConfig, session_id: str) -> str:
    try:
        from pawn_core.vault_db import get_vault_note  # noqa: PLC0415

        row = get_vault_note(cfg.db_dsn, session_id)
    except Exception:
        return ""
    if row is None or not getattr(row, "key", None):
        return ""
    return str(row.key)


def _source_link(cfg: AgentConfig, session_id: str) -> str:
    key = _vault_note_key(cfg, session_id)
    return f"[[{key}]]" if key else ""


def _session_annotations(cfg: AgentConfig, session_id: str, store: Any) -> str:
    """User-written ## Annotations from the vault transcript, or empty."""
    key = _vault_note_key(cfg, session_id)
    if not key or store is None:
        return ""
    try:
        md = store.read(key)
    except Exception:
        return ""
    try:
        from pawn_diarize.core.vault_transcript import user_annotations  # noqa: PLC0415

        return user_annotations(md or "")
    except Exception as exc:
        logger.debug("session annotations unavailable for %s: %s", session_id, exc)
        return ""


def _source_with_annotations(transcript: str, annotations: str) -> str:
    ann = (annotations or "").strip()
    if not ann:
        return transcript
    return f"{ANNOTATIONS_HEADING}\n{ann}\n\n{TRANSCRIPT_HEADING}\n{transcript}"


def _source_time(cfg: AgentConfig, source_kind: str, source_ref: str) -> Optional[datetime]:
    """When a session happened: its first transcript segment (naive UTC)."""
    if source_kind != "session":
        return None
    try:
        from sqlalchemy import func, select  # noqa: PLC0415

        from pawn_core.database import TranscriptionSegment, _get_session  # noqa: PLC0415

        with _get_session(cfg.db_dsn) as db:
            first = db.scalar(
                select(func.min(TranscriptionSegment.created_at)).where(
                    TranscriptionSegment.session_id == source_ref
                )
            )
    except Exception as exc:
        logger.debug("session time unavailable for %s: %s", source_ref, exc)
        return None
    if first is None:
        return None
    if first.tzinfo is not None:
        first = first.astimezone(timezone.utc).replace(tzinfo=None)
    return first


async def _extract(
    cfg: AgentConfig,
    *,
    source_kind: str,
    source_ref: str,
    source_text: str,
    store: Any = None,
) -> tuple[list[dict[str, Any]], str]:
    """Item dicts plus an audit summary.

    With ``emergence.enabled`` the observation layer runs (triage, one prompt
    per type, quote verification, stored observations) and actionable
    observations become items. Otherwise the single-prompt extractor runs.
    """
    if getattr(getattr(cfg, "emergence", None), "enabled", False):
        from pawn_agent.core.emergence.pipeline import (  # noqa: PLC0415
            observe_source,
            project_items,
        )

        result = await observe_source(
            cfg,
            source_kind=source_kind,
            source_ref=source_ref,
            source_text=source_text,
            occurred_at=_source_time(cfg, source_kind, source_ref),
        )
        items = _rank_filter(cfg, project_items(result.observations), result.stats)
        from pawn_agent.core.emergence.route import after_observe  # noqa: PLC0415

        result.stats["subjects"] = await after_observe(cfg, result, store=store)
        stats = result.stats
        summary = (
            f"{len(items)} items from {stats.get('live', 0)} observations "
            f"({stats.get('rejected', 0)} rejected, {stats.get('windows', 0)} windows, "
            f"{stats.get('triage_calls', 0) + stats.get('typed_calls', 0)} calls)"
        )
        return items, summary
    items = await extract_items(cfg, source_text)
    return items, f"{len(items)} items"


def _rank_filter(
    cfg: AgentConfig, items: list[dict[str, Any]], stats: dict[str, Any]
) -> list[dict[str, Any]]:
    """Drop items the ranker scores under ``emergence.ranker_min_score``.

    Only once the ranker is trained with cross-validated AUC at least
    ``emergence.ranker_min_auc``; the observations stay stored either way.
    """
    emergence = getattr(cfg, "emergence", None)
    min_score = float(getattr(emergence, "ranker_min_score", 0.0) or 0.0)
    ranker = stats.get("ranker") or {}
    if min_score <= 0 or ranker.get("status") != "trained":
        return items
    if float(ranker.get("auc") or 0.0) < float(getattr(emergence, "ranker_min_auc", 0.7)):
        return items
    kept = [i for i in items if i.get("rank_score") is None or i["rank_score"] >= min_score]
    stats["ranker_filtered"] = len(items) - len(kept)
    return kept


def _item_payload(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Where in the source the item came from (window, time, quote match)."""
    payload: dict[str, Any] = {}
    if item.get("start_sec") is not None:
        payload["start_sec"] = round(float(item["start_sec"]), 2)
    if item.get("window") is not None:
        payload["window"] = int(item["window"])
    if item.get("quote_score") is not None:
        payload["quote_score"] = float(item["quote_score"])
    if item.get("rank_score") is not None:
        payload["rank_score"] = float(item["rank_score"])
    if item.get("importance_score") is not None:
        payload["importance_score"] = float(item["importance_score"])
    if item.get("observation_id"):
        payload["observation_id"] = str(item["observation_id"])
        payload["observation_type"] = str(item.get("observation_type") or "")
        if item.get("merged_observation_ids"):
            payload["merged_observation_ids"] = list(item["merged_observation_ids"])
    return payload or None


def _local_now(goals: Goals, cfg: AgentConfig) -> datetime:
    name = goals.timezone or cfg.coworker.timezone or "UTC"
    try:
        return datetime.now(ZoneInfo(name))
    except Exception:
        return datetime.now(timezone.utc)


def _start_of_local_day(moment: datetime) -> datetime:
    start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.astimezone(timezone.utc)


async def process_source(
    cfg: AgentConfig,
    *,
    source_kind: str,
    source_ref: str,
    source_text: str,
    store: Any = None,
    source_link: str = "",
) -> dict[str, Any]:
    """Extract, score, file, and maybe notify for one source."""
    from pawn_agent.core.coworker.mute import is_muted  # noqa: PLC0415

    try:
        muted = is_muted(cfg.db_dsn, source_kind, source_ref)
    except Exception as exc:  # table missing before migration 0036
        logger.debug("source mute check skipped: %s", exc)
        muted = False
    if muted:
        logger.info("coworker: %s %s is muted, extraction skipped", source_kind, source_ref)
        return {"source_ref": source_ref, "items": 0, "interrupts": 0, "muted": True}
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    goals = _read_goals(cfg, store)
    extract_run = _audit(cfg, "extract", source_text[:500], source_ref)
    try:
        extracted, summary = await _extract(
            cfg,
            source_kind=source_kind,
            source_ref=source_ref,
            source_text=source_text,
            store=store,
        )
        _finish(cfg, extract_run, summary)
    except Exception as exc:
        _fail(cfg, extract_run, exc)
        raise

    score_run = _audit(cfg, "score", source_ref, source_ref)
    try:
        scored = await score_items(cfg, extracted, goals.active if goals.valid else [])
        _finish(cfg, score_run, f"{len(scored)} scored")
    except Exception as exc:
        _fail(cfg, score_run, exc)
        raise

    now_local = _local_now(goals, cfg)
    triaged = itemdb.triaged_fingerprints(cfg.db_dsn, source_kind, source_ref)
    suppressed = itemdb.suppressed_fingerprints(cfg.db_dsn)
    notified_today = itemdb.count_notified_since(cfg.db_dsn, _start_of_local_day(now_local))
    itemdb.delete_new_for_source(cfg.db_dsn, source_kind, source_ref)

    saved: list[dict[str, Any]] = []
    interrupts = 0
    from pawn_agent.core.coworker import admission  # noqa: PLC0415
    from pawn_agent.core.coworker.admission import ACTION_LANES, route  # noqa: PLC0415

    try:
        not_mine = admission.not_mine_owners(cfg)
    except Exception as exc:  # noqa: BLE001
        logger.debug("not-mine owners skipped: %s", exc)
        not_mine = {}

    for item in scored:
        thread = item.get("thread") or ""
        fp = fingerprint(item.get("text") or "", thread)
        if fp in triaged:
            continue
        lane = route(
            {
                "kind": item.get("kind") or "open_question",
                "source_kind": source_kind,
                "owner": item.get("owner"),
                "text": item.get("text"),
                "quote": item.get("quote"),
                "context": item.get("context"),
                "thread": thread,
            },
            cfg,
        )
        lane = admission.learned_lane(
            cfg,
            {
                "owner": item.get("owner"),
                "text": item.get("text"),
                "quote": item.get("quote"),
                "context": item.get("context"),
            },
            lane,
            not_mine,
        )
        decision = apply_policy(
            text=item.get("text") or "",
            thread=thread,
            # Only what the user can act on may interrupt (admission lanes).
            interrupt=bool(item.get("interrupt"))
            and goals.valid
            and bool(goals.active)
            and lane in ACTION_LANES,
            fingerprint_value=fp,
            ctx=PolicyContext(
                now=now_local,
                timezone_name=goals.timezone or cfg.coworker.timezone,
                quiet_hours=goals.quiet_hours,
                max_per_day=goals.max_per_day,
                notified_today=notified_today + interrupts,
                ignore=goals.ignore,
                seen_fingerprints=set(),
                suppressed_fingerprints=suppressed,
            ),
        )
        interrupt = decision.interrupt
        if interrupt:
            interrupts += 1
        recurrence = 0
        related: list[str] = []
        hits: list[dict[str, Any]] = []
        try:
            from pawn_agent.core.coworker.link import related_lines  # noqa: PLC0415

            related, recurrence = related_lines(
                cfg,
                item.get("text") or "",
                source_ref,
                quote=item.get("quote") or "",
                hits_out=hits,
            )
        except Exception as exc:
            logger.debug("coworker link skipped: %s", exc)
        payload = _item_payload(item) or {}
        resurfaced: Optional[dict[str, Any]] = None
        try:
            resurfaced = admission.find_resurfaced(cfg, fp, hits)
        except Exception as exc:  # noqa: BLE001
            logger.debug("resurface check skipped: %s", exc)
        if resurfaced is not None:
            payload["mentions"] = admission.mentions(resurfaced) + 1
            payload["resurfaced_from"] = resurfaced["id"]
        fields_for_budget = {
            "kind": item.get("kind") or "open_question",
            "source_kind": source_kind,
            "interrupt": interrupt,
            "recurrence": recurrence,
            "payload": payload,
        }
        displaced: Optional[str] = None
        try:
            lane, displaced = admission.admit(cfg, fields_for_budget, lane)
        except Exception as exc:  # noqa: BLE001 — never lose an item over the budget
            logger.warning("inbox budget skipped: %s", exc)
        if lane == admission.FOLD:
            payload["over_budget"] = True
        row = itemdb.insert_item(
            cfg.db_dsn,
            source_kind=source_kind,
            source_ref=source_ref,
            kind=item.get("kind") or "open_question",
            text=item.get("text") or "",
            owner=item.get("owner") or None,
            due=item.get("due") or None,
            quote=item.get("quote") or None,
            context=item.get("context") or None,
            thread=thread or None,
            interrupt=interrupt,
            movement=bool(item.get("movement")),
            reason=item.get("reason") or decision.reason,
            fingerprint=fp,
            lane=lane,
            expires_at=admission.expiry_for(
                cfg,
                {"kind": item.get("kind"), "due": item.get("due"), "source_kind": source_kind},
                lane,
            ),
            recurrence=recurrence,
            status="new",
            payload=payload or None,
        )
        if resurfaced is not None:
            try:
                admission.mark_resurfaced(cfg, resurfaced["id"], row["id"])
            except Exception as exc:  # noqa: BLE001
                logger.debug("resurfaced mark skipped: %s", exc)
        if displaced:
            moved = itemdb.get_item(cfg.db_dsn, displaced)
            if moved is not None:
                admission._queue_notes(cfg, [moved])
        from pawn_agent.core.coworker.actions import item_note_key  # noqa: PLC0415

        note_key = item_note_key(cfg, short_id=row["short_id"], text=row.get("text") or "")
        note = render_item_note(
            item_id=row["id"],
            short_id=row["short_id"],
            status="new",
            kind=row["kind"],
            text=row["text"],
            thread=thread,
            context=item.get("context") or "",
            quote=item.get("quote") or "",
            source_link=source_link,
            source_kind=source_kind,
            source_ref=source_ref,
            reason=row.get("reason") or "",
            interrupt=interrupt,
            related=related,
            start_sec=item.get("start_sec"),
        )
        from pawn_agent.core.coworker.effects import keeps_note  # noqa: PLC0415

        try:
            if not keeps_note(cfg, "new", lane):
                raise _NoNote()
            store.write(note_key, note)
            itemdb.update_item(cfg.db_dsn, row["id"], note_key=note_key)
            row["note_key"] = note_key
        except _NoNote:
            pass  # coworker.item_notes: none
        except Exception as exc:
            logger.warning("could not write item note %s: %s", note_key, exc)
        else:
            try:
                from pawn_core.knowledge_index import index_text  # noqa: PLC0415

                index_body = "\n".join(
                    part
                    for part in (row.get("text") or "", item.get("quote") or "")
                    if (part or "").strip()
                )
                index_text(
                    cfg,
                    source_kind="item",
                    source_ref=note_key,
                    text=index_body,
                )
            except Exception as exc:
                logger.debug("item knowledge index skipped: %s", exc)
        if thread:
            try:
                itemdb.upsert_thread(
                    cfg.db_dsn,
                    slug=slugify(thread),
                    name=thread,
                    status="active",
                    movement=bool(item.get("movement")),
                    mention=True,
                )
            except Exception as exc:
                logger.debug("thread upsert skipped: %s", exc)
        if interrupt:
            await _notify_item(cfg, row)
            itemdb.update_item(cfg.db_dsn, row["id"], status="notified")
            row["status"] = "notified"
        saved.append(row)

    try:
        from pawn_core.knowledge_index import index_text  # noqa: PLC0415

        index_text(cfg, source_kind=source_kind, source_ref=source_ref, text=source_text)
    except Exception as exc:
        logger.debug("knowledge index skipped: %s", exc)
    await _maybe_research(cfg, saved, goals, store)
    _rewrite_today(cfg, store)
    return {"source_ref": source_ref, "items": len(saved), "interrupts": interrupts}


def session_source_text(cfg: AgentConfig, session_id: str, store: Any) -> str:
    """Transcript plus vault annotations, as the extractor sees it."""
    from pawn_agent.utils.transcript import fetch_transcript  # noqa: PLC0415

    transcript = fetch_transcript(cfg, session_id)
    if transcript.startswith("Error") or transcript.startswith("No transcript"):
        raise ValueError(transcript)
    annotations = _session_annotations(cfg, session_id, store)
    return _source_with_annotations(transcript, annotations)


async def process_session(
    cfg: AgentConfig,
    session_id: str,
    *,
    store: Any = None,
) -> dict[str, Any]:
    """Run the coworker loop for one diarization session."""
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    source_text = session_source_text(cfg, session_id, store)
    return await process_source(
        cfg,
        source_kind="session",
        source_ref=session_id,
        source_text=source_text,
        store=store,
        source_link=_source_link(cfg, session_id),
    )


async def process_note(
    cfg: AgentConfig,
    key: str,
    *,
    store: Any = None,
    text: Optional[str] = None,
) -> dict[str, Any]:
    """Run the coworker loop for one vault note."""
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    body = text if text is not None else store.read(key)
    result = await process_source(
        cfg,
        source_kind="note",
        source_ref=key,
        source_text=body,
        store=store,
        source_link=f"[[{key}]]",
    )
    return result


async def _notify_item(cfg: AgentConfig, item: dict[str, Any]) -> None:
    from pawn_server.core.notify import notify  # noqa: PLC0415

    thread = item.get("thread") or "inbox"
    text = (
        f"Pawn: {item.get('kind')} on {thread}\n"
        f"{item.get('text')}\n"
        f"Reply: file {item['short_id']} | task {item['short_id']} | "
        f"later {item['short_id']} | ignore {item['short_id']}"
    )
    await notify(
        cfg,
        kind="coworker_item",
        text=text,
        link=item.get("note_key") or "",
        item_id=item["id"],
    )


def _rewrite_today(cfg: AgentConfig, store: Any) -> None:
    try:
        from pawn_agent.core.coworker.admission import ACTION_LANES  # noqa: PLC0415

        rows = itemdb.list_items(
            cfg.db_dsn, statuses=["new", "notified"], lanes=list(ACTION_LANES), limit=200
        )
    except Exception as exc:
        logger.warning("today note skipped: %s", exc)
        return
    attention = [row for row in rows if row.get("interrupt")]
    filed = [row for row in rows if not row.get("interrupt")]
    body = render_today({"attention": attention, "filed": filed})
    try:
        store.write(cfg.coworker.today_path, body)
    except Exception as exc:
        logger.warning("could not write today note: %s", exc)


async def _maybe_research(
    cfg: AgentConfig,
    saved: list[dict[str, Any]],
    goals: Goals,
    store: Any,
) -> None:
    """Turn the first interrupt into a research proposal, or run it when allowed."""
    from pawn_agent.core.coworker.autonomy import decide  # noqa: PLC0415

    interrupts = [row for row in saved if row.get("interrupt")]
    if not interrupts:
        return
    decision = decide(cfg, "research", goals=goals)
    if decision.decision == "deny":
        try:
            itemdb.record_decision(
                cfg.db_dsn,
                event_kind="follow_up",
                policy_decision="deny",
                proposed_action="research",
                outcome=decision.reason,
            )
        except Exception:
            logger.debug("follow-up denial not recorded")
        return
    seed = interrupts[0]
    text = f"Look through recent notes and transcripts for more on: {seed.get('text')}"
    fp = fingerprint(text, seed.get("thread") or "")
    row = itemdb.insert_item(
        cfg.db_dsn,
        source_kind="follow_up",
        source_ref=seed["id"],
        kind="proposal",
        text=text,
        thread=seed.get("thread"),
        fingerprint=fp,
        interrupt=decision.decision == "needs_approval",
        reason=decision.reason,
        payload={"prompt": text, "action_kind": "research", "conversation": "coworker:research"},
        status="new",
    )
    if decision.decision == "allow":
        await _run_research(cfg, row, store)
        itemdb.update_item(cfg.db_dsn, row["id"], status="filed")
    else:
        await _notify_item(cfg, row)


async def _run_research(cfg: AgentConfig, row: dict[str, Any], store: Any) -> None:
    from pawn_agent.core.agent_runner import run_agent_turn  # noqa: PLC0415
    from pawn_agent.core.sallm_registry import SallmSessionRegistry  # noqa: PLC0415

    result = await run_agent_turn(
        cfg=cfg,
        registry=SallmSessionRegistry(),
        prompt=row.get("text") or "",
        session_id="coworker:research",
        source="coworker",
        command="research",
        parent_run_id=None,
        depth=1,
        event_id=row["id"],
    )
    thread = row.get("thread") or "Inbox"
    key = f"{cfg.coworker.threads_dir.strip('/')}/{slugify(thread)}.md"
    try:
        existing = ""
        try:
            existing = store.read(key)
        except Exception:
            existing = ""
        from pawn_agent.core.coworker.notes import append_thread_entry  # noqa: PLC0415

        store.write(
            key,
            append_thread_entry(
                existing,
                heading="Research",
                line=result.response[:2000],
                title=thread,
            ),
        )
    except Exception as exc:
        logger.warning("research note skipped: %s", exc)


def rewrite_today(cfg: AgentConfig, store: Any = None) -> None:
    """Public wrapper used by the morning briefing."""
    if store is None:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415

        store = vault_store_from_config(cfg)
    _rewrite_today(cfg, store)
