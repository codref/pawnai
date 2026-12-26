"""Ask who an unknown voice is (docs/SPEAKERS.md#unknown-voices).

After a session is diarized, voices without a name are grouped across sessions
by their voiceprint. The one heard most becomes a single Inbox item, "This
voice is in 6 sessions, closest to Tom (0.66). Who is it?". Nothing is named or
enrolled until the user answers; one question is open at a time, and a voice
the user turned down is not asked about again.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from pawn_agent.core.coworker import db as itemdb
from pawn_agent.core.session_lifecycle import trashed_ids
from pawn_agent.utils.db import CoworkerItem
from pawn_core.config import SpeakersConfig
from pawn_core.database import SessionSpeakerMap, TranscriptionSegment, get_engine

logger = logging.getLogger(__name__)

KIND = "voice_unknown"
SOURCE_KIND = "voice"
MIN_SECONDS = 20.0  # less voice than this gives an unreliable voiceprint
MIN_SESSIONS = 3
MIN_GROUP_SECONDS = 300.0
SAME_VOICE = 0.65  # average cosine inside a group
WORTH_NAMING = 0.4  # below this the "closest" person is a stranger
_ANON = re.compile(r"^SPEAKER_\d+$")
_answering = threading.Lock()


class UnknownVoiceError(ValueError):
    """The answer could not be applied; the item stays open."""


@dataclass(frozen=True)
class Voice:
    session_id: str
    label: str
    seconds: float
    vector: np.ndarray

    @property
    def key(self) -> tuple[str, str]:
        return self.session_id, self.label


def _speakers_config(cfg: Any) -> SpeakersConfig:
    found = getattr(cfg, "speakers", None)
    return found if isinstance(found, SpeakersConfig) else SpeakersConfig()


def _unit(raw: Any) -> np.ndarray:
    vec = np.asarray(raw, dtype=np.float32).flatten()
    return vec / (float(np.linalg.norm(vec)) or 1.0)


def _unnamed(dsn: str) -> list[Voice]:
    """Unnamed voices, only those made by the voiceprint model now in use."""
    from pawn_diarize.core.database import SessionState  # noqa: PLC0415

    trashed = trashed_ids(dsn)
    out: list[Voice] = []
    dim: Optional[int] = None
    with Session(get_engine(dsn)) as db:
        settled = {
            (str(m.session_id), str(m.local_label))
            for m in db.scalars(select(SessionSpeakerMap))
            if m.speaker_id or m.match_method == "ignore"
        }
        rows = db.execute(
            select(SessionState.session_id, SessionState.speaker_embeddings).order_by(
                SessionState.updated_at.desc().nulls_last()
            )
        ).all()
    for sid, embeddings in rows:
        if sid in trashed:
            continue
        for label, info in (embeddings or {}).items():
            if not isinstance(info, dict) or not info.get("embedding"):
                continue
            vec = _unit(info["embedding"])
            dim = dim or len(vec)  # newest session first
            seconds = float(info.get("total_duration") or 0.0)
            if len(vec) != dim or seconds < MIN_SECONDS or not _ANON.match(label):
                continue
            if (sid, label) not in settled:
                out.append(Voice(sid, label, seconds, vec))
    return out


def group_voices(voices: list[Voice]) -> list[list[Voice]]:
    """The same person across sessions, most talk first."""
    if len(voices) < MIN_SESSIONS:
        return []
    from sklearn.cluster import AgglomerativeClustering  # noqa: PLC0415

    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=1.0 - SAME_VOICE,
    ).fit_predict(np.stack([v.vector for v in voices]))
    groups: dict[int, list[Voice]] = defaultdict(list)
    for voice, label in zip(voices, labels):
        groups[int(label)].append(voice)
    kept = [
        g
        for g in groups.values()
        if len({v.session_id for v in g}) >= MIN_SESSIONS
        and sum(v.seconds for v in g) >= MIN_GROUP_SECONDS
    ]
    return sorted(kept, key=lambda g: sum(v.seconds for v in g), reverse=True)


def _centroid(group: list[Voice]) -> np.ndarray:
    weights = np.array([v.seconds for v in group], dtype=np.float32)
    return _unit(np.average(np.stack([v.vector for v in group]), axis=0, weights=weights))


def _members(item: dict[str, Any]) -> set[tuple[str, str]]:
    raw = (item.get("payload") or {}).get("members") or []
    return {(str(m[0]), str(m[1])) for m in raw if isinstance(m, (list, tuple)) and len(m) == 2}


def _same_group(a: set[tuple[str, str]], b: set[tuple[str, str]]) -> bool:
    return bool(a and b) and len(a & b) * 2 >= min(len(a), len(b))


def _items(dsn: str) -> list[dict[str, Any]]:
    with Session(get_engine(dsn)) as db:
        rows = db.scalars(select(CoworkerItem).where(CoworkerItem.kind == KIND)).all()
        return [itemdb.item_dict(r) for r in rows]


def _quotes(dsn: str, group: list[Voice], limit: int = 3) -> list[dict[str, Any]]:
    """What the voice said, one longer line from each of its main sessions."""
    out: list[dict[str, Any]] = []
    with Session(get_engine(dsn)) as db:
        for voice in sorted(group, key=lambda v: v.seconds, reverse=True)[: limit * 2]:
            rows = db.execute(
                select(TranscriptionSegment.text, TranscriptionSegment.start_time)
                .where(TranscriptionSegment.session_id == voice.session_id)
                .where(TranscriptionSegment.original_speaker_label == voice.label)
            ).all()
            text, start = max(rows, key=lambda r: len(r[0] or ""), default=("", 0.0))
            text = " ".join(str(text or "").split())
            if text:
                out.append(
                    {
                        "session_id": voice.session_id,
                        "start": float(start or 0.0),
                        "text": text if len(text) <= 160 else text[:159] + "…",
                    }
                )
            if len(out) >= limit:
                break
    return out


def _talk(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 90 else f"{seconds / 3600:.1f} h"


def _question(sessions: int, seconds: float, name: Optional[str], score: float, sure: bool) -> str:
    where = f"{sessions} sessions ({_talk(seconds)} of talk)"
    if name and sure:
        return f"A voice without a name in {where} sounds like {name} ({score:.2f}). Is it {name}?"
    closest = f", closest to {name} ({score:.2f})" if name and score >= WORTH_NAMING else ""
    return f"This voice is in {where}{closest}. Who is it?"


def _gallery(cfg: Any) -> Any:
    from pawn_diarize.core.speaker_gallery import SpeakerGallery  # noqa: PLC0415

    return SpeakerGallery(cfg.db_dsn, config=_speakers_config(cfg))


def refresh_question(cfg: Any) -> Optional[dict[str, Any]]:
    """Open, update or close the one question about unknown voices."""
    scfg = _speakers_config(cfg)
    if not scfg.ask_unknown_voices or not getattr(cfg.coworker, "enabled", False):
        return None
    dsn = cfg.db_dsn
    past = _items(dsn)
    current = next((i for i in past if i["status"] in itemdb.ACTIVE_STATUSES), None)
    answered = [_members(i) for i in past if i["status"] not in itemdb.ACTIVE_STATUSES]
    groups = [
        g
        for g in group_voices(_unnamed(dsn))
        if not any(_same_group({v.key for v in g}, old) for old in answered)
    ]
    if current is not None:
        # Keep asking about the same voice; only its numbers move.
        asked = _members(current)
        groups = [g for g in groups if _same_group({v.key for v in g}, asked)]
        if not groups:
            # Named or ignored by hand in the meantime.
            itemdb.update_item(dsn, current["id"], status="done")
            return None
    if not groups:
        return None

    group = groups[0]
    hit = _gallery(cfg).identify(_centroid(group), threshold=0.0, margin=0.0)
    score = float(hit.score or 0.0)
    sure = score >= scfg.identify_threshold and score - hit.second_score >= scfg.identify_margin
    seconds = sum(v.seconds for v in group)
    sessions = len({v.session_id for v in group})
    quotes = _quotes(dsn, group)
    main = max(group, key=lambda v: v.seconds)
    members = sorted(v.key for v in group)
    fields: dict[str, Any] = {
        "text": _question(sessions, seconds, hit.display_name, score, sure),
        "quote": quotes[0]["text"] if quotes else None,
        "context": "\n".join(f"“{q['text']}”" for q in quotes[1:]) or None,
        "payload": {
            "members": [list(m) for m in members],
            "session_id": main.session_id,
            "label": main.label,
            "sessions": sessions,
            "talk_seconds": round(seconds),
            "samples": quotes,
            "closest": hit.display_name if score >= WORTH_NAMING else None,
            "score": round(score, 3),
            "sure": sure,
        },
    }
    if current is not None:
        return itemdb.update_item(dsn, current["id"], **fields)
    return itemdb.insert_item(
        dsn,
        source_kind=SOURCE_KIND,
        source_ref=f"{main.session_id}#{main.label}",
        kind=KIND,
        reason="Naming it once names it in all these sessions and in the next ones.",
        fingerprint=hashlib.sha256(repr(members).encode()).hexdigest(),
        interrupt=False,
        status="new",
        lane="approvals",
        **fields,
    )


def _after_answer(cfg: Any, session_ids: Iterable[str]) -> None:
    """Rewrite the transcript notes, then ask about the next voice, if any."""
    from pawn_diarize.core.vault_transcript import (  # noqa: PLC0415
        refresh_transcript_after_relabel,
    )

    for sid in session_ids:
        try:
            refresh_transcript_after_relabel(sid, db_dsn=cfg.db_dsn, cfg=cfg)
        except Exception as exc:  # noqa: BLE001
            logger.info("transcript note of %s not refreshed: %s", sid, exc)
    try:
        refresh_question(cfg)
    except Exception as exc:  # noqa: BLE001 — asked after the next session instead
        logger.warning("next unknown voice not asked: %s", exc)


def name_voice(cfg: Any, item: dict[str, Any], name: Optional[str]) -> str:
    """The user's answer: enroll the voice as *name* and name its sessions."""
    from pawn_diarize.core.session_relabel import relabel_session_speaker  # noqa: PLC0415

    payload = item.get("payload") or {}
    who = " ".join(str(name or "").split())
    if not who and payload.get("sure"):
        who = str(payload.get("closest") or "")
    if not who:
        raise UnknownVoiceError(f"Who is it? Answer with: approve {item['short_id']} <name>")
    if _ANON.match(who):
        raise UnknownVoiceError(f"{who} is not a name.")

    scfg = _speakers_config(cfg)
    asked = _members(item)
    with _answering:
        voices = [v for v in _unnamed(cfg.db_dsn) if v.key in asked]
        if not voices:
            raise UnknownVoiceError("These sessions already have a name for this voice.")
        gallery = _gallery(cfg)
        speaker = gallery.get_speaker(who) or gallery.find_speaker_by_name(who)
        centre = _centroid(voices)
        known = speaker is not None and (
            gallery.identify(centre, threshold=scfg.identify_threshold).speaker_id == speaker.id
        )
        if not known:
            _enroll(cfg, gallery, speaker, who, voices, centre)
            speaker = gallery.find_speaker_by_name(who) or gallery.get_speaker(who)
        assert speaker is not None
        named: list[Voice] = []
        for voice in voices:
            hit = gallery.identify(voice.vector, threshold=scfg.identify_threshold)
            if hit.speaker_id != speaker.id:
                continue
            try:
                relabel_session_speaker(
                    cfg.db_dsn, voice.session_id, voice.label, speaker.display_name
                )
            except ValueError as exc:
                logger.info("%s in %s not named: %s", voice.label, voice.session_id, exc)
                continue
            gallery.upsert_session_map(
                voice.session_id,
                voice.label,
                speaker_id=speaker.id,
                display_name=speaker.display_name,
                match_score=hit.score,
                match_method="gallery",
            )
            named.append(voice)
        itemdb.update_item(cfg.db_dsn, item["id"], status="done")

    sessions = sorted({v.session_id for v in named})
    # In the background: one S3 round trip per session.
    threading.Thread(target=_after_answer, args=(cfg, sessions), name="voice-notes").start()
    count = f"{len(sessions)} session" + ("" if len(sessions) == 1 else "s")
    left = len({v.session_id for v in voices} - set(sessions))
    rest = f" {left} did not match closely enough and stay without a name." if left else ""
    how = "" if known else " and learned the voice"
    return f"Named {speaker.display_name} in {count}{how}.{rest}"


def _enroll(
    cfg: Any, gallery: Any, speaker: Any, who: str, voices: list[Voice], centre: np.ndarray
) -> None:
    """Approve the voiceprint most typical of the group."""
    best = max(voices, key=lambda v: (v.seconds >= 60.0, float(v.vector @ centre)))
    model = str(getattr(getattr(cfg, "models", None), "embedding_model", None) or "") or (
        "nvidia/speakerverification_en_titanet_large"
    )
    created = speaker is None
    if created:
        speaker = gallery.create_speaker(who)
    try:
        gallery.enroll(
            speaker,
            best.vector,
            embedding_model=model,
            source_session_id=best.session_id,
            notes="answer to an unknown-voice question",
        )
    except ValueError as exc:
        # Raised for a known person: too many voiceprints, or a different voice.
        raise UnknownVoiceError(
            f"Not saved: this does not sound like the {who} I know. ({exc})"
        ) from exc


def resolve_item(cfg: Any, item: dict[str, Any], action: str, arg: Optional[str] = None) -> str:
    """Approve (with a name) or reject from the Inbox, Matrix or a note."""
    if item.get("status") not in itemdb.ACTIVE_STATUSES:
        return f"{item['short_id']} is already answered."
    if action == "reject":
        itemdb.update_item(cfg.db_dsn, item["id"], status="dismissed")
        return "Fine, that voice stays without a name. I won't ask about it again."
    try:
        return name_voice(cfg, item, arg)
    except UnknownVoiceError as exc:
        return str(exc)
