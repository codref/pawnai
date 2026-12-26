"""Spoken reminders: split "ricordami …" into a time phrase and a body, and
resolve the time.

Explicit times are parsed here ("tra 2 ore", "alle 15:30", "domani alle 9",
"in 20 minutes", "tomorrow at 9am"). Anything vague ("tra qualche ora",
"stasera", "più tardi", no time at all) goes to the background model, which
sees the whole sentence. If the model gives nothing usable, the reminder falls
back to a guess (that day at 9:00 when only a day was said, else in three
hours) and is flagged so the portal can show "time guessed".

See docs/QUICK_DROP.md "Reminders".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone, tzinfo
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MIN_AHEAD = timedelta(minutes=1)
MAX_AHEAD = timedelta(days=366)
FALLBACK_AHEAD = timedelta(hours=3)
DAY_DEFAULT = time(9, 0)

# ── vocabulary ───────────────────────────────────────────────────────────────

_NUMBERS = {
    # it
    "un": 1,
    "uno": 1,
    "una": 1,
    "un'": 1,
    "due": 2,
    "tre": 3,
    "quattro": 4,
    "cinque": 5,
    "sei": 6,
    "sette": 7,
    "otto": 8,
    "nove": 9,
    "dieci": 10,
    "undici": 11,
    "dodici": 12,
    "tredici": 13,
    "quattordici": 14,
    "quindici": 15,
    "sedici": 16,
    "diciassette": 17,
    "diciotto": 18,
    "diciannove": 19,
    "venti": 20,
    "venticinque": 25,
    "trenta": 30,
    "quaranta": 40,
    "quarantacinque": 45,
    "cinquanta": 50,
    "sessanta": 60,
    "novanta": 90,
    "paio": 2,
    # en
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
    "couple": 2,
}
_UNITS = {
    "minut": 60,
    "min": 60,
    "ora": 3600,
    "ore": 3600,
    "hour": 3600,
    "hr": 3600,
    "giorn": 86400,
    "day": 86400,
    "settiman": 604800,
    "week": 604800,
}
_NUM = r"(?:\d+|" + "|".join(sorted((re.escape(k) for k in _NUMBERS), key=len, reverse=True)) + r")"
_UNIT = r"(?:minut[oi]|min(?:ute)?s?|or[ae]|hours?|hrs?|giorn[oi]|days?|settiman[ae]|weeks?)"
_HALF = r"(?:\s+e\s+mezz[oa]|\s+and\s+a\s+half)"

# "tra 2 ore", "fra un paio d'ore", "in 20 minutes", "tra un'ora e mezza"
_DURATION = (
    rf"(?:tra|fra|in|entro)\s+(?:(?:un\s+)?(?:paio|couple)\s+(?:di\s+|d'|of\s+)?|{_NUM}\s*'?\s*)"
    rf"{_UNIT}{_HALF}?"
)
_HALF_HOUR = r"(?:tra|fra|in)\s+(?:mezz'?\s*ora|mezza\s+ora|half\s+an\s+hour)"
_QUARTER = r"(?:tra|fra|in)\s+(?:un\s+quarto\s+d'?\s*ora|a\s+quarter\s+of\s+an\s+hour|15\s+min)"
_DAY = r"(?:oggi|domani|dopodomani|today|tomorrow|the\s+day\s+after\s+tomorrow)"
_CLOCK = (
    r"(?:alle|all'|all|at|verso\s+le|around)\s*(?P<h>\d{1,2})"
    r"(?:\s*(?:[:.]|e)\s*(?P<m>\d{2}|mezza|un\s+quarto|quarto))?"
    r"(?:\s*(?P<ap>am|pm|a\.m\.|p\.m\.|di\s+sera|di\s+pomeriggio|del\s+pomeriggio|di\s+mattina))?"
)
_CLOCK_ANON = re.sub(r"\(\?P<\w+>", "(?:", _CLOCK)
_EXPLICIT = rf"(?:{_HALF_HOUR}|{_QUARTER}|{_DURATION}|(?:{_DAY}\s+)?{_CLOCK_ANON}|{_DAY})"
# Vague phrases: recognised (so they are cut from the body) but resolved by the model.
_VAGUE = (
    r"(?:tra|fra|in)\s+(?:qualche|pochi|alcun[ei]|un\s+po'?\s*(?:di)?)\s*\w*"
    r"|più\s+tardi|dopo|stasera|stanotte|stamattina|domattina|questa\s+sera|questo\s+pomeriggio"
    r"|oggi\s+pomeriggio|domani\s+(?:mattina|pomeriggio|sera)|stamani|a\s+pranzo|a\s+cena"
    r"|prima\s+di\s+(?:cena|pranzo|uscire|dormire)"
    r"|(?:lunedì|martedì|mercoledì|giovedì|venerdì|sabato|domenica)(?:\s+prossim[oa])?"
    r"|later(?:\s+today)?|tonight|this\s+(?:evening|afternoon|morning)"
    r"|tomorrow\s+(?:morning|afternoon|evening|night)|in\s+a\s+(?:few|bit|while)\s*\w*"
    r"|(?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
)
_TIME_PHRASE = rf"(?:{_EXPLICIT}|{_VAGUE})(?:\s+(?:{_EXPLICIT}|{_VAGUE}))*"

_OPENER = re.compile(
    r"^\s*(?:(?:ok|okay|ehi|hey|pawn|jarvis|per\s+favore|please)\b[\s,.!]*)*"
    r"(?:ricordami|ricordamelo|ricordati\s+di\s+ricordarmi|mi\s+ricordi|promemoria"
    r"|remind\s+me|set\s+a\s+reminder|reminder)\b[\s:,]*(?P<rest>.+?)\s*[.!]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CONNECTOR = re.compile(r"(?:^|\s)(?:di|che|to|that|about)\s+", re.IGNORECASE)
_QUESTION = re.compile(
    r"^(?:che\s+cosa|cosa|come|dove|quando|chi|qual[ei]?|quanto|quanti|perché"
    r"|what|where|how|who|which|when|why)\b",
    re.IGNORECASE,
)
_LEAD_TIME = re.compile(rf"^\s*(?P<t>{_TIME_PHRASE})\b[\s,]*", re.IGNORECASE)
_TAIL_TIME = re.compile(rf"[\s,]+(?P<t>{_TIME_PHRASE})\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class SpokenReminder:
    when_text: str  # the time phrase as said ("" when none was found)
    body: str  # what to be reminded of, without the time phrase
    utterance: str  # the whole sentence after the opener (for the model)


def parse_voice_reminder(message: str) -> Optional[SpokenReminder]:
    """``ricordami tra due ore di chiamare Anna`` → when + body, else None.

    Needs a body: either after a connector (di / che / to / that) or around a
    recognised time phrase. Questions ("ricordami dove ho parcheggiato",
    "remind me what we said") are not reminders.
    """
    match = _OPENER.match(message or "")
    if not match:
        return None
    rest = match.group("rest").strip(" ,:")
    if not rest or _QUESTION.match(rest):
        return None
    when, body = "", ""
    conn = _CONNECTOR.search(rest)
    if conn:
        before = rest[: conn.start()].strip(" ,")
        after = rest[conn.end() :].strip(" ,")
        if before and _full_time(before):
            when, body = before, after
        elif not before:
            body = after
        else:
            return None  # "ricordami il nome di Anna": not a reminder
        if _QUESTION.match(body):
            return None
    else:
        lead = _LEAD_TIME.match(rest)
        if lead and lead.end() < len(rest):
            when, body = lead.group("t"), rest[lead.end() :].strip(" ,")
        else:
            return None
    if not when:
        lead = _LEAD_TIME.match(body)
        tail = _TAIL_TIME.search(body)
        if lead and lead.end() < len(body):
            when, body = lead.group("t"), body[lead.end() :].strip(" ,")
        elif tail and tail.start() > 0:
            when, body = tail.group("t"), body[: tail.start()].strip(" ,")
    body = body.strip()
    if not body:
        return None
    return SpokenReminder(when_text=when.strip(), body=body, utterance=rest)


def _full_time(text: str) -> bool:
    return re.fullmatch(_TIME_PHRASE, text.strip(), re.IGNORECASE) is not None


# ── resolving ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResolvedTime:
    at: datetime  # aware UTC
    how: str  # rule | model | fallback | given
    guess: bool


def _num(word: str) -> Optional[float]:
    word = word.strip().lower().rstrip("'")
    if word.isdigit():
        return float(word)
    return float(_NUMBERS[word]) if word in _NUMBERS else None


def _unit_seconds(unit: str) -> int:
    unit = unit.lower()
    for stem, secs in _UNITS.items():
        if unit.startswith(stem):
            return secs
    return 0


def _parse_duration(text: str) -> Optional[timedelta]:
    t = text.lower().strip()
    if re.fullmatch(_HALF_HOUR, t):
        return timedelta(minutes=30)
    if re.fullmatch(_QUARTER, t):
        return timedelta(minutes=15)
    m = re.fullmatch(
        rf"(?:tra|fra|in|entro)\s+(?:(?:un\s+)?(?P<pair>paio|couple)\s+(?:di\s+|d'|of\s+)?|(?P<n>{_NUM})\s*'?\s*)"
        rf"(?P<u>{_UNIT})(?P<half>{_HALF})?",
        t,
    )
    if not m:
        return None
    n = 2.0 if m.group("pair") else _num(m.group("n") or "")
    unit = _unit_seconds(m.group("u"))
    if not n or not unit:
        return None
    if m.group("half"):
        n += 0.5
    return timedelta(seconds=n * unit)


def _parse_minutes(raw: Optional[str]) -> int:
    if not raw:
        return 0
    raw = raw.lower()
    if raw == "mezza":
        return 30
    if "quarto" in raw:
        return 15
    return int(raw)


def _parse_clock(text: str, now_local: datetime) -> Optional[datetime]:
    t = text.lower().strip()
    m = re.fullmatch(rf"(?:(?P<day>{_DAY})\s+)?{_CLOCK}", t)
    day_only = re.fullmatch(_DAY, t)
    if day_only:
        return None  # a day with no hour is vague: let the model pick
    if not m:
        return None
    hour, minute = int(m.group("h")), _parse_minutes(m.group("m"))
    if hour > 23 or minute > 59:
        return None
    ap = (m.group("ap") or "").replace(".", "")
    if ap in ("pm", "di sera", "di pomeriggio", "del pomeriggio") and hour < 12:
        hour += 12
    elif ap == "am" and hour == 12:
        hour = 0
    day = (m.group("day") or "").replace("  ", " ")
    base = now_local.date()
    if day in ("domani", "tomorrow"):
        base += timedelta(days=1)
    elif day in ("dopodomani", "the day after tomorrow"):
        base += timedelta(days=2)
    at = datetime.combine(base, time(hour, minute), tzinfo=now_local.tzinfo)
    if day or ap:
        return at if at > now_local else None
    if at > now_local:
        return at
    # "alle 5" said at 14:00 means 17:00; otherwise the next day.
    if 1 <= hour <= 11:
        later = at + timedelta(hours=12)
        if later > now_local:
            return later
    return at + timedelta(days=1)


def parse_explicit(when_text: str, now_local: datetime) -> Optional[datetime]:
    """An explicit time phrase as an aware local datetime, else None."""
    text = " ".join((when_text or "").split())
    if not text:
        return None
    delta = _parse_duration(text)
    if delta is not None:
        return now_local + delta
    return _parse_clock(text, now_local)


def _day_fallback(when_text: str, now_local: datetime) -> Optional[datetime]:
    t = (when_text or "").lower()
    if re.search(r"\b(?:stasera|questa\s+sera|tonight|this\s+evening)\b", t):
        evening = datetime.combine(now_local.date(), time(19, 0), now_local.tzinfo)
        return evening if evening > now_local else None
    offset = None
    if re.search(r"\b(?:dopodomani|day after tomorrow)\b", t):
        offset = 2
    elif re.search(r"\b(?:domani|domattina|tomorrow)\b", t):
        offset = 1
    if offset is None:
        return None
    return datetime.combine(
        now_local.date() + timedelta(days=offset), DAY_DEFAULT, now_local.tzinfo
    )


_MODEL_PROMPT = """You set the due time of a spoken reminder.
Now it is {now} ({weekday}), timezone {tz}.
The user said (language {lang}): "{utterance}"
Time phrase heard: "{when}"
Reply with ONLY a JSON object (no fences):
{{"remind_at": "YYYY-MM-DDTHH:MM", "confidence": 0.0}}
- remind_at is local time in {tz}, strictly in the future.
- Read vague phrases the way a person would: "tra qualche ora" / "in a few hours" about 3 hours
  from now, "più tardi" / "later" about 2 hours, "stasera" / "tonight" 19:00 or 21:00 if
  it is already evening, "domani" / "tomorrow" with no hour 09:00, a weekday with no hour 09:00.
- No time at all: choose what the task suggests, else in 3 hours."""


def _model_time(
    cfg: Any,
    reminder: SpokenReminder,
    now_local: datetime,
    lang: str,
    complete: Optional[Callable[..., str]],
) -> Optional[datetime]:
    from pawn_server.core.background_llm import complete_text, parse_json_object  # noqa: PLC0415

    prompt = _MODEL_PROMPT.format(
        now=now_local.strftime("%Y-%m-%d %H:%M"),
        weekday=now_local.strftime("%A"),
        tz=getattr(now_local.tzinfo, "key", None) or str(now_local.tzinfo),
        lang=lang or "it",
        utterance=reminder.utterance.replace('"', "'"),
        when=reminder.when_text.replace('"', "'") or "(none)",
    )
    run = complete or complete_text
    try:
        raw = run(cfg, [{"role": "user", "content": prompt}], session="pawn-drops-remind")
    except Exception as exc:  # noqa: BLE001 - the model is optional
        logger.warning("reminder time model failed: %s", exc)
        return None
    data = parse_json_object(raw)
    value = str(data.get("remind_at") or "").strip()
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=now_local.tzinfo)
    return parsed


def _clamp(at: datetime, now: datetime) -> datetime:
    return min(max(at, now + MIN_AHEAD), now + MAX_AHEAD)


def resolve_when(
    cfg: Any,
    reminder: SpokenReminder,
    *,
    tz: tzinfo,
    now: Optional[datetime] = None,
    lang: str = "it",
    complete: Optional[Callable[..., str]] = None,
) -> ResolvedTime:
    """Due time for a spoken reminder: rule first, then the model, then a guess."""
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_local = now_utc.astimezone(tz)
    explicit = parse_explicit(reminder.when_text, now_local)
    if explicit is not None:
        return ResolvedTime(_clamp(explicit.astimezone(timezone.utc), now_utc), "rule", False)
    picked = _model_time(cfg, reminder, now_local, lang, complete)
    if picked is not None and picked.astimezone(timezone.utc) > now_utc:
        return ResolvedTime(_clamp(picked.astimezone(timezone.utc), now_utc), "model", False)
    fallback = _day_fallback(reminder.when_text, now_local) or (now_local + FALLBACK_AHEAD)
    return ResolvedTime(_clamp(fallback.astimezone(timezone.utc), now_utc), "fallback", True)


# ── spoken confirmation ──────────────────────────────────────────────────────

_WEEKDAYS = {
    "it": ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"),
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
}


def when_label(
    at_utc: datetime, *, tz: tzinfo, now: Optional[datetime] = None, lang: str = "it"
) -> str:
    """ "oggi alle 17:30" / "domani alle 9:00" / "venerdì 19 alle 9:00" (en likewise)."""
    lang = (lang or "it")[:2].lower()
    lang = lang if lang in _WEEKDAYS else "it"
    now_local = (now or datetime.now(timezone.utc)).astimezone(tz)
    local = at_utc.astimezone(tz)
    clock = f"{local.hour}:{local.minute:02d}"
    days = (local.date() - now_local.date()).days
    if lang == "it":
        day = {0: "oggi", 1: "domani", 2: "dopodomani"}.get(days)
        day = day or f"{_WEEKDAYS['it'][local.weekday()]} {local.day}"
        return f"{day} alle {clock}"
    day = {0: "today", 1: "tomorrow"}.get(days)
    day = day or f"{_WEEKDAYS['en'][local.weekday()]} the {local.day}"
    return f"{day} at {clock}"


def reminder_ack(
    at_utc: datetime,
    *,
    tz: tzinfo,
    now: Optional[datetime] = None,
    lang: str = "it",
    duplicate: bool = False,
) -> str:
    lang2 = (lang or "it")[:2].lower()
    if duplicate:
        return "Already set." if lang2 == "en" else "Promemoria già impostato."
    label = when_label(at_utc, tz=tz, now=now, lang=lang2)
    if lang2 == "en":
        return f"OK, I'll remind you {label}."
    return f"Ok, te lo ricordo {label}."
