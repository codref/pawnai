"""Phone bridge command queue: live tools that run on the phone.

Flow (see docs/PHONE_BRIDGE.md):

1. A ``phone_*`` CliTool (subprocess) calls :func:`run_command`, which inserts
   a ``device_commands`` row and sends a content-free UnifiedPush wake-up to
   the device's endpoint (an ntfy topic URL).
2. The phone fetches ``GET /v1/devices/{id}/commands/pending`` (rows become
   ``delivered``), runs each command — actions only after an on-phone
   biometric confirmation — and posts ``…/commands/{cid}/result``.
3. :func:`run_command` polls the row until it is answered or the budget
   (``devices.command_timeout_s``) runs out.

The push body carries no data: ntfy topics may be on a shared server, so the
phone always pulls the command over the authenticated API.

State is in the database (not in-process) because CliTools run as separate
processes from the API server that receives the phone's result.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from sqlalchemy import select, update

from pawn_agent.utils.db import Device, DeviceCommand, _get_session

logger = logging.getLogger(__name__)

PUSH_BODY = b'{"type":"cmd"}'
FINAL = ("ok", "denied", "error", "expired")
_RESULT_MAX = 20_000


@dataclass(frozen=True)
class ToolSpec:
    name: str
    action: bool  # True → the phone must get an explicit biometric confirmation
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    max_len: int = 1000
    summary: str = ""
    # Structured (JSON) args checked by a validator in ``_JSON_VALIDATORS``
    # instead of the flat string rules above.
    json_args: bool = False
    # Largest result the device may post for this tool.
    result_max: int = _RESULT_MAX


TOOLS: dict[str, ToolSpec] = {
    "location_now": ToolSpec("location_now", action=False, summary="current location fix"),
    "status_now": ToolSpec("status_now", action=False, summary="battery / network / ringer now"),
    "sms_send": ToolSpec(
        "sms_send",
        action=True,
        required=("to", "body"),
        summary="send an SMS (confirmed on the phone)",
    ),
    "notify": ToolSpec(
        "notify",
        action=False,
        required=("text",),
        optional=("title",),
        max_len=500,
        summary="show a notification on the device",
    ),
    # Assistants (docs/ASSISTANTS.md): any voice assistant, phone or desktop.
    "speak": ToolSpec(
        "speak",
        action=False,
        required=("text",),
        max_len=500,
        summary="say a sentence aloud on the assistant",
    ),
    "timer_set": ToolSpec(
        "timer_set",
        action=False,
        required=("seconds",),
        optional=("label",),
        max_len=120,
        summary="start a countdown timer on the assistant",
    ),
    "access_approve": ToolSpec(
        "access_approve",
        action=True,
        required=("requester", "minutes"),
        optional=("request_id",),
        max_len=120,
        summary="approve full voice access for another assistant (confirmed on the phone)",
    ),
    # A call is coming (docs/PLANNER.md "Call alerts"): briefing card and one spoken line.
    "call_brief": ToolSpec(
        "call_brief",
        action=False,
        json_args=True,
        summary="show the briefing of a call that starts soon on the assistant",
    ),
    # Media (docs/LIBRARY.md#voice-playback): play library audio on an assistant.
    "media_play": ToolSpec(
        "media_play",
        action=False,
        json_args=True,
        summary="play library audio (a queue of signed URLs) on the assistant",
    ),
    "media_control": ToolSpec(
        "media_control",
        action=False,
        json_args=True,
        summary="pause, resume, stop, skip or seek the assistant's media player",
    ),
    # Browsers (docs/BROWSE.md): Pawn's server browser or a desktop running Browse.
    "browse_read": ToolSpec(
        "browse_read",
        action=False,
        json_args=True,
        # Room for the rendered HTML the portal reader asks for (``html``).
        result_max=1_600_000,
        summary="open a web page read-only and return its text or outline",
    ),
    "browse_act": ToolSpec(
        "browse_act",
        action=True,
        json_args=True,
        result_max=200_000,
        summary="open a page that accepts input and click, fill, type or scroll in it",
    ),
    "browse_run": ToolSpec(
        "browse_run",
        action=True,
        json_args=True,
        result_max=200_000,
        summary="run a stored recipe (an approved hash, or a dry run) and return its JSON",
    ),
    "browse_flow": ToolSpec(
        "browse_flow",
        action=True,
        json_args=True,
        result_max=200_000,
        summary="run a browser workflow, or write to / read / click its named page areas",
    ),
    "browse_demonstrate": ToolSpec(
        "browse_demonstrate",
        action=True,
        json_args=True,
        result_max=200_000,
        summary="record the steps the user shows in a tab (Watch me), or let them mark a page area",
    ),
    # Site connectors (docs/CONNECTORS.md): the Pawn browser extension reads
    # Outlook / Copilot in the user's own browser and returns typed JSON.
    "connector": ToolSpec(
        "connector",
        action=False,
        json_args=True,
        result_max=1_500_000,
        summary="run a site connector operation (Outlook calendar, Copilot) in the user's browser",
    ),
}

#: Device kinds. Phones are woken over UnifiedPush; desktops hold an SSE stream.
#: A ``reader`` (Pawn Reader, docs/READER.md) only syncs: it runs no commands.
DEVICE_KINDS: tuple[str, ...] = ("phone", "desktop", "reader")

_MAX_TIMER_S = 24 * 3600


class CommandError(Exception):
    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


BROWSE_READ_OPS: tuple[str, ...] = ("open", "text", "snapshot", "close")
#: ``browse_act`` ops. ``open`` gives a tab that accepts input (``browse_read``
#: tabs stay read-only); the rest act on such a tab.
BROWSE_ACT_OPS: tuple[str, ...] = (
    "open",
    "click",
    "fill",
    "type",
    "press",
    "select",
    "scroll",
    "goto",
    "back",
    "wait",
)
BROWSE_AFTER: tuple[str, ...] = ("snapshot", "text", "none")
_BROWSE_MAX_CHARS = 100_000
_REF_RE = re.compile(r"^e\d{1,6}$")


def _browse_url(raw: Any) -> tuple[str, str]:
    """Return ``(url, host)`` for an http(s) URL; a bare host gets https://."""
    from urllib.parse import urlparse  # noqa: PLC0415

    from pawn_core import onion  # noqa: PLC0415

    url = str(raw or "").strip()
    if not url:
        raise CommandError("a url is required")
    if "://" not in url:
        # "mailto:x", "javascript:…" are schemes; "host:8080" is not.
        if re.match(r"^[a-z][a-z0-9+.-]*:(?!\d)", url, re.IGNORECASE):
            raise CommandError("url must be an http(s) URL")
        url = onion.with_scheme(url)
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or len(url) > 2000:
        raise CommandError("url must be an http(s) URL")
    if onion.is_onion(parsed.hostname) and not onion.valid_onion(parsed.hostname):
        raise CommandError(
            f"{parsed.hostname} is not a real onion address (its checksum is wrong): a typo, or "
            "made up. Copy it from where the user gave it, or use a named site."
        )
    return url, parsed.hostname


def _browse_origins(raw: Any, host: str) -> list[str]:
    """The page's own host plus up to 20 extra hosts the tab may load."""
    origins = raw or []
    if isinstance(origins, str):
        origins = [part for part in origins.replace(",", " ").split() if part]
    if not isinstance(origins, list) or len(origins) > 20:
        raise CommandError("allowed_origins must be a list of at most 20 hosts")
    hosts = [host]
    for item in origins:
        text = str(item or "").strip()
        if not text or len(text) > 200 or any(ch.isspace() for ch in text):
            raise CommandError(f"Bad allowed origin {item!r}")
        if text not in hosts:
            hosts.append(text)
    return hosts


def _browse_common(
    raw: dict[str, Any], tool: str, ops: tuple[str, ...], allowed: set[str]
) -> tuple[str, dict[str, Any]]:
    unknown = sorted(set(raw) - allowed - {"op", "tab", "max_chars"})
    if unknown:
        raise CommandError(f"Unexpected args for {tool}: {', '.join(unknown)}")
    op = str(raw.get("op") or "").strip().lower()
    if op not in ops:
        raise CommandError(f"op must be one of {', '.join(ops)}")
    clean: dict[str, Any] = {"op": op}
    if op != "open":
        tab = str(raw.get("tab") or "").strip()
        if not tab or len(tab) > 64:
            raise CommandError(f"{op} needs the tab id that open returned")
        clean["tab"] = tab
    if op != "close" and raw.get("max_chars") not in (None, ""):
        clean["max_chars"] = _positive_int(str(raw["max_chars"]), "max_chars", _BROWSE_MAX_CHARS)
    return op, clean


def _validate_browse_read(raw: dict[str, Any]) -> dict[str, Any]:
    """``browse_read`` args: ``op`` plus what that op needs.

    ``open`` takes ``url`` (http/https), optional ``allowed_origins`` (extra
    hosts the tab may load; the URL's own host is always allowed), ``text``
    (also return the page text, default true), ``html`` (also return the
    rendered HTML for the server-side reader; optional, a device may ignore
    it) and ``max_chars``. ``text`` /
    ``snapshot`` / ``close`` take the ``tab`` an earlier ``open`` returned.
    """
    op, clean = _browse_common(
        raw, "browse_read", BROWSE_READ_OPS, {"url", "allowed_origins", "text", "html"}
    )
    if op == "open":
        clean["url"], host = _browse_url(raw.get("url"))
        clean["allowed_origins"] = _browse_origins(raw.get("allowed_origins"), host)
        clean["text"] = raw.get("text") not in (False, "false", "0", 0)
    if op in ("open", "text") and raw.get("html") in (True, "true", "1", 1):
        clean["html"] = True
    return clean


def _browse_target(raw: dict[str, Any], op: str, *, required: bool) -> dict[str, str]:
    """``target``: a snapshot ref (``e12``) or a CSS/Playwright selector."""
    # Validated args carry ``ref`` / ``selector``; the worker validates them again.
    target = str(raw.get("target") or raw.get("ref") or raw.get("selector") or "").strip()
    if not target:
        if required:
            raise CommandError(f"{op} needs a target (a ref like e12 from the outline)")
        return {}
    if len(target) > 300:
        raise CommandError("target is longer than 300 characters")
    return {"ref": target} if _REF_RE.match(target) else {"selector": target}


def _validate_browse_act(raw: dict[str, Any]) -> dict[str, Any]:
    """``browse_act`` args: open an input-capable tab, or act on one.

    Every op returns the page afterwards as ``after`` says: ``snapshot``
    (default: the outline with refs), ``text`` or ``none``.
    """
    op, clean = _browse_common(
        raw,
        "browse_act",
        BROWSE_ACT_OPS,
        {
            "url",
            "allowed_origins",
            "target",
            "ref",
            "selector",
            "value",
            "text",
            "key",
            "submit",
            "to",
            "ms",
            "after",
        },
    )
    after = str(raw.get("after") or "snapshot").strip().lower()
    if after not in BROWSE_AFTER:
        raise CommandError(f"after must be one of {', '.join(BROWSE_AFTER)}")
    clean["after"] = after
    submit = raw.get("submit") in (True, "true", "1", 1)

    def text_arg(name: str, *, limit: int = 2000) -> str:
        value = raw.get(name)
        if value is None or str(value) == "":
            raise CommandError(f"{op} needs {name}")
        text = str(value)
        if len(text) > limit:
            raise CommandError(f"{name} is longer than {limit} characters")
        return text

    if op == "open":
        clean["url"], host = _browse_url(raw.get("url"))
        clean["allowed_origins"] = _browse_origins(raw.get("allowed_origins"), host)
    elif op == "goto":
        clean["url"], _ = _browse_url(raw.get("url"))
    elif op == "click":
        clean.update(_browse_target(raw, op, required=True))
    elif op == "fill":
        clean.update(_browse_target(raw, op, required=True))
        clean["value"] = text_arg("value")
        clean["submit"] = submit
    elif op == "type":
        clean.update(_browse_target(raw, op, required=False))
        clean["text"] = text_arg("text")
        clean["submit"] = submit
    elif op == "press":
        clean.update(_browse_target(raw, op, required=False))
        clean["key"] = text_arg("key", limit=60)
    elif op == "select":
        clean.update(_browse_target(raw, op, required=True))
        clean["value"] = text_arg("value", limit=500)
    elif op == "scroll":
        to = str(raw.get("to") or "down").strip().lower()
        if to not in ("up", "down", "top", "bottom"):
            raise CommandError("to must be up, down, top or bottom")
        clean["to"] = to
    elif op == "wait":
        if raw.get("text") not in (None, ""):
            clean["text"] = text_arg("text", limit=300)
        clean["ms"] = _positive_int(str(raw.get("ms") or 2000), "ms", 15000)
    return clean


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SLUG_ARG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")


def _validate_browse_run(raw: dict[str, Any]) -> dict[str, Any]:
    """``browse_run`` args: run a stored recipe by slug and hash.

    ``dry_run`` runs a recipe that is not approved yet (someone is asking for
    it now); otherwise the device runs only a hash the user approved.
    """
    unknown = sorted(set(raw) - {"recipe", "sha256", "dry_run", "timeout_s", "max_chars"})
    if unknown:
        raise CommandError(f"Unexpected args for browse_run: {', '.join(unknown)}")
    recipe = str(raw.get("recipe") or "").strip()
    if not _SLUG_ARG_RE.match(recipe):
        raise CommandError("recipe must be a recipe slug (letters, digits, dashes)")
    sha = str(raw.get("sha256") or "").strip().lower()
    if not _SHA256_RE.match(sha):
        raise CommandError("sha256 must be the recipe's 64-character hash")
    clean: dict[str, Any] = {
        "recipe": recipe,
        "sha256": sha,
        "dry_run": raw.get("dry_run") in (True, "true", "1", 1),
        "timeout_s": _positive_int(str(raw.get("timeout_s") or 60), "timeout_s", 180),
    }
    if raw.get("max_chars") not in (None, ""):
        clean["max_chars"] = _positive_int(str(raw["max_chars"]), "max_chars", _BROWSE_MAX_CHARS)
    return clean


_SLOT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
FLOW_OPS = ("run", "open", "write", "click", "read", "ask", "close")


def _validate_browse_flow(raw: dict[str, Any]) -> dict[str, Any]:
    """``browse_flow`` args (pawn_server/core/browser/workflows.py).

    ``run`` / ``open`` take ``workflow``, ``sha256``, ``params`` (strings) and
    ``dry_run``; ``write`` / ``click`` / ``read`` take a ``tab`` from ``open``
    and a ``slot`` name (never a selector: selectors come from the approved
    note); ``close`` takes a ``tab``. ``ask`` (page agents) takes ``text``,
    ``params``, an optional ``tab`` to reuse, ``new_chat`` and ``wait_ms``.
    """
    allowed = {
        "op", "workflow", "sha256", "params", "dry_run", "tab", "slot", "text", "submit",
        "mode", "after_count", "wait_ms", "timeout_s", "new_chat",
    }  # fmt: skip
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise CommandError(f"Unexpected args for browse_flow: {', '.join(unknown)}")
    op = str(raw.get("op") or "").strip()
    if op not in FLOW_OPS:
        raise CommandError(f"op must be one of {', '.join(FLOW_OPS)}")
    clean: dict[str, Any] = {
        "op": op,
        "timeout_s": _positive_int(str(raw.get("timeout_s") or 60), "timeout_s", 180),
    }
    if op != "close":
        workflow = str(raw.get("workflow") or "").strip()
        if not _SLUG_ARG_RE.match(workflow):
            raise CommandError("workflow must be a recipe slug (letters, digits, dashes)")
        sha = str(raw.get("sha256") or "").strip().lower()
        if not _SHA256_RE.match(sha):
            raise CommandError("sha256 must be the workflow's 64-character hash")
        clean.update({"workflow": workflow, "sha256": sha})
    if op in ("run", "open", "ask"):
        params = raw.get("params") or {}
        if not isinstance(params, dict) or len(params) > 20:
            raise CommandError("params must be an object of at most 20 strings")
        clean_params: dict[str, str] = {}
        for key, value in params.items():
            if not _SLOT_NAME_RE.match(str(key)) or len(str(value)) > 4000:
                raise CommandError(
                    f"param {key!r} is not a short name with at most 4000 characters"
                )
            clean_params[str(key)] = str(value)
        clean["params"] = clean_params
        if op == "ask":
            text = str(raw.get("text") or "")
            if not text.strip() or len(text) > 4000:
                raise CommandError("ask needs text (at most 4000 characters)")
            clean["text"] = text
            clean["new_chat"] = raw.get("new_chat") in (True, "true", "1", 1)
            tab = str(raw.get("tab") or "").strip()
            if len(tab) > 64:
                raise CommandError("tab must be a tab id from an earlier open or ask")
            if tab:
                clean["tab"] = tab
            if raw.get("wait_ms") not in (None, ""):
                clean["wait_ms"] = _positive_int(str(raw["wait_ms"]), "wait_ms", 170000)
            return clean
        clean["dry_run"] = raw.get("dry_run") in (True, "true", "1", 1)
        return clean
    tab = str(raw.get("tab") or "").strip()
    if not tab or len(tab) > 64:
        raise CommandError(f"{op} needs the tab id that open returned")
    clean["tab"] = tab
    if op == "close":
        return clean
    slot = str(raw.get("slot") or "").strip()
    if not _SLOT_NAME_RE.match(slot):
        raise CommandError("slot must be a slot name from the workflow")
    clean["slot"] = slot
    if op == "write":
        text = str(raw.get("text") or "")
        if not text or len(text) > 4000:
            raise CommandError("write needs text (at most 4000 characters)")
        clean["text"] = text
        clean["submit"] = raw.get("submit") in (True, "true", "1", 1)
    if op == "read":
        mode = str(raw.get("mode") or "").strip()
        if mode and mode not in ("text", "last", "all", "stable"):
            raise CommandError("mode must be text, last, all or stable")
        if mode:
            clean["mode"] = mode
        if raw.get("after_count") not in (None, ""):
            clean["after_count"] = int(raw["after_count"])
        if raw.get("wait_ms") not in (None, ""):
            clean["wait_ms"] = _positive_int(str(raw["wait_ms"]), "wait_ms", 120000)
    return clean


DEMONSTRATE_OPS = ("record", "pick", "close")


def _validate_browse_demonstrate(raw: dict[str, Any]) -> dict[str, Any]:
    """``browse_demonstrate`` args (pawn_server/core/browser/demonstrate.py).

    ``record``: ``url``, ``allowed_origins``, ``message``, ``timeout_s`` (≤ 1800);
    ``pick``: ``tab``, ``prompt``, ``role`` (write|read|click|ready), ``timeout_s``
    (≤ 600); ``close``: ``tab``.
    """
    allowed = {"op", "url", "allowed_origins", "message", "timeout_s", "tab", "prompt", "role"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise CommandError(f"Unexpected args for browse_demonstrate: {', '.join(unknown)}")
    op = str(raw.get("op") or "").strip()
    if op not in DEMONSTRATE_OPS:
        raise CommandError(f"op must be one of {', '.join(DEMONSTRATE_OPS)}")
    clean: dict[str, Any] = {"op": op}
    if op == "record":
        clean["url"], host = _browse_url(raw.get("url"))
        clean["allowed_origins"] = _browse_origins(raw.get("allowed_origins"), host)
        clean["message"] = str(raw.get("message") or "")[:300]
        clean["timeout_s"] = _positive_int(str(raw.get("timeout_s") or 900), "timeout_s", 1800)
        return clean
    tab = str(raw.get("tab") or "").strip()
    if op == "pick" and not tab and raw.get("url"):
        # Mark areas on a fresh tab (editing a saved workflow).
        clean["url"], host = _browse_url(raw.get("url"))
        clean["allowed_origins"] = _browse_origins(raw.get("allowed_origins"), host)
    elif not tab or len(tab) > 64:
        raise CommandError(f"{op} needs the tab id that record returned")
    else:
        clean["tab"] = tab
    if op == "pick":
        role = str(raw.get("role") or "read")
        if role not in ("write", "read", "click", "ready"):
            raise CommandError("role must be write, read, click or ready")
        clean.update(
            role=role,
            prompt=str(raw.get("prompt") or "")[:200],
            timeout_s=_positive_int(str(raw.get("timeout_s") or 180), "timeout_s", 600),
        )
    return clean


MEDIA_OPS = ("pause", "resume", "stop", "next", "prev", "seek")
_MEDIA_MAX_QUEUE = 200
_TRACK_KEYS = (
    "item_id",
    "title",
    "kind",
    "collection",
    "artist",
    "album",
    "podcast",
    "cover_url",
    "seconds",
    "start_s",
    "url",
)


def _validate_media_play(raw: dict[str, Any]) -> dict[str, Any]:
    """``media_play`` args: ``{mode: replace|append, queue: [track…], say?}``.

    Each track is ``{item_id, title, url, kind?, collection?, artist?,
    album?, podcast?, cover_url?, seconds?, start_s?}``. ``url`` is a signed ``/v1/media/{id}?exp=&sig=``
    path (the assistant joins it to its server URL) or an absolute http(s)
    URL; the player fetches it without a token."""
    unknown = sorted(set(raw) - {"mode", "queue", "say"})
    if unknown:
        raise CommandError(f"Unexpected args for media_play: {', '.join(unknown)}")
    mode = str(raw.get("mode") or "replace")
    if mode not in ("replace", "append"):
        raise CommandError("mode must be replace or append")
    queue = raw.get("queue")
    if not isinstance(queue, list) or not queue:
        raise CommandError("queue must be a non-empty list of tracks")
    if len(queue) > _MEDIA_MAX_QUEUE:
        raise CommandError(f"queue is longer than {_MEDIA_MAX_QUEUE} tracks")
    tracks: list[dict[str, Any]] = []
    for n, track in enumerate(queue):
        if not isinstance(track, dict):
            raise CommandError(f"queue[{n}] must be an object")
        url = str(track.get("url") or "").strip()
        if not re.match(r"^(https?://|/v1/)", url) or len(url) > 2000:
            raise CommandError(f"queue[{n}].url must be an http(s) URL or a /v1/ path")
        item_id = str(track.get("item_id") or "").strip()
        if not item_id or len(item_id) > 64:
            raise CommandError(f"queue[{n}].item_id is required")
        clean = {k: track[k] for k in _TRACK_KEYS if track.get(k) not in (None, "")}
        clean["url"], clean["item_id"] = url, item_id
        clean["title"] = str(track.get("title") or item_id)[:300]
        for key in ("seconds", "start_s"):
            if key in clean:
                try:
                    clean[key] = max(0.0, float(clean[key]))
                except (TypeError, ValueError) as exc:
                    raise CommandError(f"queue[{n}].{key} must be a number") from exc
        for key in ("kind", "collection", "artist", "album", "podcast"):
            if key in clean:
                clean[key] = str(clean[key])[:200]
        if not re.match(r"^(https?://|/v1/)", str(clean.get("cover_url") or "/v1/")):
            clean.pop("cover_url")
        tracks.append(clean)
    out: dict[str, Any] = {"mode": mode, "queue": tracks}
    say = str(raw.get("say") or "").strip()
    if say:
        out["say"] = say[:500]
    return out


def _validate_media_control(raw: dict[str, Any]) -> dict[str, Any]:
    """``media_control`` args: ``{op, seconds?}`` (``seconds`` for ``seek``,
    relative when it has a sign: ``"+30"``, ``"-15"``)."""
    unknown = sorted(set(raw) - {"op", "seconds"})
    if unknown:
        raise CommandError(f"Unexpected args for media_control: {', '.join(unknown)}")
    op = str(raw.get("op") or "").strip()
    if op not in MEDIA_OPS:
        raise CommandError(f"op must be one of {', '.join(MEDIA_OPS)}")
    out: dict[str, Any] = {"op": op}
    if op == "seek":
        text = str(raw.get("seconds") or "").strip()
        if not re.match(r"^[+-]?\d+(\.\d+)?$", text):
            raise CommandError("seek needs seconds (absolute, or +N / -N)")
        out["seconds"] = text
    return out


_BRIEF_LISTS = {"attendees": 40, "topics": 12, "commitments": 12}
_BRIEF_TEXTS = {"event_id": 200, "start": 40, "end": 40, "prep": 6000}


def _validate_call_brief(raw: dict[str, Any]) -> dict[str, Any]:
    """``call_brief`` args: ``{title, start, event_id?, end?, minutes?,
    attendees?, topics?, commitments?, prep?, join_url?}``.

    Texts are cut rather than refused: a long prep must not cost the ping."""
    known = {"title", "minutes", "join_url", *_BRIEF_LISTS, *_BRIEF_TEXTS}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise CommandError(f"Unexpected args for call_brief: {', '.join(unknown)}")
    title, start = str(raw.get("title") or "").strip(), str(raw.get("start") or "").strip()
    if not title or not start:
        raise CommandError("call_brief needs title and start")
    try:
        minutes = max(0, int(raw.get("minutes") or 0))
    except (TypeError, ValueError) as exc:
        raise CommandError("minutes must be a number") from exc
    out: dict[str, Any] = {"title": title[:300], "minutes": minutes}
    for key, limit in _BRIEF_TEXTS.items():
        text = str(raw.get(key) or "").strip()
        if text:
            out[key] = text[:limit]
    for key, limit in _BRIEF_LISTS.items():
        value = raw.get(key) or []
        if not isinstance(value, list):
            raise CommandError(f"{key} must be a list")
        items = [str(v).strip()[:300] for v in value if str(v).strip()][:limit]
        if items:
            out[key] = items
    url = str(raw.get("join_url") or "").strip()
    if re.match(r"^https?://", url) and len(url) <= 2000:
        out["join_url"] = url
    return out


_JSON_VALIDATORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "call_brief": _validate_call_brief,
    "media_play": _validate_media_play,
    "media_control": _validate_media_control,
    "browse_read": _validate_browse_read,
    "browse_act": _validate_browse_act,
    "browse_run": _validate_browse_run,
    "browse_flow": _validate_browse_flow,
    "browse_demonstrate": _validate_browse_demonstrate,
    "connector": lambda raw: _validate_connector(raw),
}


def _validate_connector(raw: dict[str, Any]) -> dict[str, Any]:
    from pawn_server.core.connectors import ConnectorError, validate_call  # noqa: PLC0415

    try:
        return validate_call(raw)
    except ConnectorError as exc:
        raise CommandError(str(exc)) from exc


def validate_args(tool: str, args: Optional[dict[str, Any]]) -> dict[str, Any]:
    spec = TOOLS.get(tool)
    if spec is None:
        raise CommandError(f"Unknown phone tool {tool!r}")
    raw = args or {}
    if not isinstance(raw, dict):
        raise CommandError("args must be an object")
    if spec.json_args:
        return _JSON_VALIDATORS[tool](raw)
    allowed = set(spec.required) | set(spec.optional)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise CommandError(f"Unexpected args for {tool}: {', '.join(unknown)}")
    clean: dict[str, str] = {}
    for key in allowed:
        value = raw.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if len(text) > spec.max_len:
            raise CommandError(f"{key} is longer than {spec.max_len} characters")
        if text:
            clean[key] = text
    missing = [key for key in spec.required if key not in clean]
    if missing:
        raise CommandError(f"Missing args for {tool}: {', '.join(missing)}")
    if tool == "timer_set":
        clean["seconds"] = str(_positive_int(clean["seconds"], "seconds", _MAX_TIMER_S))
    if tool == "access_approve":
        clean["minutes"] = str(_positive_int(clean["minutes"], "minutes", 24 * 60))
    return clean


def _positive_int(raw: str, key: str, limit: int) -> int:
    try:
        value = int(float(raw))
    except ValueError as exc:
        raise CommandError(f"{key} must be a number") from exc
    if value <= 0 or value > limit:
        raise CommandError(f"{key} must be between 1 and {limit}")
    return value


def command_view(row: DeviceCommand) -> dict[str, Any]:
    spec = TOOLS.get(row.tool)
    return {
        "id": row.id,
        "tool": row.tool,
        "args": dict(row.args or {}),
        "action": bool(spec and spec.action),
        "status": row.status,
        "result": row.result,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
    }


def _is_fresh(row: Device, fresh_s: float, now: datetime) -> bool:
    if row.presence_at is None:
        return False
    state = str((row.presence or {}).get("state") or "active")
    return state != "away" and (now - row.presence_at).total_seconds() <= fresh_s


def pick_auto(rows: list[Device], *, tool: str = "", fresh_s: float = 600.0) -> Optional[Device]:
    """The device the user is most likely near that can run *tool*.

    Order: a fresh ``active`` presence, then a fresh ``idle`` one (newest
    report first), then the most recently seen device.
    """
    able = [row for row in rows if not tool or tool in (row.capabilities or [])]
    if not able:
        return None
    now = _now()
    fresh = [row for row in able if _is_fresh(row, fresh_s, now)]
    if fresh:

        def rank(row: Device) -> tuple[int, datetime]:
            state = str((row.presence or {}).get("state") or "active")
            return (1 if state == "active" else 0, row.presence_at or datetime.min)

        return max(fresh, key=rank)
    return max(able, key=lambda row: row.last_seen or row.created_at or datetime.min)


def resolve_device(
    dsn: str,
    device: str = "",
    *,
    tool: str = "",
    fresh_s: float = 600.0,
    kind: str = "",
) -> Device:
    """Pick a device by id/name; with one device registered, *device* may be empty.

    ``device="auto"`` picks by presence among the devices offering *tool*
    (see :func:`pick_auto`). *kind* narrows the candidates when *device* is
    empty or ``auto`` (``phone_*`` tools pass ``kind="phone"``).
    """
    with _get_session(dsn) as db:
        rows = list(db.scalars(select(Device).order_by(Device.created_at)).all())
        for row in rows:
            db.expunge(row)
    # An e-reader is no assistant: it must not make "the only device" ambiguous.
    rows = [row for row in rows if row.kind != "reader"]
    if kind and device in ("", "auto"):
        rows = [row for row in rows if (row.kind or "phone") == kind]
    if not rows:
        raise CommandError(
            "No assistant is registered with pawn-server (phone bridge is off).", status_code=404
        )
    if device == "auto":
        # Tor is only used when asked for (browser/routing.py).
        rows = [row for row in rows if row.platform != "pawn-tor"]
        picked = pick_auto(rows, tool=tool, fresh_s=fresh_s)
        if picked is None:
            raise CommandError(f"No registered assistant offers {tool}.", status_code=404)
        return picked
    if device:
        matches = [row for row in rows if device in (row.id, row.name)]
        if not matches:
            raise CommandError(f"Unknown device {device!r}", status_code=404)
        return matches[0]
    rows = [row for row in rows if row.platform != "pawn-tor"] or rows
    if len(rows) > 1:
        names = ", ".join(row.name for row in rows)
        raise CommandError(f"Several devices are registered ({names}); pass --device NAME or auto")
    return rows[0]


def send_push(endpoint: str, *, timeout: float = 10.0) -> Optional[str]:
    """POST the wake-up to a UnifiedPush endpoint. Returns an error string or None."""
    request = urllib.request.Request(
        endpoint,
        data=PUSH_BODY,
        headers={"Content-Type": "application/json", "TTL": "60", "Urgency": "high"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status >= 300:
                return f"push endpoint returned {response.status}"
    except (urllib.error.URLError, OSError) as exc:
        return f"push failed: {exc}"
    return None


def create_command(
    dsn: str, device: Device, tool: str, args: dict[str, Any], *, ttl_s: float
) -> str:
    if tool not in (device.capabilities or []):
        raise CommandError(
            f"The {device.kind or 'phone'} '{device.name}' does not offer {tool} "
            "(turn it on in the assistant's settings)."
        )
    command_id = uuid.uuid4().hex
    now = _now()
    with _get_session(dsn) as db:
        db.add(
            DeviceCommand(
                id=command_id,
                device_id=device.id,
                tool=tool,
                args=args,
                status="pending",
                created_at=now,
                expires_at=now + timedelta(seconds=ttl_s),
            )
        )
    return command_id


def queue_command(
    dsn: str,
    tool: str,
    args: Optional[dict[str, Any]] = None,
    *,
    device: str = "",
    ttl_s: float = 45.0,
    fresh_s: float = 600.0,
    kind: str = "",
    push: Optional[Callable[[str], Optional[str]]] = None,
) -> tuple[Device, str, Optional[str]]:
    """Insert a command and wake the device. Returns ``(device, command_id, push_error)``.

    Desktops (``kind="desktop"``) hold ``GET …/commands/stream`` open, so they
    need no push; phones need a UnifiedPush endpoint.
    """
    clean = validate_args(tool, args)
    target = resolve_device(dsn, device, tool=tool, fresh_s=fresh_s, kind=kind)
    streamed = (target.kind or "phone") == "desktop"
    if not streamed and not target.unifiedpush_endpoint:
        raise CommandError(
            f"The phone '{target.name}' has no push channel yet "
            "(install a UnifiedPush distributor such as ntfy on the phone)."
        )
    command_id = create_command(dsn, target, tool, clean, ttl_s=ttl_s)
    error: Optional[str] = None
    if target.unifiedpush_endpoint:
        error = (push or send_push)(target.unifiedpush_endpoint)
        if error and not streamed:
            logger.warning("phone bridge: %s for device %s", error, target.id)
        elif error:
            error = None  # the stream delivers it anyway
    return target, command_id, error


def run_command(
    dsn: str,
    tool: str,
    args: Optional[dict[str, Any]] = None,
    *,
    device: str = "",
    timeout_s: float = 45.0,
    poll_s: float = 0.5,
    fresh_s: float = 600.0,
    kind: str = "",
    push: Optional[Callable[[str], Optional[str]]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Queue *tool* on the device, wake it, wait for the answer.

    Returns the command view; ``status`` is one of ``ok`` / ``denied`` /
    ``error`` / ``expired`` / ``delivered`` (device took it but did not answer
    in time — an action may still complete on the phone).
    """
    target, command_id, error = queue_command(
        dsn, tool, args, device=device, ttl_s=timeout_s, fresh_s=fresh_s, kind=kind, push=push
    )
    deadline = time.monotonic() + timeout_s
    while True:
        with _get_session(dsn) as db:
            row = db.get(DeviceCommand, command_id)
            assert row is not None
            if row.status in FINAL:
                return {**command_view(row), "device": target.name}
            if time.monotonic() >= deadline:
                if row.status == "pending":
                    row.status = "expired"
                    row.completed_at = _now()
                    if error:
                        row.result = {"message": error}
                return {**command_view(row), "device": target.name}
        sleep(poll_s)


def get_command(dsn: str, command_id: str) -> Optional[dict[str, Any]]:
    with _get_session(dsn) as db:
        row = db.get(DeviceCommand, command_id)
        if row is None:
            return None
        if row.status == "pending" and row.expires_at and row.expires_at < _now():
            row.status = "expired"
            row.completed_at = _now()
        return command_view(row)


def withdraw_command(dsn: str, command_id: str) -> bool:
    """Expire a command nobody took yet, so it cannot run later.

    Returns False when it was no longer pending (a device already has it).
    """
    with _get_session(dsn) as db:
        result = db.execute(
            update(DeviceCommand)
            .where(DeviceCommand.id == command_id, DeviceCommand.status == "pending")
            .values(status="expired", completed_at=_now())
        )
        return bool(result.rowcount)


def list_commands(dsn: str, device_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(DeviceCommand)
            .where(DeviceCommand.device_id == device_id)
            .order_by(DeviceCommand.created_at.desc())
            .limit(max(1, min(limit, 200)))
        ).all()
        return [command_view(row) for row in rows]


# ── Phone side ────────────────────────────────────────────────────────────────


def expire_stale(dsn: str, device_id: str) -> int:
    now = _now()
    with _get_session(dsn) as db:
        rows = db.scalars(
            select(DeviceCommand).where(
                DeviceCommand.device_id == device_id,
                DeviceCommand.status == "pending",
                DeviceCommand.expires_at < now,
            )
        ).all()
        for row in rows:
            row.status = "expired"
            row.completed_at = now
        return len(rows)


def take_pending(dsn: str, device_id: str) -> list[dict[str, Any]]:
    """Hand the phone its unexpired pending commands, marking them delivered."""
    expire_stale(dsn, device_id)
    with _get_session(dsn) as db:
        device = db.get(Device, device_id)
        now = _now()
        # The desktop stream polls every second: only refresh last_seen now and then.
        if device is not None and (
            device.last_seen is None or (now - device.last_seen).total_seconds() >= 30
        ):
            device.last_seen = now
        rows = db.scalars(
            select(DeviceCommand)
            .where(DeviceCommand.device_id == device_id, DeviceCommand.status == "pending")
            .order_by(DeviceCommand.created_at)
        ).all()
        for row in rows:
            row.status = "delivered"
        return [command_view(row) for row in rows]


def post_result(
    dsn: str,
    device_id: str,
    command_id: str,
    *,
    status: str,
    result: Optional[dict[str, Any]] = None,
    message: str = "",
) -> dict[str, Any]:
    if status not in ("ok", "denied", "error"):
        raise CommandError("status must be ok, denied or error")
    payload = dict(result or {})
    if message:
        payload["message"] = str(message)[:1000]
    size = len(json.dumps(payload, default=str))
    with _get_session(dsn) as db:
        row = db.get(DeviceCommand, command_id)
        if row is None or row.device_id != device_id:
            raise CommandError("Unknown command", status_code=404)
        spec = TOOLS.get(row.tool)
        if size > (spec.result_max if spec else _RESULT_MAX):
            raise CommandError("result is too large", status_code=413)
        if row.status in FINAL:
            raise CommandError(f"Command already {row.status}", status_code=409)
        row.status = status
        row.result = payload
        row.completed_at = _now()
        return command_view(row)


def post_progress(dsn: str, device_id: str, command_id: str, result: dict[str, Any]) -> None:
    """Interim result of a long command (status stays ``delivered``): e.g. the
    tab a Watch me recording opened, for the portal to show it."""
    with _get_session(dsn) as db:
        row = db.get(DeviceCommand, command_id)
        if row is None or row.device_id != device_id:
            raise CommandError("Unknown command", status_code=404)
        if row.status in FINAL:
            raise CommandError(f"Command already {row.status}", status_code=409)
        row.result = dict(result)


# ── Agent-facing text ─────────────────────────────────────────────────────────


def describe(view: dict[str, Any]) -> str:
    """Readable observation for the model."""
    tool, status = view["tool"], view["status"]
    if tool == "connector":
        from pawn_server.core.connectors import describe_view  # noqa: PLC0415

        return describe_view(view)
    if tool.startswith("browse_"):
        from pawn_server.core.browser.commands import describe_browse  # noqa: PLC0415

        return describe_browse(view)
    result = view.get("result") or {}
    note = result.get("message") or ""
    if status == "ok":
        if tool == "location_now":
            acc = result.get("accuracy_m")
            acc_txt = f" ±{int(acc)}m" if isinstance(acc, (int, float)) else ""
            place = f" ({result['place']})" if result.get("place") else ""
            when = f" at {result['ts']}" if result.get("ts") else ""
            return f"Phone location: {result.get('lat')},{result.get('lon')}{acc_txt}{place}{when}"
        if tool == "status_now":
            bits = [f"{k} {v}" for k, v in result.items() if k != "message" and v not in (None, "")]
            return "Phone status: " + (", ".join(bits) or "no data")
        if tool == "sms_send":
            return f"SMS sent to {view['args'].get('to')}."
        if tool == "notify":
            return f"Notification shown on {view.get('device') or 'the device'}."
        if tool == "speak":
            return f"Said aloud on {view.get('device') or 'the assistant'}."
        if tool == "timer_set":
            label = view["args"].get("label")
            return (
                f"Timer of {view['args'].get('seconds')} s started on {view.get('device') or 'the assistant'}"
                + (f" ({label})." if label else ".")
            )
        if tool == "access_approve":
            return "Access approved on the phone."
        return f"{tool}: " + json.dumps(result, ensure_ascii=False)
    if status == "denied":
        return f"The user declined {tool} on the phone." + (f" ({note})" if note else "")
    if status == "error":
        return f"Error: the phone could not run {tool}: {note or 'unknown error'}"
    if status == "delivered":
        tail = " It may still complete on the phone." if TOOLS[tool].action else ""
        return f"The phone received {tool} but did not answer in time.{tail}"
    return "Error: the device did not answer (it may be offline or its push channel is down)." + (
        f" ({note})" if note else ""
    )
