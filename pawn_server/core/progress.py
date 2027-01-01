"""Bridge sallm Tracer progress events into asyncio streams (SSE endpoints)."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

#: Every SSE response sends these. nginx buffers proxied replies by default, so
#: without ``X-Accel-Buffering`` neither progress nor keep-alives reach the
#: client and a long turn looks like a dead server.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def describe_progress(kind: str, attrs: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Short human label for a Tracer event, or ``None`` to skip it."""
    attrs = attrs or {}
    if kind == "turn.start":
        return "Working…"
    if kind == "control":
        skill = str(attrs.get("sallm.control.skill") or "").strip()
        return f"Using skill {skill}…" if skill else None
    if kind in ("fallback", "tool_start"):
        return str(attrs.get("text") or "").strip() or None
    if kind == "step_limit":
        which = str(attrs.get("sallm.step_limit.kind") or "")
        steps = attrs.get("sallm.step_limit.steps")
        limit = attrs.get("sallm.step_limit.limit")
        if which == "soft":
            return f"Still working after {steps} tool steps (hard stop at {limit})…"
        if which == "hard":
            return f"Reached the step limit ({limit}); wrapping up…"
        return None
    if kind == "tool":
        name = str(attrs.get("gen_ai.tool.name") or "").strip() or "tool"
        return f"Ran {name}"
    return None


ProgressCallback = Callable[[str, dict[str, Any]], None]


async def stream_turn(
    run: Callable[[ProgressCallback], Awaitable[Any]],
    *,
    keepalive_seconds: float = 10.0,
) -> AsyncIterator[tuple[str, Any]]:
    """Run ``run(on_progress)`` and yield ``(event, data)`` tuples.

    Events: ``progress`` (dict with ``kind`` / ``text``), ``keepalive`` (None),
    then exactly one of ``result`` (the awaited value) or ``error`` (str).
    ``on_progress`` is called from the agent worker thread.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def on_progress(kind: str, attrs: dict[str, Any]) -> None:
        text = describe_progress(kind, attrs)
        if text:
            loop.call_soon_threadsafe(queue.put_nowait, {"kind": kind, "text": text})

    task = asyncio.ensure_future(run(on_progress))
    getter: Optional[asyncio.Future[dict[str, Any]]] = None
    try:
        while True:
            if getter is None:
                getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait(
                {task, getter},
                timeout=keepalive_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if getter in done:
                yield "progress", getter.result()
                getter = None
                continue
            if task in done:
                break
            yield "keepalive", None
        getter.cancel()
        getter = None
        while not queue.empty():
            yield "progress", queue.get_nowait()
        exc = task.exception()
        if exc is not None:
            yield "error", str(exc)
        else:
            yield "result", task.result()
    finally:
        if getter is not None:
            getter.cancel()
