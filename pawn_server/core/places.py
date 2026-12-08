"""Places: maps over what sensor recording on the phone pushed (``trace`` / ``place`` events).

Owns: turning stored trace windows and place marks into map data (path segments,
marks, a time-spent heat grid, totals) and the ``pawn-block`` map fence that chats
render. Does not own: ingest (devices.py) or the agent-facing CLI (phone_impl.py).

A map block refers to a time range instead of carrying coordinates, so a chat that
shows a day of movement stays small and the data follows retention:

    ```pawn-block
    {"type": "map", "title": "Today", "device": "<id>", "trace": {"from": "...", "to": "..."},
     "points": [{"lat": 45.07, "lon": 7.67, "label": "Car", "kind": "parking"}]}
    ```

Clients fetch ``GET /v1/devices/{id}/places?from=&to=`` for the trace (the portal
with the shared token, the phone with its own device token).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select

from pawn_agent.utils.db import PhoneEvent, _get_session

DEFAULT_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
DEFAULT_ATTRIBUTION = "© OpenStreetMap contributors"
_MAX_PATH_POINTS = 5000
_SEGMENT_GAP_S = 20 * 60
_CELL_M = 150.0
_MAX_MARKS = 50


def tiles(cfg: Any) -> dict[str, str]:
    """The tile template and attribution maps should use (``devices.map_*``)."""
    d = getattr(cfg, "devices", None)
    return {
        "url": str(getattr(d, "map_tile_url", "") or DEFAULT_TILE_URL),
        "attribution": str(getattr(d, "map_attribution", "") or DEFAULT_ATTRIBUTION),
    }


def _ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _iso(ts: datetime) -> str:
    return ts.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _thin(points: list, limit: int) -> list:
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def mark_view(row: PhoneEvent) -> Optional[dict[str, Any]]:
    p = row.payload or {}
    lat, lon = _num(p.get("lat")), _num(p.get("lon"))
    if lat is None or lon is None:
        return None
    kind = str(p.get("kind") or "place")
    return {
        "lat": lat,
        "lon": lon,
        "kind": "parking" if kind == "parking" else "place",
        "label": p.get("label") or ("Parking" if kind == "parking" else "Place"),
        "address": p.get("address") or None,
        "auto": bool(p.get("auto")),
        "accuracy_m": _num(p.get("accuracy_m")),
        "ts": _iso(row.ts),
    }


def places_view(
    cfg: Any,
    device_id: str,
    since: Optional[datetime],
    until: Optional[datetime],
    *,
    trace: bool = True,
) -> dict[str, Any]:
    """Map data for one device. Without a range: the latest marks only (and the tiles)."""
    with _get_session(cfg.db_dsn) as db:
        marks_q = select(PhoneEvent).where(PhoneEvent.device_id == device_id, PhoneEvent.kind == "place")
        if since is not None:
            marks_q = marks_q.where(PhoneEvent.ts >= since)
        if until is not None:
            marks_q = marks_q.where(PhoneEvent.ts <= until)
        mark_rows = list(db.scalars(marks_q.order_by(PhoneEvent.ts.desc()).limit(_MAX_MARKS)).all())
        trace_rows: list[PhoneEvent] = []
        if trace and since is not None:
            q = select(PhoneEvent).where(
                PhoneEvent.device_id == device_id, PhoneEvent.kind == "trace", PhoneEvent.ts >= since
            )
            if until is not None:
                q = q.where(PhoneEvent.ts <= until)
            trace_rows = list(db.scalars(q.order_by(PhoneEvent.ts)).all())
        marks = [m for m in (mark_view(r) for r in mark_rows) if m]
        out = summarize_traces([(r.ts, r.payload or {}) for r in trace_rows])

    return {
        "device": device_id,
        "from": _iso(since) if since else None,
        "to": _iso(until) if until else None,
        "tiles": tiles(cfg),
        "marks": marks,
        **out,
    }


def summarize_traces(rows: list[tuple[datetime, dict[str, Any]]]) -> dict[str, Any]:
    """Path segments ([[lat, lon, ts_ms], …] per continuous stretch), heat cells, totals."""
    segments: list[list[list[float]]] = []
    heat: dict[tuple[int, int], float] = {}
    totals = {"windows": 0, "distance_m": 0.0, "steps": 0, "still_s": 0, "walking_s": 0, "vehicle_s": 0}
    last_end: Optional[int] = None
    lat0: Optional[float] = None
    for ts, p in rows:
        totals["windows"] += 1
        totals["distance_m"] += _num(p.get("distance_m")) or 0.0
        totals["steps"] += int(_num(p.get("steps")) or 0)
        motion = p.get("motion") if isinstance(p.get("motion"), dict) else {}
        for state in ("still", "walking", "vehicle"):
            totals[f"{state}_s"] += int(_num(motion.get(state)) or 0)
        start = _ms(ts)
        window_s = _num(p.get("window_s")) or 900.0
        path = [
            (lat, lon)
            for pt in (p.get("path") or [])
            if isinstance(pt, list) and len(pt) >= 2
            for lat, lon in [(_num(pt[0]), _num(pt[1]))]
            if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
        ]
        if not path:
            continue
        if last_end is None or start - last_end > _SEGMENT_GAP_S * 1000:
            segments.append([])
        last_end = start + int(window_s * 1000)
        step = window_s * 1000 / len(path)
        for i, (lat, lon) in enumerate(path):
            segments[-1].append([lat, lon, start + int(i * step)])
        # Time spent: each window's seconds shared out over its points.
        if lat0 is None:
            lat0 = path[0][0]
        d_lat = _CELL_M / 111_320.0
        d_lon = _CELL_M / (111_320.0 * max(0.01, math.cos(math.radians(lat0))))
        share = window_s / 60.0 / len(path)
        for lat, lon in path:
            key = (math.floor(lat / d_lat), math.floor(lon / d_lon))
            heat[key] = heat.get(key, 0.0) + share

    total = sum(len(s) for s in segments)
    if total > _MAX_PATH_POINTS:
        segments = [_thin(s, max(2, len(s) * _MAX_PATH_POINTS // total)) for s in segments]
    cells: list[dict[str, float]] = []
    if heat and lat0 is not None:
        d_lat = _CELL_M / 111_320.0
        d_lon = _CELL_M / (111_320.0 * max(0.01, math.cos(math.radians(lat0))))
        cells = [
            {"lat": round((i + 0.5) * d_lat, 6), "lon": round((j + 0.5) * d_lon, 6), "minutes": round(w, 1)}
            for (i, j), w in sorted(heat.items(), key=lambda kv: -kv[1])
        ]
    totals["distance_m"] = round(totals["distance_m"])
    return {"path": segments, "heat": cells, "heat_cell_m": _CELL_M, "totals": totals}


def map_block(
    *,
    device_id: str,
    title: str = "",
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    points: Optional[list[dict[str, Any]]] = None,
) -> str:
    """A ``pawn-block`` map fence (compact JSON) ready to paste into an answer."""
    spec: dict[str, Any] = {"type": "map"}
    if title:
        spec["title"] = title
    spec["device"] = device_id
    if since is not None:
        spec["trace"] = {"from": _iso(since), "to": _iso(until) if until else None}
    if points:
        spec["points"] = [
            {k: v for k, v in pt.items() if k in ("lat", "lon", "label", "kind") and v is not None}
            for pt in points[:20]
        ]
    return "```pawn-block\n" + json.dumps(spec, ensure_ascii=False, separators=(",", ":")) + "\n```"
