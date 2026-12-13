// Trail tool tab helpers: the browsing history recorded by the browser
// companion, as a day-by-day timeline (one row per page per day).

import type { TrailPage, TrailVisit } from "@/api/types";
import { parseIso } from "@/lib/time";

export interface TrailRow {
  page: TrailPage;
  /** Latest visit that day. */
  at: string;
  /** Visits to the page that day. */
  count: number;
  /** Seconds in front that day. */
  dwell: number;
}

export interface TrailDay {
  /** Local YYYY-MM-DD. */
  key: string;
  /** Start of the local day, ISO. */
  start: string;
  rows: TrailRow[];
  visits: number;
}

export type TrailSpan = "today" | "week" | "month" | "all";

function localKey(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

export function startOfLocalDay(t: number | Date): Date {
  const d = new Date(t);
  d.setHours(0, 0, 0, 0);
  return d;
}

/** [from, to) of a span, as ISO (local days). `all` has no bounds. */
export function spanRange(span: TrailSpan, now = Date.now()): { from?: string; to?: string } {
  if (span === "all") return {};
  const days = span === "today" ? 0 : span === "week" ? 6 : 29;
  const start = startOfLocalDay(now);
  start.setDate(start.getDate() - days);
  return { from: start.toISOString() };
}

/** Visits (newest first) → local days → one row per page, newest first. */
export function groupVisits(visits: TrailVisit[]): TrailDay[] {
  const days = new Map<string, TrailDay & { byPage: Map<string, TrailRow> }>();
  for (const v of visits) {
    const t = parseIso(v.visited_at);
    if (Number.isNaN(t)) continue;
    const start = startOfLocalDay(t);
    const key = localKey(start);
    let day = days.get(key);
    if (!day) {
      day = { key, start: start.toISOString(), rows: [], visits: 0, byPage: new Map() };
      days.set(key, day);
    }
    day.visits += 1;
    const row = day.byPage.get(v.page.id);
    if (row) {
      row.count += 1;
      row.dwell += v.dwell_s;
      if (parseIso(v.visited_at) > parseIso(row.at)) row.at = v.visited_at;
    } else {
      const fresh = { page: v.page, at: v.visited_at, count: 1, dwell: v.dwell_s };
      day.byPage.set(v.page.id, fresh);
      day.rows.push(fresh);
    }
  }
  return [...days.values()]
    .sort((a, b) => (a.key < b.key ? 1 : -1))
    .map(({ byPage: _drop, ...day }) => ({
      ...day,
      rows: day.rows.sort((a, b) => parseIso(b.at) - parseIso(a.at)),
    }));
}

/** "Today", "Yesterday", or "Mon 3 Dec". */
export function dayTitle(key: string, now = Date.now()): string {
  const today = localKey(startOfLocalDay(now));
  const y = startOfLocalDay(now);
  y.setDate(y.getDate() - 1);
  if (key === today) return "Today";
  if (key === localKey(y)) return "Yesterday";
  const [yy, mm, dd] = key.split("-").map(Number);
  return new Date(yy, mm - 1, dd).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

/** 45s, 3 min, 1 h 20. */
export function dwellLabel(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))}s`;
  const m = Math.round(seconds / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  const rest = m % 60;
  return rest ? `${h} h ${rest}` : `${h} h`;
}

export function clockLabel(iso: string): string {
  const t = parseIso(iso);
  return Number.isNaN(t) ? "" : new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}
