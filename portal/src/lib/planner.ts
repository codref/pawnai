// Clock math for the Day and Week grids. Stamps from the planner are local
// (YYYY-MM-DDTHH:MM) and date-only values are all-day.

const DAY_MINUTES = 24 * 60;
const BATCH_FLOOR_S = 30;
const BATCH_FRACTION = 0.25;

export interface GridItem {
  id: string;
  kind: "event" | "session";
  start: number;
  end: number;
  draggable: boolean;
  /** Minutes of focus time drawn above the card. 0 hides the band. */
  focusBefore: number;
}

export interface AllDayChip {
  id: string;
  title: string;
}

export interface DayColumn {
  date: string;
  label: string;
  today: boolean;
  items: GridItem[];
  allDay: AllDayChip[];
}

export interface RecordingClock {
  start?: string | null;
  end?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  duration_seconds?: number | null;
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

export function todayISO(now = new Date()): string {
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

export function addDays(iso: string, days: number): string {
  const date = new Date(`${iso.slice(0, 10)}T12:00:00`);
  date.setDate(date.getDate() + days);
  return todayISO(date);
}

/** Monday of the week that contains *iso*. */
export function startOfWeek(iso: string): string {
  const date = new Date(`${iso.slice(0, 10)}T12:00:00`);
  const day = date.getDay();
  const delta = day === 0 ? -6 : 1 - day;
  date.setDate(date.getDate() + delta);
  return todayISO(date);
}

export function dayHeading(iso: string): string {
  const date = new Date(`${iso.slice(0, 10)}T12:00:00`);
  return date.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

export function columnLabel(iso: string): string {
  const date = new Date(`${iso.slice(0, 10)}T12:00:00`);
  return date.toLocaleDateString(undefined, { weekday: "short", day: "numeric" });
}

/** Minutes from local midnight, or null for a date-only / empty stamp. */
export function minutesOf(value: string | null | undefined): number | null {
  const raw = (value || "").trim();
  if (!raw || raw.length <= 10) return null;
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) return null;
  return date.getHours() * 60 + date.getMinutes();
}

export function clockOf(minutes: number): string {
  const clamped = Math.min(DAY_MINUTES, Math.max(0, Math.round(minutes)));
  return `${pad(Math.floor(clamped / 60) % 24)}:${pad(clamped % 60)}`;
}

export function rangeLabel(start: number, end: number): string {
  return `${clockOf(start)}–${clockOf(end)}`;
}

/** Local stamp the planner stores (`YYYY-MM-DDTHH:MM:SS`). */
export function stampAt(date: string, minutes: number): string {
  return `${date.slice(0, 10)}T${clockOf(minutes)}:00`;
}

function parseInstant(value: string | null | undefined): Date | null {
  const raw = (value || "").trim();
  if (!raw) return null;
  const date = new Date(raw);
  return Number.isNaN(date.getTime()) ? null : date;
}

/**
 * Wall-clock recording span. A one-shot upload writes every segment at the
 * end, so the recording started `duration` before the latest stamp. Chunked
 * recorders write the first chunk near the start.
 */
export function recordingSpan(session: RecordingClock): { start: Date; end: Date } | null {
  const explicit = parseInstant(session.start);
  if (explicit) {
    return { start: explicit, end: parseInstant(session.end) ?? explicit };
  }
  const created = parseInstant(session.created_at);
  if (!created) return null;
  const updated = parseInstant(session.updated_at) ?? created;
  const duration = Math.max(0, Number(session.duration_seconds) || 0);
  const wall = Math.abs(updated.getTime() - created.getTime()) / 1000;
  const batch = wall < Math.max(BATCH_FLOOR_S, duration * BATCH_FRACTION);
  if (batch) return { start: new Date(updated.getTime() - duration * 1000), end: updated };
  return { start: created, end: new Date(created.getTime() + duration * 1000) };
}

/** Minutes of *instant* on *date*. A span that crosses midnight is clipped. */
export function minutesOn(date: string, instant: Date): number {
  const local = todayISO(instant);
  if (local < date) return 0;
  if (local > date) return DAY_MINUTES;
  return instant.getHours() * 60 + instant.getMinutes();
}
