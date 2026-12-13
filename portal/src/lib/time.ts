export function parseIso(iso: string | null | undefined): number {
  if (!iso) return NaN;
  return Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + "Z");
}

/** Compact age: now, 5m, 3h, 2d, 3w, 5mo, 2y. */
export function relativeTime(iso: string | null | undefined): string {
  const t = parseIso(iso);
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, Math.round((Date.now() - t) / 1000));
  if (s < 60) return "now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h`;
  const d = Math.round(h / 24);
  if (d < 14) return `${d}d`;
  if (d < 60) return `${Math.round(d / 7)}w`;
  if (d < 365) return `${Math.round(d / 30)}mo`;
  return `${Math.round(d / 365)}y`;
}

/** Full local timestamp for tooltips. */
export function fullTime(iso: string | null | undefined): string {
  const t = parseIso(iso);
  return Number.isNaN(t) ? "" : new Date(t).toLocaleString();
}

/** Local calendar day of a timestamp ("2026-12-14"), for grouping. */
export function dayKey(iso: string | null | undefined): string {
  const t = parseIso(iso);
  if (Number.isNaN(t)) return "";
  const d = new Date(t);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

/** Day divider label: Today, Yesterday, Monday (this week), else "Mon 3 Nov" (+ year when not this year). */
export function dayLabel(iso: string | null | undefined, now: number = Date.now()): string {
  const t = parseIso(iso);
  if (Number.isNaN(t)) return "";
  const d = new Date(t);
  const today = new Date(now);
  today.setHours(0, 0, 0, 0);
  const that = new Date(d);
  that.setHours(0, 0, 0, 0);
  const days = Math.round((today.getTime() - that.getTime()) / 86_400_000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days > 1 && days < 7) return d.toLocaleDateString(undefined, { weekday: "long" });
  return d.toLocaleDateString(undefined, {
    weekday: "short",
    day: "numeric",
    month: "short",
    ...(d.getFullYear() !== today.getFullYear() ? { year: "numeric" } : {}),
  });
}

/** Wall clock (locale HH:MM). */
export function clockTime(iso: string | null | undefined): string {
  const t = parseIso(iso);
  return Number.isNaN(t) ? "" : new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

/** "just now", "5m ago", "2h ago"; empty past a day (the day divider says the rest). */
export function agoLabel(iso: string | null | undefined, now: number = Date.now()): string {
  const t = parseIso(iso);
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, Math.round((now - t) / 1000));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86_400) return `${Math.round(s / 3600)}h ago`;
  return "";
}
