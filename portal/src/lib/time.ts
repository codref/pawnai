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
