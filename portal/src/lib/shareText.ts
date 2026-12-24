// Words for share states and lifetimes.
import type { Share, ShareLink } from "@/api";
import { countdown } from "@/share/render";

export const TTL_OPTIONS = [
  { value: "1h", label: "1 hour" },
  { value: "24h", label: "24 hours" },
  { value: "7d", label: "7 days" },
  { value: "30d", label: "30 days" },
];

/** A lifetime like `12h` in milliseconds; 0 when it is not one. */
export function ttlMs(ttl: string): number {
  const m = /^(\d+)\s*([mhd])$/.exec(ttl.trim().toLowerCase());
  return m ? Number(m[1]) * { m: 60_000, h: 3_600_000, d: 86_400_000 }[m[2] as "m" | "h" | "d"] : 0;
}

/** Presets within the server's maximum, plus its default when that is not one. */
export function ttlChoices(defaultTtl: string, maxTtl: string, allowNever: boolean): { value: string; label: string }[] {
  const max = ttlMs(maxTtl) || Infinity;
  const out = TTL_OPTIONS.filter((o) => ttlMs(o.value) <= max);
  if (ttlMs(defaultTtl) && !out.some((o) => o.value === defaultTtl)) out.unshift({ value: defaultTtl, label: defaultTtl });
  if (allowNever) out.push({ value: "never", label: "never" });
  return out;
}

export function remainingLabel(share: Share, now = Date.now()): string {
  if (share.state === "revoked") return share.revoked_reason && share.revoked_reason !== "revoked" ? share.revoked_reason : "revoked";
  if (share.state === "expired") return "expired";
  if (share.state === "burnt") return "burnt";
  if (!share.expires_at) return "never expires";
  return `${countdown(Date.parse(share.expires_at) - now)} left`;
}

/** Share of the lifetime still left, 0–100; null when it never ends. */
export function lifeLeft(share: Share, now = Date.now()): number | null {
  if (!share.expires_at) return null;
  const end = Date.parse(share.expires_at);
  const start = share.created_at ? Date.parse(share.created_at) : now;
  if (end <= now || end <= start) return 0;
  return Math.min(100, ((end - now) / (end - start)) * 100);
}

export function fullLink(res: ShareLink, origin = window.location.origin): string {
  return res.link || origin + res.path;
}
