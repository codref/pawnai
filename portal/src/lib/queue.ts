// Pure helpers for the shared queue (docs/LIBRARY.md#player): what follows
// what, where a track starts, and small formatters. The queue itself lives on
// the server; shuffle is done there too.
import type { PlayerEntry, RepeatMode } from "@/api/types";

/** The entry after `key`. `auto` = the track ended by itself, which is when
 *  "repeat one" applies; pressing next always moves on. "" = stop. */
export function nextKey(entries: PlayerEntry[], key: string, repeat: RepeatMode, auto = true): string {
  const i = entries.findIndex((e) => e.key === key);
  if (i < 0) return "";
  if (auto && repeat === "one") return key;
  for (let step = 1; step <= entries.length; step++) {
    const j = i + step;
    if (j >= entries.length && repeat !== "all") return "";
    const e = entries[j % entries.length];
    if (e.audio) return e.key;
  }
  return "";
}

/** Music starts from the top; podcasts and narrations resume. */
export function resumes(entry: Pick<PlayerEntry, "kind" | "podcast">): boolean {
  return entry.kind !== "audio" || entry.podcast;
}

/** Second to start `entry` at: the queue's own position, else its resume. */
export function startAt(entry: PlayerEntry, queuePosition: number): number {
  const at = queuePosition > 1 ? queuePosition : resumes(entry) ? entry.resume_s : 0;
  const end = entry.seconds ?? 0;
  return end && at >= end - 5 ? 0 : at;
}

export function totalSeconds(entries: { seconds?: number | null }[]): number {
  return entries.reduce((n, e) => n + (e.seconds ?? 0), 0);
}

/** `4:03`, `1:02:09`. */
export function trackTime(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const two = (n: number): string => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

export function runLength(seconds: number): string {
  const m = Math.round(seconds / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** A readable name for this browser, shown to the other devices. */
export function browserName(ua: string): string {
  const browser = /Edg\//.test(ua) ? "Edge" : /Firefox\//.test(ua) ? "Firefox" : /Chrome\//.test(ua) ? "Chrome" : /Safari\//.test(ua) ? "Safari" : "Portal";
  const os = /Android/.test(ua) ? "Android" : /iPhone|iPad/.test(ua) ? "iOS" : /Windows/.test(ua) ? "Windows" : /Mac OS X/.test(ua) ? "Mac" : /Linux/.test(ua) ? "Linux" : "";
  return os ? `${browser} · ${os}` : browser;
}
