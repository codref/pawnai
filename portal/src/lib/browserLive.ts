// Browser tab helpers: the server browser's live view (docs/BROWSE.md "Logging in").
// Two browsers: `server` (the web) and `tor` (docs/BROWSE.md#tor).
// The socket sends JPEG frames with DevTools screencast metadata; input goes
// back in page CSS pixels.

import type { BrowserDownload, BrowserProfile } from "@/api/types";
import { isOnion } from "@/lib/onion";

/** Screencast frame metadata (DevTools `Page.ScreencastFrameMetadata`). */
export interface FrameMeta {
  deviceWidth: number;
  deviceHeight: number;
  offsetTop?: number;
  pageScaleFactor?: number;
}

export interface LiveTab {
  id: string;
  url: string;
  title: string;
  active: boolean;
}

export type LiveMessage =
  | { type: "frame"; data: string; meta: FrameMeta }
  | { type: "tabs"; active: string | null; tabs: LiveTab[] }
  | { type: "status"; state: "starting" | "live" | "reconnecting"; idle_s?: number; private?: boolean; scripts?: boolean }
  | { type: "loading"; on: boolean }
  | { type: "downloads"; items: BrowserDownload[] }
  | { type: "identity"; circuits: boolean }
  | { type: "saved"; item: { id: string; title: string }; created: boolean }
  | { type: "error"; message: string }
  | { type: "ended"; reason: string; message?: string }
  | { type: "pong" };

/** WebSocket URL for the live view, on the page's own host. The page to open
 * goes in the first message: a query string ends up in access logs. */
export function liveSocketUrl(loc: { protocol: string; host: string }, profile: BrowserProfile = "server", isPrivate = false): string {
  const scheme = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${loc.host}/v1/portal/browser/live?profile=${profile}${isPrivate ? "&private=1" : ""}`;
}

/** Someone on the same network could watch: the portal itself is not encrypted. */
export function openToOthers(loc: { protocol: string; hostname: string }): boolean {
  return loc.protocol === "http:" && !["localhost", "127.0.0.1", "[::1]"].includes(loc.hostname);
}

export interface AddressMark {
  icon: string;
  text: string;
  warn: boolean;
}

/** What the address bar says about the connection to the page. */
export function addressMark(url: string): AddressMark {
  if (isOnion(url)) return { icon: "vpn_lock", text: "Onion site: encrypted by Tor all the way", warn: false };
  if (/^https:/i.test(url)) return { icon: "lock", text: "Encrypted (HTTPS)", warn: false };
  if (/^http:/i.test(url)) return { icon: "lock_open", text: "Not encrypted (HTTP): do not type passwords here", warn: true };
  return { icon: "search", text: "Type an address", warn: false };
}

/** Page size for a small screen, or null for the browser's own window. Over
 * Tor it is rounded, so it says less about your device. */
export function phoneViewport(w: number, h: number, profile: BrowserProfile): { width: number; height: number } | null {
  if (!w || !h || w >= 700) return null;
  const step = profile === "tor" ? 50 : 1;
  const round = (n: number, min: number) => Math.max(min, Math.floor(n / step) * step);
  return { width: round(w, 300), height: round(h, 300) };
}

/** A finger on the page: a tap clicks, a drag scrolls. */
export class TouchGesture {
  private at: { x: number; y: number } | null = null;
  private moved = false;
  constructor(private readonly slop = 8) {}

  down(x: number, y: number): void {
    this.at = { x, y };
    this.moved = false;
  }

  /** How far to scroll (screen pixels), or null while it may still be a tap. */
  move(x: number, y: number): { dx: number; dy: number } | null {
    if (!this.at) return null;
    const dx = this.at.x - x;
    const dy = this.at.y - y;
    if (!this.moved && Math.hypot(dx, dy) < this.slop) return null;
    this.moved = true;
    this.at = { x, y };
    return { dx, dy };
  }

  /** True when it was a tap. */
  up(): boolean {
    const tap = this.at !== null && !this.moved;
    this.at = null;
    return tap;
  }

  cancel(): void {
    this.at = null;
  }
}

/** "3.2 of 12 MB", "12 MB", "840 kB". */
export function sizeLabel(d: Pick<BrowserDownload, "state" | "received" | "size">): string {
  const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB` : `${Math.max(1, Math.round(n / 1000))} kB`);
  if (d.state !== "running") return d.size ? fmt(d.size) : "";
  return d.size ? `${fmt(d.received)} of ${fmt(d.size)}` : fmt(d.received);
}

/** A point on the displayed frame → page CSS pixels (what Input.dispatch* takes). */
export function toPageCoords(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  meta: FrameMeta,
): { x: number; y: number } {
  const sx = rect.width > 0 ? meta.deviceWidth / rect.width : 1;
  const sy = rect.height > 0 ? meta.deviceHeight / rect.height : 1;
  const x = Math.min(Math.max((clientX - rect.left) * sx, 0), meta.deviceWidth);
  const y = Math.min(Math.max((clientY - rect.top) * sy, 0), meta.deviceHeight);
  return { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
}

/** DevTools modifier bits: Alt=1, Ctrl=2, Meta=4, Shift=8. */
export function modifiersOf(ev: {
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
}): number {
  return (ev.altKey ? 1 : 0) | (ev.ctrlKey ? 2 : 0) | (ev.metaKey ? 4 : 0) | (ev.shiftKey ? 8 : 0);
}

const BUTTONS = ["left", "middle", "right", "back", "forward"] as const;

/** `MouseEvent.button` → DevTools button name. */
export function mouseButton(button: number): string {
  return BUTTONS[button] ?? "none";
}

/** Items Pawn could not finish because a page wanted a person (login, 2FA, bot check). */
export function loginUrl(item: { payload?: Record<string, unknown> | null }): string {
  const p = item.payload ?? {};
  if (!p.needs_human && p.code !== "needs_human") return "";
  for (const key of ["login_url", "url"]) {
    const v = p[key];
    if (typeof v === "string" && /^https?:\/\//i.test(v)) return v;
  }
  return "";
}

/** True when the item should show "Log in" (even without a URL: opens the tab). */
export function needsHuman(item: { payload?: Record<string, unknown> | null }): boolean {
  const p = item.payload ?? {};
  return Boolean(p.needs_human) || p.code === "needs_human";
}

/** What the URL bar sends: a bare host gets https://, an onion host http://
 * (Tor already encrypts those, and few have a certificate). */
export function normalizeAddress(raw: string): string {
  const v = raw.trim();
  if (!v) return "";
  if (v === "about:blank") return v;
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(v) ? v : `${isOnion(v) ? "http" : "https"}://${v}`;
}

const REASONS: Record<string, string> = {
  idle: "The live view closed after a while without input.",
  replaced: "The live view opened somewhere else.",
  unavailable: "The server browser is not available.",
  closed: "The live view is closed.",
  gone: "The connection dropped.",
};

export function endedText(reason: string, message = ""): string {
  return message || REASONS[reason] || "The live view ended.";
}

/** Short tab label: the title, else the host. */
export function tabLabel(tab: { url: string; title: string }): string {
  if (tab.url === "about:blank") return "New tab";
  if (tab.title.trim()) return tab.title.trim();
  try {
    return new URL(tab.url).host || tab.url;
  } catch {
    return tab.url || "New tab";
  }
}
