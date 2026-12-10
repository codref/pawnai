// Browser tab helpers: the server browser's live view (docs/BROWSE.md "Logging in").
// The socket sends JPEG frames with DevTools screencast metadata; input goes
// back in page CSS pixels.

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
  | { type: "status"; state: "starting" | "live" | "reconnecting"; idle_s?: number }
  | { type: "error"; message: string }
  | { type: "ended"; reason: string; message?: string }
  | { type: "pong" };

/** WebSocket URL for the live view, on the page's own host. */
export function liveSocketUrl(loc: { protocol: string; host: string }, startUrl = ""): string {
  const scheme = loc.protocol === "https:" ? "wss:" : "ws:";
  const q = startUrl ? `?url=${encodeURIComponent(startUrl)}` : "";
  return `${scheme}//${loc.host}/v1/portal/browser/live${q}`;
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

/** What the URL bar sends: a bare host gets https://. */
export function normalizeAddress(raw: string): string {
  const v = raw.trim();
  if (!v) return "";
  if (v === "about:blank") return v;
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(v) ? v : `https://${v}`;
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
  if (tab.title.trim()) return tab.title.trim();
  try {
    return new URL(tab.url).host || tab.url;
  } catch {
    return tab.url || "New tab";
  }
}
