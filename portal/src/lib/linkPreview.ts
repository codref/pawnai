// Link preview: a plain click on a web link in rendered Markdown opens it in
// a popup (LinkPreviewDialog.vue). The server says whether the site can be
// framed (GET /v1/portal/link-preview); if not, the popup shows a card with
// "Open in browser". Modifier and middle clicks keep the browser's behaviour.
import { ref } from "vue";
import type { Chat } from "@/api";
import type { ReaderMode } from "@/lib/reader";
import { isBook } from "@/lib/bookRef";

/** A preview window. At most one is open; the others wait as chips. */
export interface PreviewWin {
  id: number;
  url: string;
  minimized: boolean;
}

export const previews = ref<PreviewWin[]>([]);
let nextId = 1;

/** The window on screen (not minimized), if any. */
export function frontPreview(): PreviewWin | null {
  return previews.value.find((w) => !w.minimized) ?? null;
}

/** Show *url*: in its own chip's window, else in the open window, else in a new one. */
export function openPreview(url: string): void {
  // A book has no page to preview: it opens in the Library.
  if (isBook(url)) return void import("@/lib/books").then((b) => b.openBook(url));
  const same = previews.value.find((w) => w.url === url);
  if (same) return restorePreview(same.id);
  const front = frontPreview();
  if (front) front.url = url;
  else previews.value.push({ id: nextId++, url, minimized: false });
}

export function minimizePreview(id: number): void {
  const win = previews.value.find((w) => w.id === id);
  if (win) win.minimized = true;
}

/** Bring a chip back; the window that was open becomes a chip. */
export function restorePreview(id: number): void {
  if (!previews.value.some((w) => w.id === id)) return;
  for (const w of previews.value) w.minimized = w.id !== id;
}

export function closePreview(id: number): void {
  previews.value = previews.value.filter((w) => w.id !== id);
}

/** Tab group whose strip the dragged window is over (GroupView marks it). */
export const dockTarget = ref<string | null>(null);

/** What a docked window hands to its new web tab, so the side chat stays open. */
export interface PreviewCarry {
  mode: ReaderMode;
  chat: Chat | null;
  quote: string;
}

const CARRY_MS = 10_000;
let carried: { url: string; state: PreviewCarry; at: number } | null = null;

export function carryPreview(url: string, state: PreviewCarry): void {
  carried = { url, state, at: Date.now() };
}

export function takeCarried(url: string): PreviewCarry | null {
  if (!carried || carried.url !== url) return null;
  const { state, at } = carried;
  carried = null;
  return Date.now() - at < CARRY_MS ? state : null;
}

interface ClickLike {
  button: number;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
  defaultPrevented: boolean;
}

/** The URL to preview for this click, or null to let the browser handle it. */
export function previewTarget(ev: ClickLike, target: EventTarget | null): string | null {
  if (ev.defaultPrevented || ev.button !== 0) return null;
  if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) return null;
  const el = target as Element | null;
  const a = el && typeof el.closest === "function" ? (el.closest("a.ext-link") as HTMLAnchorElement | null) : null;
  if (!a) return null;
  const href = a.getAttribute("href") ?? "";
  return /^https?:\/\//i.test(href) ? href : null;
}

/** Host shown in the popup header ("en.wikipedia.org"). */
export function hostOf(url: string): string {
  try {
    return new URL(url).hostname;
  } catch {
    return url;
  }
}

export interface WinRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const MIN_W = 360;
export const MIN_H = 240;

/** The popup's default rect: large and centred in a viewport of vw × vh. */
export function defaultRect(vw: number, vh: number): WinRect {
  const w = Math.min(1200, Math.round(vw * 0.8));
  const h = Math.round(vh * 0.8);
  return { x: Math.round((vw - w) / 2), y: Math.round((vh - h) / 2), w, h };
}

/** Keep a rect usable: at least the minimum size, no bigger than the
 * viewport, and its header always on screen so it can be dragged back. */
export function clampRect(r: WinRect, vw: number, vh: number): WinRect {
  const w = Math.min(Math.max(MIN_W, r.w), vw);
  const h = Math.min(Math.max(MIN_H, r.h), vh);
  const x = Math.min(Math.max(0, r.x), Math.max(0, vw - w));
  const y = Math.min(Math.max(0, r.y), Math.max(0, vh - h));
  return { x, y, w, h };
}

/** Apply a drag of (dx, dy) to `start`. `edge` is "move" or any of n/s/e/w. */
export function dragRect(start: WinRect, edge: string, dx: number, dy: number): WinRect {
  if (edge === "move") return { ...start, x: start.x + dx, y: start.y + dy };
  const r = { ...start };
  if (edge.includes("e")) r.w = Math.max(MIN_W, start.w + dx);
  if (edge.includes("s")) r.h = Math.max(MIN_H, start.h + dy);
  if (edge.includes("w")) {
    r.w = Math.max(MIN_W, start.w - dx);
    r.x = start.x + (start.w - r.w);
  }
  if (edge.includes("n")) {
    r.h = Math.max(MIN_H, start.h - dy);
    r.y = start.y + (start.h - r.h);
  }
  return r;
}

/** Where the chip tray sits, from the viewport's bottom right corner. */
export interface TrayPos {
  right: number;
  bottom: number;
}

/** Keep the tray (w × h) on screen; bad or missing values give the default place. */
export function clampTray(p: TrayPos | null, vw: number, vh: number, w: number, h: number): TrayPos {
  const ok = p && Number.isFinite(p.right) && Number.isFinite(p.bottom);
  const { right, bottom } = ok ? p : { right: 16, bottom: 84 };
  return {
    right: Math.min(Math.max(8, right), Math.max(8, vw - w - 8)),
    bottom: Math.min(Math.max(8, bottom), Math.max(8, vh - h - 8)),
  };
}
