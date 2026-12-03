// Link preview: a plain click on a web link in rendered Markdown opens it in
// a popup (LinkPreviewDialog.vue). The server says whether the site can be
// framed (GET /v1/portal/link-preview); if not, the popup shows a card with
// "Open in browser". Modifier and middle clicks keep the browser's behaviour.
import { ref } from "vue";

export const previewUrl = ref<string | null>(null);

export function openPreview(url: string): void {
  previewUrl.value = url;
}

export function closePreview(): void {
  previewUrl.value = null;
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
