// Hover peek for sidebar rows: a card that docks beside the sidebar (never
// over the list, so scrolling stays readable) with the row's tags and facts.
// One <RowPeek> renders the state; rows opt in with `v-peek="() => data"`.
// The getter runs at show time, so the card always reads fresh values.
import { reactive, type Directive } from "vue";

export interface PeekFact {
  icon?: string;
  label: string;
  value: string;
  /** Long form on hover (e.g. a full timestamp). */
  title?: string;
  /** Accent the value (pinned, unseen, auto…). */
  hot?: boolean;
}

export interface PeekData {
  /** Short type label in the header ("chat", "side chat", "lens", "note"). */
  kind: string;
  title: string;
  icon?: string;
  iconStyle?: Record<string, string> | null;
  /** Small mono line under the title (path, folder). */
  sub?: string;
  tags?: readonly string[];
  /** Tags were set by the background model. */
  tagsAuto?: boolean;
  facts?: PeekFact[];
  /** A quoted origin or excerpt. */
  quote?: string;
}

export type PeekSource = () => PeekData | null | undefined;

interface PeekState {
  data: PeekData | null;
  /** Row box in viewport coordinates. */
  row: { top: number; bottom: number } | null;
  /** Sidebar edge the card docks to, and which side of it. */
  edge: number;
  side: "right" | "left";
  /** Bumped on each show so the card can replay its entry glitch. */
  seq: number;
}

export const peek = reactive<PeekState>({ data: null, row: null, edge: 0, side: "right", seq: 0 });

const SHOW_MS = 450;
/** After a card was up, moving to the next row swaps it at once. */
const WARM_MS = 400;
const HIDE_GRACE_MS = 80;

let showTimer: ReturnType<typeof setTimeout> | undefined;
let hideTimer: ReturnType<typeof setTimeout> | undefined;
let lastHidden = 0;
let current: HTMLElement | null = null;
const sources = new WeakMap<HTMLElement, PeekSource>();

function suppressed(): boolean {
  return document.body.classList.contains("pawn-resizing");
}

function place(el: HTMLElement): boolean {
  const data = sources.get(el)?.();
  if (!data) return false;
  const box = el.getBoundingClientRect();
  if (!box.height) return false;
  // Dock to the scroll container / sidebar edge, whichever is outermost.
  const dock = (el.closest(".sidebar-root") ?? el.closest(".q-drawer") ?? el.parentElement) as HTMLElement | null;
  const d = (dock ?? el).getBoundingClientRect();
  const right = d.left + d.width / 2 < window.innerWidth / 2;
  peek.data = data;
  peek.row = { top: box.top, bottom: box.bottom };
  peek.side = right ? "right" : "left";
  peek.edge = right ? d.right : d.left;
  peek.seq += 1;
  return true;
}

function show(el: HTMLElement): void {
  clearTimeout(hideTimer);
  clearTimeout(showTimer);
  current = el;
  if (suppressed()) return;
  const warm = peek.data !== null || Date.now() - lastHidden < WARM_MS;
  if (warm) {
    if (!place(el)) hideNow();
    return;
  }
  showTimer = setTimeout(() => {
    if (current === el && el.isConnected && !place(el)) hideNow();
  }, SHOW_MS);
}

export function hideNow(): void {
  clearTimeout(showTimer);
  clearTimeout(hideTimer);
  if (peek.data) lastHidden = Date.now();
  peek.data = null;
  peek.row = null;
}

function leave(el: HTMLElement): void {
  if (current !== el) return;
  current = null;
  clearTimeout(showTimer);
  clearTimeout(hideTimer);
  hideTimer = setTimeout(hideNow, HIDE_GRACE_MS);
}

/** Interaction with the row (click, drag, menu) dismisses for good. */
function dismiss(): void {
  current = null;
  hideNow();
  lastHidden = 0;
}

// The list scrolls under a still pointer: follow the row now under it.
let lastPointer: { x: number; y: number } | null = null;
function onScroll(): void {
  if (!peek.data || !lastPointer) return;
  const hit = document.elementFromPoint(lastPointer.x, lastPointer.y) as HTMLElement | null;
  let node: HTMLElement | null = hit;
  while (node && !sources.has(node)) node = node.parentElement;
  if (!node) return hideNow();
  current = node;
  if (!place(node)) hideNow();
}
if (typeof window !== "undefined") {
  window.addEventListener("pointermove", (e) => (lastPointer = { x: e.clientX, y: e.clientY }), { passive: true });
  window.addEventListener("scroll", onScroll, { capture: true, passive: true });
  window.addEventListener("blur", hideNow);
  window.addEventListener("keydown", (e) => e.key === "Escape" && hideNow());
}

type PeekEl = HTMLElement & { __peek?: Record<string, EventListener> };

export const vPeek: Directive<PeekEl, PeekSource | null | undefined> = {
  mounted(el, binding) {
    if (binding.value) sources.set(el, binding.value);
    const handlers: Record<string, EventListener> = {
      // Mouse only: a touch tap must not leave a card hanging.
      pointerenter: (e) => (e as PointerEvent).pointerType === "mouse" && sources.has(el) && show(el),
      pointerleave: () => leave(el),
      mousedown: dismiss,
      dragstart: dismiss,
      contextmenu: dismiss,
    };
    for (const [ev, fn] of Object.entries(handlers)) el.addEventListener(ev, fn, { passive: true });
    el.__peek = handlers;
  },
  updated(el, binding) {
    if (binding.value) sources.set(el, binding.value);
    else sources.delete(el);
  },
  beforeUnmount(el) {
    for (const [ev, fn] of Object.entries(el.__peek ?? {})) el.removeEventListener(ev, fn);
    sources.delete(el);
    if (current === el) dismiss();
  },
};
