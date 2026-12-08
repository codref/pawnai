// Reading position for chat threads: where the reader left off, what they
// have seen, and the geometry the scroll rail draws and jumps on.
//
// A chat remembers (per browser) the message at the top of the viewport and
// the offset into it, the highest `seq` the reader has seen and whether they
// sat at the bottom. Opening the chat again lands on the first unread message
// when something new arrived, else back on that anchor, else at the bottom.
//
// Panels mount hidden (tabs are `v-show`, parked until their group mounts)
// and Markdown/images settle after the first paint, so the restore is a plan
// that is re-applied while the layout grows, until the reader touches the
// scroller or the layout has been quiet for a moment.

import { computed, onBeforeUnmount, ref, shallowRef, watch, type Ref } from "vue";
import { loadJson, saveJson } from "./storage";

export interface ReadMark {
  /** Message id at the top of the viewport. */
  anchor: string | null;
  /** Pixels from that message's top to the viewport top. */
  offset: number;
  /** Highest message seq the reader has seen. */
  seen: number;
  /** The reader was at the bottom. */
  bottom: boolean;
  /** When this was written (ms), for pruning. */
  at: number;
}

const STORE_KEY = "chat.read";
const MAX_MARKS = 300;
let marks: Record<string, ReadMark> | null = null;

function allMarks(): Record<string, ReadMark> {
  if (!marks) marks = loadJson<Record<string, ReadMark>>(STORE_KEY, {});
  return marks;
}

export function loadMark(chatId: string): ReadMark | null {
  return allMarks()[chatId] ?? null;
}

export function saveMark(chatId: string, mark: ReadMark): void {
  const all = allMarks();
  all[chatId] = mark;
  const ids = Object.keys(all);
  if (ids.length > MAX_MARKS) {
    ids
      .sort((a, b) => all[a].at - all[b].at)
      .slice(0, ids.length - MAX_MARKS)
      .forEach((id) => delete all[id]);
  }
  saveJson(STORE_KEY, all);
}

/** Test hook: forget the in-memory cache so the next read hits storage. */
export function resetMarkCache(): void {
  marks = null;
}

export interface MsgMeta {
  key: string;
  id: string | null;
  seq?: number;
  role: string;
  content: string;
}

export type RestorePlan =
  { kind: "bottom" } | { kind: "unread"; key: string; count: number } | { kind: "anchor"; key: string; offset: number };

/** Where to land when the chat opens (or its tab shows again). */
export function restorePlan(mark: ReadMark | null, msgs: readonly MsgMeta[]): RestorePlan {
  if (!mark || !msgs.length) return { kind: "bottom" };
  const unread = msgs.filter((m) => m.seq !== undefined && m.seq > mark.seen);
  if (unread.length) return { kind: "unread", key: unread[0].key, count: unread.length };
  if (mark.bottom) return { kind: "bottom" };
  const anchor = msgs.find((m) => m.id && m.id === mark.anchor);
  return anchor ? { kind: "anchor", key: anchor.key, offset: mark.offset } : { kind: "bottom" };
}

/** A rendered message, in scroll coordinates. */
export interface Box {
  key: string;
  id: string | null;
  seq?: number;
  role: string;
  top: number;
  height: number;
  label: string;
}

export interface Metrics {
  scrollTop: number;
  clientHeight: number;
  scrollHeight: number;
}

const BOTTOM_SLACK = 48;
/** A message counts as seen once this much of it (or all of it) was in view. */
const SEEN_PX = 80;
/** Breathing room above a message we jump to. */
const JUMP_MARGIN = 12;

export function maxTop(m: Metrics): number {
  return Math.max(0, m.scrollHeight - m.clientHeight);
}

export function atBottom(m: Metrics): boolean {
  return m.scrollHeight - m.scrollTop - m.clientHeight < BOTTOM_SLACK;
}

/** The reading position for what is on screen now. */
export function captureMark(boxes: readonly Box[], m: Metrics, prevSeen: number): ReadMark {
  const bottom = atBottom(m);
  const view = m.scrollTop + m.clientHeight;
  let seen = prevSeen;
  for (const b of boxes) {
    if (b.seq === undefined) continue;
    if (bottom || b.top + Math.min(b.height, SEEN_PX) <= view) seen = Math.max(seen, b.seq);
  }
  const top = boxes.find((b) => b.id && b.top + b.height > m.scrollTop);
  return {
    anchor: top?.id ?? null,
    offset: top ? Math.round(m.scrollTop - top.top) : 0,
    seen,
    bottom,
    at: Date.now(),
  };
}

/** The scrollTop a plan asks for, or null if its message is not rendered. */
export function planTop(plan: RestorePlan, boxes: readonly Box[], m: Metrics): number | null {
  let t: number;
  if (plan.kind === "bottom") t = maxTop(m);
  else {
    const b = boxes.find((x) => x.key === plan.key);
    if (!b) return null;
    t = plan.kind === "unread" ? b.top - JUMP_MARGIN : b.top + plan.offset;
  }
  return Math.min(maxTop(m), Math.max(0, Math.round(t)));
}

/**
 * The next stop up or down: message tops, then the very top or bottom.
 * Inside a long answer, "up" first goes back to that answer's start.
 */
export function nextStop(boxes: readonly Box[], m: Metrics, dir: 1 | -1): number | null {
  const tops = boxes.map((b) => Math.max(0, b.top - JUMP_MARGIN));
  const here = m.scrollTop;
  if (dir > 0) {
    const t = tops.find((x) => x > here + 4 && x <= maxTop(m));
    if (t !== undefined) return t;
    return here < maxTop(m) - 4 ? maxTop(m) : null;
  }
  const before = tops.filter((x) => x < here - 4);
  if (before.length) return before[before.length - 1];
  return here > 4 ? 0 : null;
}

/** The user prompt whose turn contains scroll offset `y` (for the rail's hover label). */
export function turnAt(boxes: readonly Box[], y: number): Box | null {
  let hit: Box | null = null;
  for (const b of boxes) {
    if (b.role !== "user") continue;
    if (b.top <= y) hit = b;
    else return hit ?? b;
  }
  return hit;
}

export function excerpt(text: string, n = 90): string {
  const one = text
    .replace(/[*_`#>]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
  return one.length > n ? one.slice(0, n - 1) + "…" : one;
}

// ── composable ─────────────────────────────────────────────────────────────

export interface ChatGeometry {
  boxes: Box[];
  m: Metrics;
}

const SETTLE_MS = 2500;
const SAVE_MS = 300;

/**
 * Wires a chat scroller to its reading mark. Messages must render with
 * `data-mkey="{key}"`.
 */
export function useChatReading(chatId: string, scroller: Ref<HTMLElement | null>, messages: Ref<readonly MsgMeta[]>) {
  let last: ReadMark | null = loadMark(chatId);
  const seen = ref(last?.seen ?? -1);
  /** Key of the first message that was unread when the chat opened (divider). */
  const newFrom = ref<string | null>(null);
  const geo = shallowRef<ChatGeometry>({
    boxes: [],
    m: { scrollTop: 0, clientHeight: 0, scrollHeight: 0 },
  });

  let plan: RestorePlan | null = null;
  let settleUntil = 0;
  let visible = false;
  let frame = 0;
  let saveTimer: ReturnType<typeof setTimeout> | null = null;
  let ro: ResizeObserver | null = null;

  function measureBoxes(el: HTMLElement): Box[] {
    const meta = new Map(messages.value.map((m) => [m.key, m]));
    const base = el.getBoundingClientRect().top - el.scrollTop;
    const out: Box[] = [];
    el.querySelectorAll<HTMLElement>("[data-mkey]").forEach((node) => {
      const msg = meta.get(node.dataset.mkey ?? "");
      if (!msg || !node.offsetHeight) return;
      const r = node.getBoundingClientRect();
      out.push({
        key: msg.key,
        id: msg.id,
        seq: msg.seq,
        role: msg.role,
        top: r.top - base,
        height: r.height,
        label: msg.role === "user" ? excerpt(msg.content) : "",
      });
    });
    return out;
  }

  function measure(): ChatGeometry | null {
    const el = scroller.value;
    if (!el || !el.clientHeight) return null;
    const g = {
      boxes: measureBoxes(el),
      m: {
        scrollTop: el.scrollTop,
        clientHeight: el.clientHeight,
        scrollHeight: el.scrollHeight,
      },
    };
    geo.value = g;
    return g;
  }

  function apply(): void {
    const el = scroller.value;
    if (!plan || !el || !el.clientHeight) return;
    if (Date.now() > settleUntil) {
      plan = null;
      return;
    }
    const g = measure();
    if (!g) return;
    const t = planTop(plan, g.boxes, g.m);
    if (t !== null && Math.abs(el.scrollTop - t) > 1) el.scrollTop = t;
  }

  /** Land on the first unread message, the saved anchor, or the bottom. */
  function restore(): void {
    plan = restorePlan(last, messages.value);
    if (plan.kind === "unread") newFrom.value = plan.key;
    settleUntil = Date.now() + SETTLE_MS;
    apply();
  }

  /** Stop re-applying the restore (the reader or the panel scrolled on purpose). */
  function release(): void {
    plan = null;
  }

  function save(): void {
    const g = measure();
    if (!g) return;
    last = captureMark(g.boxes, g.m, seen.value);
    seen.value = last.seen;
    saveMark(chatId, last);
  }

  function onScroll(): void {
    if (!frame) {
      frame = requestAnimationFrame(() => {
        frame = 0;
        measure();
      });
    }
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      saveTimer = null;
      save();
    }, SAVE_MS);
  }

  function onResize(): void {
    const el = scroller.value;
    if (!el) return;
    const nowVisible = el.clientHeight > 0;
    // Shown again (tab switch, group mount): browsers may have dropped the
    // offset while it was display:none, and new messages may have arrived.
    if (nowVisible && !visible) restore();
    visible = nowVisible;
    if (plan) {
      settleUntil = Math.max(settleUntil, Date.now() + 400);
      apply();
    }
    measure();
  }

  const userInput = (): void => release();
  const keyInput = (e: KeyboardEvent): void => {
    if (["PageUp", "PageDown", "ArrowUp", "ArrowDown", "Home", "End", " "].includes(e.key)) release();
  };

  function attach(el: HTMLElement): void {
    el.addEventListener("scroll", onScroll, { passive: true });
    el.addEventListener("wheel", userInput, { passive: true });
    el.addEventListener("touchstart", userInput, { passive: true });
    el.addEventListener("pointerdown", userInput);
    el.addEventListener("keydown", keyInput);
    ro = new ResizeObserver(onResize);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
  }

  function detach(el: HTMLElement): void {
    el.removeEventListener("scroll", onScroll);
    el.removeEventListener("wheel", userInput);
    el.removeEventListener("touchstart", userInput);
    el.removeEventListener("pointerdown", userInput);
    el.removeEventListener("keydown", keyInput);
    ro?.disconnect();
    ro = null;
  }

  watch(scroller, (el, old) => {
    if (old) detach(old);
    if (el) attach(el);
  });

  const flush = (): void => {
    if (saveTimer) {
      clearTimeout(saveTimer);
      saveTimer = null;
    }
    save();
  };
  const onPageHide = (): void => flush();
  window.addEventListener("pagehide", onPageHide);

  onBeforeUnmount(() => {
    flush();
    window.removeEventListener("pagehide", onPageHide);
    if (frame) cancelAnimationFrame(frame);
    if (scroller.value) detach(scroller.value);
  });

  function scrollTo(top: number, smooth = true): void {
    release();
    scroller.value?.scrollTo({ top, behavior: smooth ? "smooth" : "auto" });
  }

  function step(dir: 1 | -1): void {
    const g = measure();
    if (!g) return;
    const t = nextStop(g.boxes, g.m, dir);
    if (t !== null) scrollTo(t);
  }

  function goKey(key: string): void {
    const g = measure();
    if (!g) return;
    const t = planTop({ kind: "unread", key, count: 0 }, g.boxes, g.m);
    if (t !== null) scrollTo(t);
  }

  /** Messages the reader has not reached yet. */
  const unread = computed(() => messages.value.filter((m) => m.seq !== undefined && m.seq > seen.value));

  return {
    geo,
    seen,
    newFrom,
    unread,
    restore,
    release,
    measure,
    /** The reader's own message: it is seen by definition. */
    markSeen(seq: number) {
      seen.value = Math.max(seen.value, seq);
    },
    top: () => scrollTo(0),
    bottom: () => scrollTo(maxTop(geo.value.m) + 10_000),
    prev: () => step(-1),
    next: () => step(1),
    goKey,
    scrollTo,
  };
}

export type ChatReading = ReturnType<typeof useChatReading>;
