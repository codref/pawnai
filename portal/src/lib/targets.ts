// The target model behind the right-click layer: any element tagged with
// `v-target="{kind, ref, label, ...}"` becomes something the global context
// menu can act on. A text selection inside it adds a quote and a text-quote
// anchor (the same selector phase 5's annotations use).
import type { Directive } from "vue";
import { anchorRootOf, type TextAnchor } from "./anchoring";
import { hitTest } from "./highlights";

export type { TextAnchor } from "./anchoring";

export type TargetKind = "message" | "chat" | "file" | "clip" | "session" | "item" | "event" | "speaker" | "day";

/** A component-specific verb shown above the shared actions. */
export interface LocalAction {
  label: string;
  icon?: string;
  danger?: boolean;
  run: () => void | Promise<void>;
}

export interface Target {
  kind: TargetKind;
  ref: string;
  label: string;
  /** Plain text of the target (message body, note text) for Copy text. */
  text?: string;
  /** Message targets: the chat they belong to. */
  chatId?: string;
  /** Message targets: the role, for clip formatting. */
  role?: string;
  /** Component verbs (rename, move, delete…). */
  local?: LocalAction[];
  /** Transcript offset in seconds, when the target is a turn. */
  t?: number;
  /** Shown as Markdown source: its text would not anchor on the rendered note. */
  raw?: boolean;
}

export interface ResolvedTarget extends Target {
  /** Selected text inside the target. */
  quote?: string;
  anchor?: TextAnchor;
  /** A selection across several messages of one chat. */
  messageIds?: string[];
  /** The annotation highlight under the pointer, if any. */
  annotationId?: string;
  /** Page of a PDF the selection starts on. */
  page?: number;
  /** The v-target element (for re-anchoring right after Annotate). */
  el?: HTMLElement;
}

const registry = new WeakMap<Element, Target>();
const ATTR = "data-pawn-target";
const CONTEXT = 32;

export const vTarget: Directive<HTMLElement, Target | null | undefined> = {
  mounted(el, binding) {
    if (binding.value) {
      registry.set(el, binding.value);
      el.setAttribute(ATTR, binding.value.kind);
    }
  },
  updated(el, binding) {
    if (binding.value) {
      registry.set(el, binding.value);
      el.setAttribute(ATTR, binding.value.kind);
    } else {
      registry.delete(el);
      el.removeAttribute(ATTR);
    }
  },
  unmounted(el) {
    registry.delete(el);
  },
};

/** `data-t` on a transcript segment is its start time in seconds. */
function segmentSeconds(node: Node | null): number | undefined {
  const el = node instanceof Element ? node : (node?.parentElement ?? null);
  const marked = el?.closest("[data-t]");
  if (!marked) return undefined;
  const value = Number(marked.getAttribute("data-t"));
  return Number.isFinite(value) ? value : undefined;
}

/** `data-pdf-page` on a page of components/PdfView.vue. */
function pdfPage(node: Node | null): number | undefined {
  const el = node instanceof Element ? node : (node?.parentElement ?? null);
  return Number(el?.closest("[data-pdf-page]")?.getAttribute("data-pdf-page")) || undefined;
}

function closestTarget(node: Node | null): { el: HTMLElement; target: Target } | null {
  let el: HTMLElement | null = node instanceof HTMLElement ? node : (node?.parentElement ?? null);
  while (el) {
    const t = registry.get(el);
    if (t) return { el, target: t };
    el = el.parentElement;
  }
  return null;
}

/** Character offset of (node, offset) inside *root*'s textContent. */
function offsetIn(root: Node, node: Node, offset: number): number {
  const r = document.createRange();
  r.selectNodeContents(root);
  try {
    r.setEnd(node, offset);
  } catch {
    return 0;
  }
  return r.toString().length;
}

/**
 * Text-quote anchor for *range* inside *root* (normally the anchor root from
 * `anchorRootOf`, so chips and progress steps around the text don't count).
 */
export function anchorFor(root: HTMLElement, range: Range): TextAnchor | null {
  const exact = range.toString();
  if (!exact.trim()) return null;
  const text = root.textContent ?? "";
  const start = root.contains(range.startContainer) ? offsetIn(root, range.startContainer, range.startOffset) : 0;
  const end = Math.min(text.length, start + exact.length);
  return {
    exact,
    prefix: text.slice(Math.max(0, start - CONTEXT), start),
    suffix: text.slice(end, end + CONTEXT),
    start,
    end,
  };
}

/** What a right-click at *ev* is about, or null for the native menu. */
export function resolveTarget(ev: MouseEvent): ResolvedTarget | null {
  const hit = closestTarget(ev.target as Node);
  const annotationId = (hit && hitTest(ev.clientX, ev.clientY)) || undefined;
  const sel = window.getSelection();
  const range = sel && sel.rangeCount && !sel.isCollapsed ? sel.getRangeAt(0) : null;

  // The rendered selection text keeps line breaks between blocks and skips
  // hidden content (collapsed <details>); the anchor stays on textContent.
  const shown = sel?.toString() ?? "";
  if (range && shown.trim()) {
    // Messages the selection touches (a range across bubbles → one clip).
    const msgEls = Array.from(document.querySelectorAll<HTMLElement>(`[${ATTR}="message"]`)).filter((el) =>
      range.intersectsNode(el),
    );
    const clickedInSelection = msgEls.some((el) => el.contains(ev.target as Node));
    if (msgEls.length > 1 && clickedInSelection) {
      const targets = msgEls.map((el) => registry.get(el)).filter((t): t is Target => Boolean(t));
      const chatId = targets[0]?.chatId;
      if (chatId && targets.every((t) => t.chatId === chatId)) {
        return {
          kind: "message",
          ref: targets[0].ref,
          label: `${targets.length} messages`,
          chatId,
          text: shown,
          quote: shown,
          messageIds: targets.map((t) => t.ref),
        };
      }
    }
    // A selection inside one target: quote + anchor.
    const holder = closestTarget(range.commonAncestorContainer);
    if (holder && (!hit || holder.el.contains(hit.el) || hit.el.contains(holder.el))) {
      const root = anchorRootOf(holder.el, range.commonAncestorContainer);
      const anchor = anchorFor(root, range);
      if (anchor) {
        const t = segmentSeconds(range.startContainer);
        return {
          ...holder.target,
          quote: shown.trim() || anchor.exact,
          anchor,
          t: t ?? holder.target.t,
          page: pdfPage(range.startContainer),
          annotationId,
          el: holder.el,
        };
      }
    }
  }
  return hit ? { ...hit.target, annotationId, el: hit.el } : null;
}
