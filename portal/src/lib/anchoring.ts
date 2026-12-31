// Text-quote anchors: the one selector behind side-chat quotes and
// annotations. An anchor is the selected text plus ±32 chars of context and
// a character-offset hint, measured on an element's textContent. Re-anchoring
// is pure string matching (unit-tested in anchoring.test.ts); the DOM part
// only maps offsets back to a Range.

export interface TextAnchor {
  exact: string;
  prefix: string;
  suffix: string;
  start: number;
  end: number;
  /** In a book: the part the offsets count from (docs/READER.md). */
  part?: number;
  /** In a book: ink on this printed page, not on a passage. */
  pdf_page?: number;
}

export type LocateHow = "exact" | "normalized" | "context" | "hint";

export interface Located {
  start: number;
  end: number;
  how: LocateHow;
}

/** Marks the element whose text an anchor is measured on (rendered body only). */
export const ANCHOR_ROOT_ATTR = "data-pawn-anchor-root";

const CONTEXT_PROBE = 16;
const HINT_PROBE = 8;

function commonSuffixLen(a: string, b: string): number {
  let n = 0;
  while (n < a.length && n < b.length && a[a.length - 1 - n] === b[b.length - 1 - n]) n++;
  return n;
}

function commonPrefixLen(a: string, b: string): number {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) n++;
  return n;
}

function occurrences(hay: string, needle: string): number[] {
  const out: number[] = [];
  if (!needle) return out;
  let i = hay.indexOf(needle);
  while (i >= 0) {
    out.push(i);
    i = hay.indexOf(needle, i + 1);
  }
  return out;
}

/** The occurrence whose surroundings best match prefix/suffix; ties go to the hint. */
function best(text: string, len: number, prefix: string, suffix: string, hint: number, at: number[]): number {
  let pick = at[0];
  let top = -Infinity;
  for (const p of at) {
    const before = text.slice(Math.max(0, p - prefix.length), p);
    const after = text.slice(p + len, p + len + suffix.length);
    // Distance only breaks ties: it is always worth less than one context char.
    const dist = Math.min(1, Math.abs(p - hint) / (text.length + 1)) * 0.5;
    const score = commonSuffixLen(before, prefix) + commonPrefixLen(after, suffix) - dist;
    if (score > top) {
      top = score;
      pick = p;
    }
  }
  return pick;
}

interface Normalized {
  text: string;
  /** Raw index of each normalized char. */
  map: number[];
}

/** Collapse whitespace runs to one space, keeping a map back to raw offsets. */
export function normalize(raw: string): Normalized {
  let text = "";
  const map: number[] = [];
  let inSpace = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (/\s/.test(ch)) {
      if (inSpace) continue;
      inSpace = true;
      text += " ";
    } else {
      inSpace = false;
      text += ch;
    }
    map.push(i);
  }
  return { text, map };
}

function squash(s: string): string {
  return s.replace(/\s+/g, " ");
}

/** Where *anchor* sits in *text* now, or null (orphaned). */
export function locate(text: string, anchor: TextAnchor): Located | null {
  const exact = anchor.exact ?? "";
  const prefix = anchor.prefix ?? "";
  const suffix = anchor.suffix ?? "";
  const hint = Number.isFinite(anchor.start) ? anchor.start : 0;
  if (!exact.trim()) return null;

  // 1. The exact quote.
  const hits = occurrences(text, exact);
  if (hits.length) {
    const p = hits.length === 1 ? hits[0] : best(text, exact.length, prefix, suffix, hint, hits);
    return { start: p, end: p + exact.length, how: "exact" };
  }

  // 2. Same, with whitespace collapsed on both sides (re-rendered markdown).
  const norm = normalize(text);
  const nExact = squash(exact).trim();
  if (nExact) {
    const nHits = occurrences(norm.text, nExact);
    if (nHits.length) {
      const nHint = norm.map.findIndex((raw) => raw >= hint);
      const p =
        nHits.length === 1
          ? nHits[0]
          : best(norm.text, nExact.length, squash(prefix), squash(suffix), nHint < 0 ? 0 : nHint, nHits);
      const end = p + nExact.length;
      return { start: norm.map[p], end: norm.map[end - 1] + 1, how: "normalized" };
    }
  }

  // 3. Prefix and suffix still found close together: the quote was edited.
  const pre = prefix.slice(-CONTEXT_PROBE);
  const suf = suffix.slice(0, CONTEXT_PROBE);
  if (pre.trim().length >= 4 && suf.trim().length >= 4) {
    const maxGap = Math.max(3 * exact.length, 16);
    let pick: Located | null = null;
    let dist = Infinity;
    for (const p of occurrences(text, pre)) {
      const s = p + pre.length;
      const e = text.indexOf(suf, s);
      if (e <= s || e - s > maxGap) continue;
      if (!text.slice(s, e).trim()) continue;
      const d = Math.abs(s - hint);
      if (d < dist) {
        dist = d;
        pick = { start: s, end: e, how: "context" };
      }
    }
    if (pick) return pick;
  }

  // 4. The offset hint, only while some context around it still matches.
  const { start, end } = anchor;
  if (Number.isFinite(start) && Number.isFinite(end) && end > start && end <= text.length) {
    const tail = prefix.slice(-HINT_PROBE);
    const head = suffix.slice(0, HINT_PROBE);
    const before = tail.trim() && text.slice(Math.max(0, start - tail.length), start) === tail;
    const after = head.trim() && text.slice(end, end + head.length) === head;
    if (before || after) return { start, end, how: "hint" };
  }

  return null;
}

// ── DOM ──────────────────────────────────────────────────────────────────────

/** Range over [start, end) of *root*'s textContent, or null when out of bounds. */
export function rangeFromOffsets(root: Node, start: number, end: number): Range | null {
  const doc = root.ownerDocument ?? document;
  const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const range = doc.createRange();
  let pos = 0;
  let started = false;
  let node = walker.nextNode() as Text | null;
  while (node) {
    const len = node.data.length;
    // Never start in an empty node: it can sit outside the element with the text.
    if (!started && start <= pos + len && (start < pos + len || end === start)) {
      range.setStart(node, start - pos);
      started = true;
    }
    if (started && end <= pos + len) {
      range.setEnd(node, end - pos);
      return range;
    }
    pos += len;
    node = walker.nextNode() as Text | null;
  }
  return null;
}

/**
 * The element an anchor inside *target* is measured on: the anchor root that
 * holds *inner* (a selection), else the first anchor root, else the target.
 */
export function anchorRootOf(target: HTMLElement, inner?: Node | null): HTMLElement {
  if (inner) {
    let el: HTMLElement | null = inner instanceof HTMLElement ? inner : inner.parentElement;
    while (el && el !== target) {
      if (el.hasAttribute(ANCHOR_ROOT_ATTR)) return el;
      el = el.parentElement;
    }
    return target;
  }
  return target.querySelector<HTMLElement>(`[${ANCHOR_ROOT_ATTR}]`) ?? target;
}

/**
 * Find *anchor* inside a target element: on its anchor root first, then on
 * the whole element (anchors taken across the root, or before roots existed).
 */
export function resolveAnchor(target: HTMLElement, anchor: TextAnchor): { range: Range; how: LocateHow } | null {
  const roots = [anchorRootOf(target)];
  if (roots[0] !== target) roots.push(target);
  for (const root of roots) {
    const hit = locate(root.textContent ?? "", anchor);
    if (!hit) continue;
    const range = rangeFromOffsets(root, hit.start, hit.end);
    if (range) return { range, how: hit.how };
  }
  return null;
}

export function isTextAnchor(v: unknown): v is TextAnchor {
  return Boolean(v) && typeof (v as TextAnchor).exact === "string";
}
