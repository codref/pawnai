// Paints annotation highlights with the CSS Custom Highlight API: Ranges over
// the rendered text, no DOM changes, so markdown-it/DOMPurify output and v-html
// re-renders stay untouched. Each annotatable view registers its ranges as a
// "host"; the manager merges them into one Highlight per colour (styled by
// ::highlight(pawn-ann-*) in styles.css). Without the API nothing is painted
// and the margin markers still work.

export const ANNOTATION_COLORS = ["yellow", "green", "blue", "pink", "purple"] as const;
export type AnnotationColor = (typeof ANNOTATION_COLORS)[number];
export const DEFAULT_COLOR: AnnotationColor = "yellow";

export interface HighlightEntry {
  annId: string;
  color: string | null;
  range: Range;
}

const hosts = new Map<string, HighlightEntry[]>();
let activeId = "";
const ACTIVE = "pawn-ann-active";
let painted = new Set<string>();

export function highlightsSupported(): boolean {
  return typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined";
}

export function colorOf(color: string | null | undefined): AnnotationColor {
  return (ANNOTATION_COLORS as readonly string[]).includes(color ?? "") ? (color as AnnotationColor) : DEFAULT_COLOR;
}

function repaint(): void {
  if (!highlightsSupported()) return;
  const buckets = new Map<string, Range[]>();
  const add = (name: string, r: Range) => buckets.set(name, [...(buckets.get(name) ?? []), r]);
  for (const entries of hosts.values()) {
    for (const e of entries) {
      add(`pawn-ann-${colorOf(e.color)}`, e.range);
      if (e.annId === activeId) add(ACTIVE, e.range);
    }
  }
  for (const name of painted) if (!buckets.has(name)) CSS.highlights.delete(name);
  for (const [name, ranges] of buckets) {
    const h = new Highlight(...ranges);
    if (name === ACTIVE) h.priority = 1;
    CSS.highlights.set(name, h);
  }
  painted = new Set(buckets.keys());
}

export function register(hostId: string, entries: HighlightEntry[]): void {
  if (entries.length) hosts.set(hostId, entries);
  else hosts.delete(hostId);
  repaint();
}

export function unregister(hostId: string): void {
  if (hosts.delete(hostId)) repaint();
}

/** Outline one annotation (being edited, or just jumped to); "" clears. */
export function setActive(annId: string): void {
  if (activeId === annId) return;
  activeId = annId;
  repaint();
}

export function rangeOf(annId: string): Range | undefined {
  for (const entries of hosts.values()) {
    const e = entries.find((x) => x.annId === annId);
    if (e) return e.range;
  }
  return undefined;
}

function caretAt(x: number, y: number): { node: Node; offset: number } | null {
  const doc = document as Document & {
    caretRangeFromPoint?: (x: number, y: number) => Range | null;
  };
  if (typeof doc.caretPositionFromPoint === "function") {
    const p = doc.caretPositionFromPoint(x, y);
    return p ? { node: p.offsetNode, offset: p.offset } : null;
  }
  if (typeof doc.caretRangeFromPoint === "function") {
    const r = doc.caretRangeFromPoint(x, y);
    return r ? { node: r.startContainer, offset: r.startOffset } : null;
  }
  return null;
}

function inRects(range: Range, x: number, y: number): boolean {
  for (const r of Array.from(range.getClientRects())) {
    if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return true;
  }
  return false;
}

/** The annotation painted under viewport point (x, y): the shortest range wins. */
export function hitTest(x: number, y: number): string | null {
  const caret = caretAt(x, y);
  let pick: HighlightEntry | null = null;
  let size = Infinity;
  for (const entries of hosts.values()) {
    for (const e of entries) {
      let hit = false;
      if (caret) {
        try {
          hit = e.range.isPointInRange(caret.node, caret.offset) && inRects(e.range, x, y);
        } catch {
          hit = false;
        }
      } else hit = inRects(e.range, x, y);
      if (!hit) continue;
      const len = e.range.toString().length;
      if (len < size) {
        size = len;
        pick = e;
      }
    }
  }
  return pick?.annId ?? null;
}
