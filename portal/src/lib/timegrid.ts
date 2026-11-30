// Pure layout for the Day and Week grids. Times are minutes from midnight.
// Overlap columns are the Outlook-style algorithm from the Obsidian Day view.

export interface TimeSpan {
  start: number;
  end: number;
  /** Tie-break when two spans share a start and an end (session vs event). */
  kind?: string;
}

export type TimePlacement<T extends TimeSpan = TimeSpan> = T & {
  col: number;
  cols: number;
};

const DAY_MINUTES = 24 * 60;

/** Greedy columns plus a shared width for each overlap cluster. */
export function layoutOverlaps<T extends TimeSpan>(spans: T[]): TimePlacement<T>[] {
  if (!spans.length) return [];
  const sorted = [...spans].sort(
    (a, b) => a.start - b.start || b.end - a.end || (a.kind ?? "").localeCompare(b.kind ?? ""),
  );
  const colEnds: number[] = [];
  const withCol: { span: T; col: number }[] = [];
  for (const span of sorted) {
    let col = colEnds.findIndex((end) => end <= span.start);
    if (col < 0) {
      col = colEnds.length;
      colEnds.push(span.end);
    } else {
      colEnds[col] = span.end;
    }
    withCol.push({ span, col });
  }

  const n = withCol.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (i: number): number => {
    if (parent[i] !== i) parent[i] = find(parent[i]);
    return parent[i];
  };
  const unite = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const a = withCol[i].span;
      const b = withCol[j].span;
      if (a.start < b.end && b.start < a.end) unite(i, j);
    }
  }
  const clusterMax = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    clusterMax.set(root, Math.max(clusterMax.get(root) ?? 0, withCol[i].col + 1));
  }
  return withCol.map(({ span, col }, i) => ({
    ...span,
    col,
    cols: Math.max(1, clusterMax.get(find(i)) ?? col + 1),
  }));
}

/** Minutes → pixels. Default is the compact grid, 48 px per hour. */
export function minutesToPx(minutes: number, pxPerHour = 48): number {
  return (minutes / 60) * pxPerHour;
}

export function pxToMinutes(px: number, pxPerHour = 48): number {
  return (px / pxPerHour) * 60;
}

/** Snap to a grid step. 7.5 minutes on a 15-minute grid rounds to 15. */
export function snapMinutes(minutes: number, step = 15): number {
  if (!Number.isFinite(minutes) || step <= 0) return 0;
  return Math.round(minutes / step) * step;
}

function durationOf(start: number, end: number): number {
  return Math.max(0, end - start);
}

/** Move a span by *deltaMin* minutes, snapped and kept inside one day. */
export function moveSpan(
  start: number,
  end: number,
  deltaMin: number,
  step = 15,
): { start: number; end: number } {
  const dur = durationOf(start, end);
  let next = snapMinutes(start + deltaMin, step);
  if (next < 0) next = 0;
  if (next + dur > DAY_MINUTES) next = Math.max(0, DAY_MINUTES - dur);
  return { start: next, end: next + dur };
}

/** Drag the bottom edge. The span stays at least *minDuration* minutes. */
export function resizeSpan(
  start: number,
  end: number,
  edgeDeltaMin: number,
  minDuration = 15,
  step = 15,
): { start: number; end: number } {
  let nextEnd = snapMinutes(end + edgeDeltaMin, step);
  if (nextEnd < start + minDuration) nextEnd = start + minDuration;
  if (nextEnd > DAY_MINUTES) nextEnd = DAY_MINUTES;
  return { start, end: nextEnd };
}

/**
 * Move a span across a week. *deltaMin* is the change in absolute minutes
 * (a column is one day). The result stays inside ``[0, dayCount)``.
 */
export function moveAcrossDays(
  dayIndex: number,
  start: number,
  end: number,
  deltaMin: number,
  dayCount = 7,
  step = 15,
): { dayIndex: number; start: number; end: number } {
  const dur = durationOf(start, end);
  const days = Math.max(1, dayCount);
  const abs = dayIndex * DAY_MINUTES + start + deltaMin;
  const snapped = snapMinutes(abs, step);
  const max = days * DAY_MINUTES - dur;
  const clamped = Math.min(Math.max(0, snapped), Math.max(0, max));
  const day = Math.min(days - 1, Math.floor(clamped / DAY_MINUTES));
  const startMin = clamped - day * DAY_MINUTES;
  return { dayIndex: day, start: startMin, end: startMin + dur };
}
