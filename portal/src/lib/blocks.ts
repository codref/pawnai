// Blocks: the data side of the reusable table / chart components in
// components/blocks/. Pure functions (sort, filter, number parsing, chart
// scaling) so they are unit tested and shared by pulses, `pawn-block`
// fences in chat answers, and anything else that shows rows.

export type BlockColumnType = "title" | "text" | "number" | "link" | "date" | "image" | "tag";

export interface BlockColumn {
  field: string;
  label: string;
  type: BlockColumnType;
  /** Field holding the URL a `title` cell links to. */
  link?: string | null;
  /** Sparkline of `row.__history[field]` next to the value. */
  spark?: boolean;
  hidden?: boolean;
}

export interface ColumnFilter {
  contains?: string;
  min?: number | null;
  max?: number | null;
}

export type Row = Record<string, unknown>;

/** A number out of 589, "€ 1.299,00", "$1,299.99", "12%" (NaN when there is none). */
export function toNumber(value: unknown): number {
  if (typeof value === "number") return value;
  if (typeof value === "boolean" || value === null || value === undefined) return NaN;
  const m = String(value).match(/-?\d[\d.,']*/);
  if (!m) return NaN;
  let raw = m[0].replace(/'/g, "");
  if (raw.includes(",") && raw.includes(".")) {
    const dec = raw.lastIndexOf(",") > raw.lastIndexOf(".") ? "," : ".";
    raw = raw.split(dec === "," ? "." : ",").join("").replace(dec, ".");
  } else if (raw.includes(",")) {
    const tail = raw.split(",").pop() ?? "";
    raw = tail.length === 3 && raw.indexOf(",") > 0 ? raw.split(",").join("") : raw.replace(",", ".");
  } else if ((raw.match(/\./g) ?? []).length > 1) {
    raw = raw.split(".").join("");
  }
  const n = parseFloat(raw);
  return Number.isFinite(n) ? n : NaN;
}

export function toTime(value: unknown): number {
  if (typeof value === "number") return value < 1e12 ? value * 1000 : value;
  if (typeof value !== "string" || !value) return NaN;
  const t = Date.parse(value);
  return Number.isFinite(t) ? t : NaN;
}

export function hostOf(url: unknown): string {
  try {
    return new URL(String(url)).hostname.replace(/^www\./, "");
  } catch {
    return String(url ?? "");
  }
}

export function isUrl(value: unknown): value is string {
  return typeof value === "string" && /^https?:\/\//i.test(value);
}

/** The value a column sorts by: numbers and dates numerically, the rest as lowercase text. */
export function sortKey(value: unknown, type: BlockColumnType): number | string {
  if (type === "number") {
    const n = toNumber(value);
    return Number.isNaN(n) ? -Infinity : n;
  }
  if (type === "date") {
    const t = toTime(value);
    return Number.isNaN(t) ? -Infinity : t;
  }
  if (value === null || value === undefined) return "";
  if (type === "link") return hostOf(value).toLowerCase();
  return (typeof value === "string" ? value : JSON.stringify(value)).toLowerCase();
}

export function sortRows<T extends Row>(rows: T[], column: BlockColumn | undefined, desc: boolean): T[] {
  if (!column) return rows.slice();
  const dir = desc ? -1 : 1;
  return rows
    .map((row, i) => ({ row, i, k: sortKey(row[column.field], column.type) }))
    .sort((a, b) => {
      if (a.k === b.k) return a.i - b.i;
      // Missing values last, whatever the direction.
      if (a.k === -Infinity || a.k === "") return 1;
      if (b.k === -Infinity || b.k === "") return -1;
      return (a.k < b.k ? -1 : 1) * dir;
    })
    .map((x) => x.row);
}

function cellText(value: unknown): string {
  if (value === null || value === undefined) return "";
  return typeof value === "string" ? value : JSON.stringify(value);
}

/** Rows matching the free-text search (any visible column) and every column filter. */
export function filterRows<T extends Row>(
  rows: T[],
  columns: BlockColumn[],
  text: string,
  filters: Record<string, ColumnFilter> = {},
): T[] {
  const needle = text.trim().toLowerCase();
  const active = Object.entries(filters).filter(
    ([, f]) => !!f.contains?.trim() || (f.min !== null && f.min !== undefined) || (f.max !== null && f.max !== undefined),
  );
  if (!needle && !active.length) return rows;
  return rows.filter((row) => {
    if (needle && !columns.some((c) => cellText(row[c.field]).toLowerCase().includes(needle))) return false;
    for (const [field, f] of active) {
      const value = row[field];
      if (f.contains?.trim() && !cellText(value).toLowerCase().includes(f.contains.trim().toLowerCase())) return false;
      if ((f.min !== null && f.min !== undefined) || (f.max !== null && f.max !== undefined)) {
        const n = toNumber(value);
        if (Number.isNaN(n)) return false;
        if (f.min !== null && f.min !== undefined && n < f.min) return false;
        if (f.max !== null && f.max !== undefined && n > f.max) return false;
      }
    }
    return true;
  });
}

/** Columns for rows nobody described: every key, typed by its values. */
export function guessColumns(rows: Row[], skip: string[] = []): BlockColumn[] {
  const keys: string[] = [];
  for (const row of rows.slice(0, 50)) for (const k of Object.keys(row)) if (!k.startsWith("_") && !keys.includes(k) && !skip.includes(k)) keys.push(k);
  return keys.map((field) => {
    const values = rows.slice(0, 50).map((r) => r[field]).filter((v) => v !== null && v !== undefined && v !== "");
    let type: BlockColumnType = "text";
    if (values.length && values.every(isUrl)) type = "link";
    else if (values.length && values.every((v) => typeof v === "number" || /^\s*[-+]?[€$£]?\s*\d[\d.,' ]*\s*(%|[A-Za-z€$£]{1,4})?\s*$/.test(String(v)))) type = "number";
    else if (values.length && values.every((v) => typeof v === "string" && /^\d{4}-\d{2}-\d{2}/.test(v))) type = "date";
    return { field, label: field, type };
  });
}

export function formatNumber(value: unknown): string {
  if (typeof value === "string") return value;
  const n = toNumber(value);
  if (Number.isNaN(n)) return "";
  if (Math.abs(n) >= 10_000) return new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(n);
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(n);
}

// ── charts ────────────────────────────────────────────────────────────────

export interface ChartPoint {
  t: number;
  v: number;
}

/** SVG polyline points for *values* in a w×h box (with a pad), y flipped. */
export function linePoints(values: number[], w: number, h: number, pad = 2): string {
  const finite = values.filter((v) => Number.isFinite(v));
  if (!finite.length) return "";
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = hi - lo || 1;
  const step = values.length > 1 ? (w - 2 * pad) / (values.length - 1) : 0;
  return values
    .map((v, i) => {
      const x = pad + i * step;
      const y = Number.isFinite(v) ? h - pad - ((v - lo) / span) * (h - 2 * pad) : h - pad;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

/** Bars for *values*: x, width, y, height in a w×h box (zero-based). */
export function bars(values: number[], w: number, h: number, gap = 2): { x: number; y: number; w: number; h: number }[] {
  if (!values.length) return [];
  const hi = Math.max(0, ...values.filter((v) => Number.isFinite(v)));
  const bw = Math.max(1, (w - gap * (values.length - 1)) / values.length);
  return values.map((v, i) => {
    const bh = hi ? (Math.max(0, v) / hi) * h : 0;
    return { x: i * (bw + gap), y: h - bh, w: bw, h: bh };
  });
}

export function trend(values: number[]): "up" | "down" | "flat" {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length < 2) return "flat";
  const d = finite[finite.length - 1] - finite[0];
  return d > 0 ? "up" : d < 0 ? "down" : "flat";
}
