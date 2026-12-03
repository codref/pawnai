// Pulse feeds → blocks: maps a pulse's display spec and entries to table
// columns / rows, chart series, and the text Pawn and the composer get.
import type { PulseDisplay, PulseEntry, PulseRun } from "@/api";
import { guessColumns, isUrl, type BlockColumn, type Row } from "./blocks";

const TITLE_NAMES = ["title", "name", "headline", "subject", "label", "summary", "text"];
const LINK_NAMES = ["url", "link", "href", "permalink", "page"];

/** Pseudo-fields every feed row carries next to the entry's own data. */
export const META_COLUMNS: BlockColumn[] = [
  { field: "_first_seen", label: "first seen", type: "date" },
  { field: "_changed", label: "changed", type: "date", hidden: true },
];

export function entryTitle(data: Record<string, unknown>, display?: PulseDisplay | null): string {
  const keys = [display?.title, ...TITLE_NAMES, "id"].filter(Boolean) as string[];
  for (const k of keys) {
    const v = data[k];
    if (v !== null && v !== undefined && v !== "") return String(v);
  }
  return JSON.stringify(data).slice(0, 160);
}

export function entryLink(data: Record<string, unknown>, display?: PulseDisplay | null): string | null {
  const keys = [display?.link, ...LINK_NAMES, "id"].filter(Boolean) as string[];
  for (const k of keys) if (isUrl(data[k])) return data[k] as string;
  return null;
}

/** Table columns: the title (linked) first, then the spec's columns, then first-seen. */
export function feedColumns(display: PulseDisplay | null | undefined, entries: PulseEntry[]): BlockColumn[] {
  const rows = entries.map((e) => e.data);
  if (!display) {
    const guessed = guessColumns(rows);
    const title = guessed.find((c) => TITLE_NAMES.includes(c.field.toLowerCase()));
    const link = guessed.find((c) => c.type === "link" && LINK_NAMES.includes(c.field.toLowerCase()));
    const rest = guessed.filter((c) => c !== title);
    return [
      ...(title ? [{ ...title, type: "title" as const, link: link?.field ?? null }] : []),
      ...rest,
      ...META_COLUMNS,
    ];
  }
  const titleField = display.title ?? entries.find(() => true)?.key ?? "id";
  const cols: BlockColumn[] = [
    { field: titleField, label: titleField, type: "title", link: display.link },
  ];
  for (const c of display.columns ?? []) {
    if (c.field === titleField) continue;
    cols.push({
      field: c.field,
      label: c.label || c.field,
      type: c.type,
      spark: c.chart === "spark",
      hidden: !!c.hidden,
    });
  }
  return [...cols, ...META_COLUMNS];
}

export type FeedRow = Row & {
  __key: string;
  __entry: PulseEntry;
  __history: Record<string, number[]>;
};

export function feedRows(entries: PulseEntry[]): FeedRow[] {
  return entries.map((e) => {
    const history: Record<string, number[]> = {};
    for (const point of e.history ?? []) {
      for (const [k, v] of Object.entries(point)) {
        if (k === "t" || typeof v !== "number") continue;
        (history[k] ??= []).push(v);
      }
    }
    return {
      ...e.data,
      _first_seen: e.first_seen_at,
      _changed: e.changed_at,
      __key: e.key,
      __entry: e,
      __history: history,
    };
  });
}

/** A run-series value: `count` / `new` / … or `field.max|min|avg|sum` from the metrics. */
export function runValue(run: PulseRun, y: string): number {
  const [field, agg] = y.split(".");
  if (agg) return run.metrics?.[field]?.[agg as "max"] ?? NaN;
  const v = (run as unknown as Record<string, unknown>)[field];
  return typeof v === "number" ? v : NaN;
}

export function chartLabel(y: string): string {
  const [field, agg] = y.split(".");
  if (!agg) return { count: "entries", new: "new per run", changed: "changed per run", gone: "gone per run", alerted: "alerts" }[field] ?? field;
  return `${field} (${agg})`;
}

/** `title — url (score 589)` lines, for Discuss / the composer. */
export function entryLine(e: PulseEntry, display?: PulseDisplay | null): string {
  const title = entryTitle(e.data, display);
  const link = entryLink(e.data, display);
  const extras = (display?.columns ?? [])
    .filter((c) => (c.type === "number" || c.type === "tag" || c.type === "date") && !c.hidden)
    .map((c) => (e.data[c.field] !== undefined && e.data[c.field] !== "" ? `${c.label || c.field} ${e.data[c.field]}` : ""))
    .filter(Boolean);
  return `${link ? `[${title}](${link})` : title}${extras.length ? ` (${extras.join(", ")})` : ""}`;
}

export function discussDraft(pulseName: string, entries: PulseEntry[], display?: PulseDisplay | null): string {
  const lines = entries.slice(0, 20).map((e) => `> - ${entryLine(e, display)}`);
  return `From pulse **${pulseName}**:\n${lines.join("\n")}\n\n`;
}
