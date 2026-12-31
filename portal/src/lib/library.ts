// Library console helpers (docs/LIBRARY.md#console): the command bar's query
// tokens, the keyboard/shift-click selection model, and small formatters.
// Pure functions so they are unit-tested (library.test.ts).

import type { LibraryShelf } from "@/api";

/** Drag payload type for library rows (JSON list of ids). */
export const DRAG_TYPE = "application/x-pawn-library";

export interface QueryToken {
  key: "" | "tag" | "site" | "status" | "before" | "after" | "col" | "lang" | "is" | "kind";
  value: string;
  raw: string;
}

const KEYS = new Set(["tag", "site", "status", "before", "after", "col", "lang", "is", "kind"]);

/** Split the command bar into tokens: `tag:pqc site:"schneier.com" words`. */
export function parseQuery(q: string): QueryToken[] {
  const out: QueryToken[] = [];
  for (const raw of q.match(/\S+:"[^"]*"|\S+/g) ?? []) {
    const i = raw.indexOf(":");
    const key = i > 0 ? raw.slice(0, i) : "";
    if (key && KEYS.has(key)) {
      out.push({ key: key as QueryToken["key"], value: raw.slice(i + 1).replace(/^"|"$/g, ""), raw });
    } else {
      out.push({ key: "", value: raw, raw });
    }
  }
  return out;
}

/** Add or replace a `key:value` token (a tag token is added, never replaced). */
export function withToken(q: string, key: QueryToken["key"], value: string): string {
  const tokens = parseQuery(q).filter((t) => key === "tag" || t.key !== key);
  if (!tokens.some((t) => t.key === key && t.value === value)) {
    const v = /\s/.test(value) ? `"${value}"` : value;
    tokens.push({ key, value, raw: `${key}:${v}` });
  }
  return tokens.map((t) => t.raw).join(" ");
}

export function withoutToken(q: string, raw: string): string {
  return parseQuery(q)
    .filter((t) => t.raw !== raw)
    .map((t) => t.raw)
    .join(" ");
}

/** Selection after a click on row `index`: plain picks one, ctrl toggles,
 * shift extends from the anchor. Returns the new set and anchor. */
export function clickSelect(
  ids: string[],
  selected: ReadonlySet<string>,
  anchor: number,
  index: number,
  mods: { shift?: boolean; toggle?: boolean },
): { selected: Set<string>; anchor: number } {
  if (index < 0 || index >= ids.length) return { selected: new Set(selected), anchor };
  if (mods.shift && anchor >= 0 && anchor < ids.length) {
    const [a, b] = anchor < index ? [anchor, index] : [index, anchor];
    const next = mods.toggle ? new Set(selected) : new Set<string>();
    for (let i = a; i <= b; i++) next.add(ids[i]);
    return { selected: next, anchor };
  }
  if (mods.toggle) {
    const next = new Set(selected);
    if (next.has(ids[index])) next.delete(ids[index]);
    else next.add(ids[index]);
    return { selected: next, anchor: index };
  }
  return { selected: new Set([ids[index]]), anchor: index };
}

/** Move the focus row by `delta`, clamped to the list. */
export function moveFocus(ids: string[], focus: string, delta: number): string {
  if (!ids.length) return "";
  const i = ids.indexOf(focus);
  const next = i < 0 ? (delta > 0 ? 0 : ids.length - 1) : Math.min(ids.length - 1, Math.max(0, i + delta));
  return ids[next];
}

/** A position between two neighbours, for drag-reordering in a collection. */
export function positionBetween(before: number | null, after: number | null): number {
  if (before === null && after === null) return 1;
  if (before === null) return (after as number) - 1;
  if (after === null) return before + 1;
  return (before + after) / 2;
}

export function ageLabel(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "";
  const t = Date.parse(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, (now - t) / 1000);
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))}m`;
  if (s < 86400) return `${Math.round(s / 3600)}h`;
  if (s < 86400 * 60) return `${Math.round(s / 86400)}d`;
  return `${Math.round(s / (86400 * 30))}mo`;
}

export function clock(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.round(seconds ?? 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** Status LED for a row: what the operator should notice first. */
export function ledOf(item: {
  status: string;
  check_status: string;
  enrich_status: string;
  saved_at: string | null;
  triaged_at: string | null;
}, now = Date.now()): "dead" | "fresh" | "unread" | "read" | "archived" | "busy" {
  if (["dead", "moved", "changed"].includes(item.check_status)) return "dead";
  if (item.status === "archived") return "archived";
  if (item.enrich_status === "running" || item.enrich_status === "pending") return "busy";
  if (item.status === "read") return "read";
  const saved = item.saved_at ? Date.parse(item.saved_at.endsWith("Z") ? item.saved_at : `${item.saved_at}Z`) : 0;
  if (!item.triaged_at && now - saved < 18 * 3600_000) return "fresh";
  return "unread";
}

export const SHELF_LABELS: Record<LibraryShelf, string> = {
  all: "All",
  intake: "Intake",
  untagged: "Untagged",
  duplicates: "Duplicates",
  dead: "Dead / changed",
  stale: "Stale",
  listen: "Listen queue",
  music: "Music",
  podcasts: "Podcasts",
  books: "Books",
  archived: "Archived",
};

/** Why the last narration failed, from the item's activity log ("" when unknown). */
export function narrationFailure(log: string[] | null | undefined): string {
  const line = [...(log ?? [])].reverse().find((l) => l.includes("[listen]"));
  return /\[listen\] failed: (.+)$/.exec(line ?? "")?.[1] ?? "";
}
