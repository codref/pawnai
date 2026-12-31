// Web notes tool tab helpers: notes made with the browser companion
// (portal annotations with `target_kind: web`), grouped by page.

import type { WebNote } from "@/api/types";
import { parseIso } from "@/lib/time";
import { isBook } from "@/lib/bookRef";

export interface WebNotePage {
  /** Canonical URL: the group key. */
  url: string;
  /** URL to open (the one the newest note was made on). */
  openUrl: string;
  title: string;
  host: string;
  notes: WebNote[];
  /** Newest note's created_at, for ordering. */
  latest: number;
}

export function hostOf(url: string): string {
  if (isBook(url)) return "book on the e-reader";
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return url;
  }
}

function time(n: WebNote): number {
  const t = parseIso(n.created_at);
  return Number.isNaN(t) ? 0 : t;
}

/** Notes grouped per page, pages newest first, notes in page order (by offset, then time). */
export function groupByPage(notes: WebNote[]): WebNotePage[] {
  const pages = new Map<string, WebNotePage>();
  for (const n of notes) {
    let page = pages.get(n.url);
    if (!page) {
      page = { url: n.url, openUrl: n.page_url || n.url, title: "", host: hostOf(n.url), notes: [], latest: 0 };
      pages.set(n.url, page);
    }
    page.notes.push(n);
    const t = time(n);
    if (t >= page.latest) {
      page.latest = t;
      page.openUrl = n.page_url || n.url;
    }
    if (n.page_title && (!page.title || t >= page.latest)) page.title = n.page_title;
  }
  const out = [...pages.values()];
  for (const p of out) {
    if (!p.title) p.title = p.host;
    // In a book the offsets count from the start of each part.
    p.notes.sort((a, b) => (a.anchor?.part ?? 0) - (b.anchor?.part ?? 0) || (a.anchor?.start ?? 0) - (b.anchor?.start ?? 0) || time(a) - time(b));
  }
  return out.sort((a, b) => b.latest - a.latest);
}

/** Every tag in *notes* with its count, most used first. */
export function tagCounts(notes: WebNote[]): { tag: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const n of notes) for (const t of n.tags) counts.set(t, (counts.get(t) ?? 0) + 1);
  return [...counts.entries()]
    .map(([tag, count]) => ({ tag, count }))
    .sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag));
}

/** True when *tag* is one of *tags* or a parent of one (`work` matches `work/acme`). */
export function hasTag(tags: string[], tag: string): boolean {
  return tags.some((t) => t === tag || t.startsWith(`${tag}/`));
}
