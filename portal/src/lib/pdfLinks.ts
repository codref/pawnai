// Links to one page of a PDF: `[[file.pdf#page=3|label]]`, as Obsidian writes them.
import { shallowRef } from "vue";

export interface PageRequest {
  key: string;
  page: number;
  at: number;
}

/** The page an open (or opening) PDF tab should show. */
export const pageRequest = shallowRef<PageRequest | null>(null);

/** Page number of a wikilink target ("a.pdf#page=3"), or null. */
export function pageOf(target: string): number | null {
  const n = Number(/#(?:.*&)?page=(\d+)/i.exec(target)?.[1]);
  return n > 0 ? n : null;
}

export function requestPage(key: string, page: number): void {
  pageRequest.value = { key, page, at: Date.now() };
}

/** `[[Research/a.pdf#page=3|a.pdf, p. 3]]` */
export function sourceLink(key: string, page?: number): string {
  // "|" and brackets end a wikilink label.
  const name = (key.split("/").pop() ?? key).replace(/[[\]|]/g, " ");
  return page ? `[[${key}#page=${page}|${name}, p. ${page}]]` : `[[${key}|${name}]]`;
}
