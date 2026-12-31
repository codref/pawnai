// Books kept on the e-reader (docs/LIBRARY.md#books). Their address is
// `book:<hash of the file>`: no web page stands behind it, so whatever would
// open a page opens the book in the Library console instead.
import type { BookMark, BookOutline, BookPart } from "@/api/types";
import { openLibrary } from "@/router";
import { useAnnotationsStore } from "@/stores/annotations";
import { useLibraryStore } from "@/stores/library";
import { notifyError } from "@/lib/errors";
import { api } from "@/api";

export { isBook } from "@/lib/bookRef";

/** Show the book in the Library; with *part* its text, at *mark* when given. */
export async function openBook(ref: string, at: { part?: number | null; mark?: string } = {}): Promise<void> {
  const lib = useLibraryStore();
  try {
    const item = await api().libraryLookup(ref);
    if (!item) throw new Error("That book is no longer in the library");
    lib.inspectorTab = at.part === undefined || at.part === null ? "info" : "read";
    openLibrary();
    await lib.show(item, at.part ?? null);
    if (at.mark) useAnnotationsStore().requestFocus(at.mark);
  } catch (e) {
    notifyError(e, "Open book");
  }
}

export interface MarkGroup {
  part: number;
  title: string;
  marks: BookMark[];
}

/** The marks by chapter, in reading order (the server sorts them). */
export function marksByPart(outline: BookOutline): MarkGroup[] {
  const names = new Map(outline.parts.map((p) => [p.part, p.title]));
  const out: MarkGroup[] = [];
  for (const m of outline.marks) {
    let g = out[out.length - 1];
    if (g?.part !== m.part) {
      g = { part: m.part, title: names.get(m.part) ?? `Part ${m.part + 1}`, marks: [] };
      out.push(g);
    }
    g.marks.push(m);
  }
  return out;
}

/** How much of the text has arrived from the e-reader; "" once it all has. */
export function arriving(parts: Pick<BookPart, "here">[]): string {
  const here = parts.filter((p) => p.here).length;
  return here === parts.length ? "" : `${here} of ${parts.length} chapters here; the rest comes when the reader syncs`;
}

/** The part to read first: the asked one, else the first with a mark, else the first with text. */
export function firstPart(outline: BookOutline, asked: number | null): number {
  if (asked !== null && outline.parts.some((p) => p.part === asked)) return asked;
  const here = outline.parts.filter((p) => p.here);
  return (here.find((p) => p.marks) ?? here.find((p) => p.chars > 400) ?? here[0] ?? outline.parts[0])?.part ?? 0;
}
