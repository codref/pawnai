// The mock server's one book, as the e-reader would have sent it.
import type { Annotation, BookOutline, BookPartText } from "./types";

export const MOCK_BOOK = "book:5b1f0c9a7e3d42685b1f0c9a7e3d4268";

const CHAPTERS = [
  { title: "Low water", text: "# Low water\n\nThe keeper wrote down every tide, even those nobody asked about.<sup>[1](epub:notes.xhtml#n1)</sup> He called it *the honest book*.\n\n![The pier, drawn from memory](epub:img/pier.png)\n\nBoats lay on their sides like animals that had decided to sleep where they stood.", summary: "The keeper starts a private record of the tides." },
  { title: "The instruments", text: "# The instruments\n\nWhat the instruments said was simple; what it was worth was another matter. A gauge that is never wrong is a gauge that nobody checks.\n\n- the float\n- the pen\n- the drum", summary: "" },
  { title: "Return", text: "", summary: "" },
];

export function mockOutline(id: string, anns: Annotation[]): BookOutline {
  const marks = anns
    .filter((a) => a.target_ref === MOCK_BOOK)
    .map((a) => {
      const at = a.anchor as { part?: number; start?: number; end?: number; exact?: string } | null;
      return {
        id: a.id, part: at?.part ?? 0, start: at?.start ?? 0, end: at?.end ?? 0, label: "", quote: at?.exact ?? "",
        body_md: a.body_md, color: a.color ?? "", answer: a.body_md.endsWith("?") ? "Because the reading is then taken as fact: an unchecked gauge drifts without anyone noticing." : "",
        unread_ink: false, side_chat_id: a.side_chat_id ?? "", pdf_page: null,
      };
    })
    .sort((a, b) => a.part - b.part || a.start - b.start);
  return {
    id,
    toc: CHAPTERS.map((c, part) => ({ part, level: 1, title: c.title })),
    parts: CHAPTERS.map((c, part) => ({
      part, title: c.title, level: 1, pages: "", chars: c.text.length, here: !!c.text, summary: c.summary, marks: marks.filter((m) => m.part === part).length,
    })),
    marks,
  };
}

export function mockPart(part: number): BookPartText {
  const c = CHAPTERS[part];
  return { part, title: c.title, pages: "", markdown: c.text, here: !!c.text, url: MOCK_BOOK };
}
