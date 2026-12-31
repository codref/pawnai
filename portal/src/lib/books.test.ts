import { describe, expect, it } from "vitest";
import type { BookMark, BookOutline } from "@/api/types";
import { arriving, firstPart, isBook, marksByPart } from "./books";
import { renderMarkdown } from "./markdown";

const mark = (id: string, part: number): BookMark => ({
  id, part, start: 0, end: 4, label: "", quote: "q", body_md: "", color: "yellow", answer: "", unread_ink: false, side_chat_id: "", pdf_page: null,
});
const part = (n: number, o: Partial<BookOutline["parts"][number]> = {}) => ({
  part: n, title: `Chapter ${n}`, level: 1, pages: "", chars: 5000, here: true, summary: "", marks: 0, ...o,
});

describe("books", () => {
  it("knows a book's address from a web page's", () => {
    expect(isBook("book:0123456789abcdef0123456789abcdef")).toBe(true);
    for (const url of ["https://a.example/book:0123456789abcdef", "book:", "podcast:0123456789abcdef", "", null]) expect(isBook(url)).toBe(false);
  });

  it("groups marks by chapter, also when a chapter is gone", () => {
    const groups = marksByPart({ id: "x", toc: [], parts: [part(0), part(2)], marks: [mark("a", 0), mark("b", 0), mark("c", 7)] });
    expect(groups.map((g) => [g.title, g.marks.map((m) => m.id)])).toEqual([["Chapter 0", ["a", "b"]], ["Part 8", ["c"]]]);
  });

  it("opens at the asked chapter, else at the first with a mark or real text", () => {
    const o = (parts: BookOutline["parts"]): BookOutline => ({ id: "x", toc: [], parts, marks: [] });
    expect(firstPart(o([part(0), part(1)]), 1)).toBe(1);
    expect(firstPart(o([part(0), part(1, { marks: 2 })]), 9)).toBe(1);
    expect(firstPart(o([part(0, { chars: 20 }), part(1)]), null)).toBe(1);
    expect(firstPart(o([part(0, { here: false }), part(1, { here: false })]), null)).toBe(0);
    expect(arriving([part(0), part(1, { here: false })])).toContain("1 of 2");
    expect(arriving([part(0)])).toBe("");
  });

  it("renders pictures and links into the file as inert", () => {
    const box = document.createElement("div");
    box.innerHTML = renderMarkdown("Text<sup>[1](epub:notes.xhtml#n1)</sup>\n\n![The pier](epub:img/a.png)");
    expect(box.querySelector("a")?.hasAttribute("href")).toBe(false);
    expect(box.querySelector("img")?.hasAttribute("src")).toBe(false);
    expect(box.querySelector("img")?.alt).toBe("The pier");
  });
});
