import { describe, expect, it } from "vitest";
import type { WebNote } from "@/api/types";
import { groupByPage, hasTag, tagCounts } from "./webNotes";

function note(p: Partial<WebNote>): WebNote {
  return {
    id: p.id ?? "n",
    url: p.url ?? "https://a.example/x",
    page_url: p.page_url ?? p.url ?? "https://a.example/x",
    page_title: p.page_title ?? "",
    anchor: p.anchor ?? null,
    quote: p.quote ?? "",
    body_md: p.body_md ?? "",
    tags: p.tags ?? [],
    color: p.color ?? null,
    side_chat_id: null,
    created_at: p.created_at ?? "2026-12-01T10:00:00Z",
    updated_at: null,
  };
}

describe("groupByPage", () => {
  it("groups by canonical url, newest page first, notes in page order", () => {
    const pages = groupByPage([
      note({ id: "a2", url: "https://a.example/x", anchor: { exact: "b", prefix: "", suffix: "", start: 50, end: 51 }, created_at: "2026-12-03T10:00:00Z", page_url: "https://a.example/x?utm_source=f", page_title: "A" }),
      note({ id: "b1", url: "https://www.b.example/y", created_at: "2026-12-02T10:00:00Z" }),
      note({ id: "a1", url: "https://a.example/x", anchor: { exact: "a", prefix: "", suffix: "", start: 10, end: 11 }, created_at: "2026-12-01T10:00:00Z" }),
    ]);
    expect(pages.map((p) => p.url)).toEqual(["https://a.example/x", "https://www.b.example/y"]);
    expect(pages[0].notes.map((n) => n.id)).toEqual(["a1", "a2"]);
    expect(pages[0].title).toBe("A");
    expect(pages[0].openUrl).toBe("https://a.example/x?utm_source=f");
    expect(pages[1].title).toBe("b.example");
  });
});

describe("books", () => {
  it("orders a book's notes by chapter first and names the source", () => {
    const at = (part: number, start: number) => ({ exact: "x", prefix: "", suffix: "", start, end: start + 1, part });
    const url = "book:0123456789abcdef0123456789abcdef";
    const [page] = groupByPage([note({ id: "late", url, anchor: at(3, 5) }), note({ id: "early", url, anchor: at(1, 900) })]);
    expect(page.notes.map((n) => n.id)).toEqual(["early", "late"]);
    expect(page.host).toBe("book on the e-reader");
  });
});

describe("tags", () => {
  it("counts and matches parents", () => {
    const notes = [note({ tags: ["work/acme"] }), note({ tags: ["work/acme", "read"] })];
    expect(tagCounts(notes)[0]).toEqual({ tag: "work/acme", count: 2 });
    expect(hasTag(["work/acme"], "work")).toBe(true);
    expect(hasTag(["workshop"], "work")).toBe(false);
  });
});
