import { describe, expect, it } from "vitest";
import { pageOf, sourceLink } from "./pdfLinks";
import { renderMarkdown } from "./markdown";

describe("PDF page links", () => {
  it("round-trips a page through a rendered wikilink", () => {
    const link = sourceLink("Research/My Paper.pdf", 12);
    expect(link).toBe("[[Research/My Paper.pdf#page=12|My Paper.pdf, p. 12]]");
    const el = document.createElement("div");
    el.innerHTML = renderMarkdown(link);
    const a = el.querySelector<HTMLAnchorElement>("a.wikilink")!;
    expect(a.textContent).toBe("My Paper.pdf, p. 12");
    expect(pageOf(a.dataset.wikilink!)).toBe(12);
  });

  it("ignores links without a page", () => {
    expect(pageOf("a.pdf")).toBeNull();
    expect(pageOf("note#page=x")).toBeNull();
    expect(sourceLink("a.md")).toBe("[[a.md|a.md]]");
  });
});
