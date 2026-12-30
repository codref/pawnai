import { describe, expect, it } from "vitest";
import { highlightLines, sourceLang, sourceLines } from "./sourceView";
import { renderMarkdown } from "./markdown";

function plain(html: string): string {
  const el = document.createElement("div");
  el.innerHTML = html;
  return el.textContent ?? "";
}

describe("highlightLines", () => {
  it.each([
    "",
    "one",
    "one\n",
    "one\n\n",
    "\n\none",
    "a\r\nb\r\n",
    "---\ntitle: T\ntags: [a, b]\nlist:\n  - x\n---\n\n# H\n\ntext",
    "---\na: 1\n---",
    "---\na: 1\n---\n",
    "---\na: 1\n---\n\n",
    "---\na: 1\n---\n\n\n",
    "```js\nconst a = '<b>';\n\n```\n\n| a | b |\n|---|---|\n| 1 | & |\n\n- [ ] x\n> q\n> r",
  ])("keeps every line and character: %j", (text) => {
    for (const lang of ["markdown", "yaml", "text"] as const)
      expect(highlightLines(text, lang).map(plain)).toEqual(sourceLines(text));
  });

  it("escapes markup", () => {
    for (const lang of ["markdown", "yaml", "text"] as const)
      expect(highlightLines('<img src=x onerror="y">', lang).join("")).not.toContain("<img");
  });

  it("marks up syntax", () => {
    const [head, , bold] = highlightLines("# Title\n\n**b** `c`", "markdown");
    expect(head).toContain("sx-heading");
    expect(bold).toContain("sx-strong");
    expect(bold).toContain("sx-code");
    expect(highlightLines("---\ntitle: T\n---\nx", "markdown")[1]).toContain('<span class="sx-key">title</span>');
  });
});

it("picks the language from the file name", () => {
  expect(["a.md", "a.md.enc", "b.yml", "c.base", "d.csv"].map(sourceLang)).toEqual([
    "markdown",
    "markdown",
    "yaml",
    "yaml",
    "text",
  ]);
});

describe("task lists", () => {
  it("marks boxes and keeps the text, which annotations anchor on", () => {
    const html = renderMarkdown("- [ ] open\n- [x] **done**\n- [link](https://x.org)\n- plain [ ] no");
    const el = document.createElement("div");
    el.innerHTML = html;
    expect(el.querySelectorAll("li.task")).toHaveLength(2);
    expect(el.querySelectorAll(".task-mark.done")).toHaveLength(1);
    expect(el.querySelector("li")?.textContent).toBe("[ ] open");
  });
});
