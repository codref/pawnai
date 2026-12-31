// Golden cases for Pawn Reader (docs/READER.md): the text the portal measures
// anchors on, for the Markdown an article can hold, and anchors taken from it.
// The Kotlin app must build the same text (whitespace runs collapsed) and find
// the same quotes, or highlights made on one side would be lost on the other.
//
// `UPDATE_CONTRACTS=1 make portal-test` rewrites contracts/reader/anchors.json.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { locate, normalize, type TextAnchor } from "./anchoring";
import { renderMarkdown } from "./markdown";

const FILE = resolve(__dirname, "../../../contracts/reader/anchors.json");

const MARKDOWN: Record<string, string> = {
  paragraphs: "The agency urges a *rapid* move to **post-quantum** key\nexchange.\n\nSecond paragraph.",
  headings: "# One\n\nText\n\n## Two `code`\n\nSetext\n======\n\nMore",
  lists: "- one\n- two\n  - nested *a*\n  - nested b\n\n1. first\n2. second\n\n   with a paragraph\n",
  links: "See [the paper](https://e.example/p \"title\") or https://auto.example/x?a=1&b=2 and <https://angle.example>.",
  images: "Before ![alt text](https://e.example/i.png) after\n\n![only](https://e.example/j.png \"cap\")\n\nEnd",
  code: "Run `a < b` now\n\n```js\nif (a && b) {\n  go();\n}\n```\n\n    indented code\n\nDone",
  quote: "> quoted *text*\n> goes on\n>\n> second\n\nafter",
  table: "| Name | Size |\n|------|-----:|\n| Kyber | 1 KB |\n| RSA | **big** |\n\nafter",
  entities: "Tom &amp; Jerry &copy; 2026 &mdash; 5 &lt; 6 \\*literal\\* &#8217;",
  breaks: "line one  \nline two\\\nline three\n\n---\n\nafter the rule",
  strike: "This is ~~gone~~ here.",
  wikilinks: "Read [[Notes/PQC|my note]] and [[Goals]] too.",
  html: "Water is H<sub>2</sub>O<br>and <em>so on</em>.\n\n<div>A block</div>\n\nend <!-- hidden --> here",
  scripts: "Safe<script>alert(1)</script> text<style>p{}</style>.",
  unicode: "Perché l’università è così “bella” — 日本語 🙂 fine.",
  // A chapter of a book, as the reader makes it from XHTML (reader-core Html.kt).
  book: "# One \\& only\n\nThe <em>first</em>line of\\*stars\\* and \\_lines\\_, 1 \\< 2\u00a0metres.\\\n\\- not a list\n\n1\\. Not a list either<sup>[1](epub:OEBPS/text/notes.xhtml#n1)</sup>. See \\[\u2060\\[brackets\\]\\] at https\\://e.example/a\\_b?c=%C3%A9.\n\n![The \\[old\\] map](epub:OEBPS/img/a%20map.png)\n\n- alpha\n- beta\n\n  more beta\n\n  3. nested\n\n| Name | Size |  |\n| --- | --- | --- |\n| Tide \\| low | 2 m | odd |\n\n```\nif (a < b) {\n  go();\n}\n```\n\n> Quoted.\n>\n> Twice.\n\nAfter an empty anchor. Softly.",
  footnote: "A claim[1] and [undefined ref] stay.\n\n[1]: https://e.example/one\n\nNext",
};

/** [quote, text to insert before it, or null] per case. */
const QUOTES: [string, string][] = [
  ["paragraphs", "rapid move to post-quantum key exchange"],
  ["paragraphs", "exchange. Second"],
  ["lists", "nested a nested b"],
  ["table", "Kyber 1 KB"],
  ["code", "a < b"],
  ["entities", "Tom & Jerry"],
  ["unicode", "“bella” — 日本語 🙂"],
  ["book", "Not a list either1. See"],
  ["book", "Tide | low 2 m odd"],
];

function textOf(markdown: string): string {
  const root = document.createElement("div");
  root.innerHTML = renderMarkdown(markdown);
  return normalize(root.textContent ?? "").text.trim();
}

function anchorIn(text: string, quote: string): TextAnchor {
  const start = text.indexOf(quote);
  if (start < 0) throw new Error(`not in the text: ${quote}`);
  const end = start + quote.length;
  return { exact: quote, prefix: text.slice(Math.max(0, start - 32), start), suffix: text.slice(end, end + 32), start, end };
}

/** Texts changed after the note was made, and what `locate` must answer. */
function locateCases() {
  const base = "The team agreed on a Q4 launch. Ana owns the budget, Davide drafts the plan. Ana owns the budget again.";
  const second = base.lastIndexOf("Ana owns");
  const at = (start: number, end: number): TextAnchor => ({
    exact: base.slice(start, end),
    prefix: base.slice(Math.max(0, start - 32), start),
    suffix: base.slice(end, end + 32),
    start,
    end,
  });
  const budget = at(second, second + 19);
  return [
    { name: "exact", text: base, anchor: at(9, 30) },
    { name: "moved", text: `Intro.\n${base}`, anchor: at(9, 30) },
    { name: "repeated", text: base, anchor: budget },
    { name: "whitespace", text: base.replace(/ /g, "\n  "), anchor: at(9, 30) },
    { name: "edited", text: base.replace("on a Q4 launch", "on a Q1 start"), anchor: at(9, 30) },
    { name: "gone", text: "Nothing of it is left here at all.", anchor: at(9, 30) },
    { name: "empty", text: base, anchor: { exact: " ", prefix: "", suffix: "", start: 0, end: 1 } },
  ].map((c) => ({ ...c, found: locate(c.text, c.anchor) }));
}

function build() {
  const texts = Object.fromEntries(Object.entries(MARKDOWN).map(([k, md]) => [k, { markdown: md, text: textOf(md) }]));
  return {
    texts,
    anchors: QUOTES.map(([name, quote]) => ({ case: name, anchor: anchorIn(texts[name].text, quote) })),
    locate: locateCases(),
  };
}

describe("reader contract", () => {
  it("matches contracts/reader/anchors.json", () => {
    const now = `${JSON.stringify(build(), null, 2)}\n`;
    if (process.env.UPDATE_CONTRACTS) writeFileSync(FILE, now);
    expect(JSON.parse(readFileSync(FILE, "utf8"))).toEqual(JSON.parse(now));
  });

  it("finds those anchors in the page's own text", () => {
    for (const [name, quote] of QUOTES) {
      const root = document.createElement("div");
      root.innerHTML = renderMarkdown(MARKDOWN[name]);
      const raw = root.textContent ?? "";
      const hit = locate(raw, anchorIn(textOf(MARKDOWN[name]), quote));
      expect(hit && normalize(raw.slice(hit.start, hit.end)).text, `${name}: ${quote}`).toBe(quote);
    }
  });
});
