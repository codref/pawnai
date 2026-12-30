import { describe, expect, it } from "vitest";
import { EditorSelection, EditorState, type StateCommand } from "@codemirror/state";
import { countWords, insertCode, insertLink, insertTable, toggleHeading, toggleInline, toggleList, toggleQuote, toggleTaskDone } from "./mdEdit";
import { wikiOptions } from "./wikiComplete";

/** `«` and `»` mark the selection, `‸` a cursor. */
function run(cmd: StateCommand, marked: string): string {
  const cursor = marked.indexOf("‸");
  const a = cursor >= 0 ? cursor : marked.indexOf("«");
  const b = cursor >= 0 ? cursor : marked.indexOf("»") - 1;
  let state = EditorState.create({ doc: marked.replace(/[‸«»]/g, ""), selection: EditorSelection.single(a, b) });
  cmd({ state, dispatch: (tr) => (state = tr.state) });
  const { from, to } = state.selection.main;
  const t = state.doc.toString();
  return from === to ? `${t.slice(0, from)}‸${t.slice(from)}` : `${t.slice(0, from)}«${t.slice(from, to)}»${t.slice(to)}`;
}

const bold = toggleInline("**");
const italic = toggleInline("*");

describe("inline marks", () => {
  it.each([
    [bold, "a «b» c", "a **«b»** c"],
    [bold, "a **«b»** c", "a «b» c"],
    [bold, "a «**b**» c", "a «b» c"],
    [bold, "a « b »c", "a  **«b»** c"],
    [bold, "wo‸rd", "**wo‸rd**"],
    [bold, "**wo‸rd**", "wo‸rd"],
    [bold, "‸", "**‸**"],
    [bold, "**‸**", "‸"],
    [italic, "**«b»**", "***«b»***"],
    [italic, "***«b»***", "**«b»**"],
    [bold, "*«b»*", "***«b»***"],
    [bold, "***«b»***", "*«b»*"],
  ])("%#: %s", (cmd, from, to) => expect(run(cmd, from)).toBe(to));
});

describe("line marks", () => {
  it.each([
    [toggleList("bullet"), "«a\n\nb»", "- «a\n\n- b»"],
    [toggleList("bullet"), "«- a\n- b»", "«a\nb»"],
    [toggleList("ordered"), "«- a\n- b»", "1. «a\n2. b»"],
    [toggleList("task"), "  - a‸", "  - [ ] a‸"],
    [toggleList("task"), "‸", "- [ ] ‸"],
    [toggleTaskDone, "- [ ] a‸", "- [x] a‸"],
    [toggleTaskDone, "- [x] a‸", "- [ ] a‸"],
    [toggleTaskDone, "a‸", "- [ ] a‸"],
    [toggleQuote, "a‸", "> a‸"],
    [toggleQuote, "> a‸", "a‸"],
    [toggleHeading(2), "# a‸", "## a‸"],
    [toggleHeading(2), "## a‸", "a‸"],
  ])("%#: %s", (cmd, from, to) => {
    const strip = (s: string) => s.replace(/[«»]/g, "");
    expect(strip(run(cmd, from))).toBe(strip(to));
  });
  it("leaves out a line the selection only touches", () => {
    expect(run(toggleQuote, "«a\n»b").replace(/[«»]/g, "")).toBe("> a\nb");
  });
});

describe("inserts", () => {
  it.each([
    [insertLink, "«text»", "[text](‸)"],
    [insertLink, "«https://x.org»", "[‸](https://x.org)"],
    [insertLink, "‸", "[‸]()"],
    [insertCode, "a‸\nb", "a\n\n```\n‸\n```\n\nb"],
    [insertCode, "«a\nb»", "```‸\na\nb\n```"],
    [insertCode, "«a ``` b»", "````‸\na ``` b\n````"],
    [insertTable, "«keep»", "keep\n\n| ‸ |  |\n|---|---|\n|  |  |"],
  ])("%#: %s", (cmd, from, to) => expect(run(cmd, from)).toBe(to));
});

it("links files by the shortest name that finds them", () => {
  const link = Object.fromEntries(
    wikiOptions(["a/Note.md", "b/Note.md", "c/Only.md", "Sprig 2.0.md", "x/pic.png", "bad#1.md"]).map((o, i) => [i, o.apply]),
  );
  expect(Object.values(link)).toEqual(["a/Note", "b/Note", "Only", "Sprig 2.0.md", "pic.png"]);
});

it("counts words", () => {
  expect(countWords("# It's a **well-known** fact, è vero.\n- [ ] 3.5")).toBe(7);
});
