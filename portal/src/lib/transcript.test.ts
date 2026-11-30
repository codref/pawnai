import { describe, expect, it } from "vitest";
import { locate } from "./anchoring";
import { anchorFor } from "./targets";
import { filterTurns, relabelTurns, utteranceText, type TranscriptTurnText } from "./transcript";

const turns: TranscriptTurnText[] = [
  {
    label: "SPEAKER_00",
    segments: [
      { text: "I'll send the launch checklist." },
      { text: "Ada owns the budget." },
    ],
  },
  { label: "Ada", segments: [{ text: "The budget is signed off." }] },
];

describe("filterTurns", () => {
  it("keeps a speaker and a find hit", () => {
    expect(filterTurns(turns, { speaker: "Ada" }).map((turn) => turn.label)).toEqual(["Ada"]);
    expect(filterTurns(turns, { find: "checklist" })).toHaveLength(1);
    expect(filterTurns(turns, { speaker: "Ada", find: "checklist" })).toHaveLength(0);
  });
});

describe("relabel", () => {
  it("renames the label and leaves the spoken text in place", () => {
    const next = relabelTurns(turns, "SPEAKER_00", "Bob");
    expect(next.map((turn) => turn.label)).toEqual(["Bob", "Ada"]);
    expect(utteranceText(next[0].segments)).toBe(utteranceText(turns[0].segments));
    expect(next[1]).toBe(turns[1]);
  });

  it("keeps an annotation on the utterance after the label changes", () => {
    document.body.innerHTML = `<div data-pawn-anchor-root><span>${turns[0].segments[0].text} </span><span>${turns[0].segments[1].text} </span></div>`;
    const root = document.body.firstElementChild as HTMLElement;
    const text = root.textContent ?? "";
    const start = text.indexOf("Ada owns");
    const range = document.createRange();
    const node = root.querySelectorAll("span")[1].firstChild!;
    range.setStart(node, 0);
    range.setEnd(node, "Ada owns".length);
    const anchor = anchorFor(root, range)!;
    expect(anchor.exact).toBe("Ada owns");

    const renamed = relabelTurns(turns, "SPEAKER_00", "Bob");
    root.innerHTML = `<span>${renamed[0].segments[0].text} </span><span>${renamed[0].segments[1].text} </span>`;
    const again = root.textContent ?? "";
    const hit = locate(again, anchor)!;
    expect(again.slice(hit.start, hit.end)).toBe("Ada owns");
    expect(hit.start).toBe(start);
  });
});
