import { describe, expect, it } from "vitest";
import type { Drop } from "@/api";
import { buildTimeline, headline, proposalText } from "./drops";

function drop(id: string, at: string, extra: Partial<Drop> = {}): Drop {
  return {
    id,
    kind: "drop",
    note_key: `Pawn/Drops/${id}.md`,
    source: "portal",
    device: null,
    title: "",
    text: `text ${id}`,
    thread_id: null,
    parent_id: null,
    status: "raw",
    proposal: null,
    extract: false,
    pinned: false,
    captured_at: `2026-11-29T${at}:00Z`,
    ...extra,
  };
}

const thread: Drop = { ...drop("T", "08:00"), kind: "thread", title: "Kitchen", text: null };

describe("buildTimeline", () => {
  it("orders blocks by their first drop and keeps standalone drops apart", () => {
    const blocks = buildTimeline(
      [drop("a", "09:00"), drop("b", "08:30", { thread_id: "T" }), drop("c", "10:00", { thread_id: "T" })],
      [thread],
    );
    expect(blocks.map((b) => b.key)).toEqual(["t:T", "d:a"]);
    expect(blocks[0].thread?.title).toBe("Kitchen");
    expect(blocks[0].nodes.map((n) => n.drop.id)).toEqual(["b", "c"]);
    expect(blocks[1].thread).toBeNull();
  });

  it("indents children under their parent, after it", () => {
    const blocks = buildTimeline(
      [
        drop("a", "08:00", { thread_id: "T" }),
        drop("x", "08:10", { thread_id: "T" }),
        drop("b", "08:20", { thread_id: "T", parent_id: "a" }),
        drop("c", "08:30", { thread_id: "T", parent_id: "b" }),
      ],
      [thread],
    );
    expect(blocks[0].nodes.map((n) => [n.drop.id, n.depth])).toEqual([
      ["a", 0],
      ["b", 1],
      ["c", 2],
      ["x", 0],
    ]);
  });

  it("chains standalone drops through parent_id into one block", () => {
    const blocks = buildTimeline([drop("a", "08:00"), drop("b", "09:00", { parent_id: "a" })], []);
    expect(blocks).toHaveLength(1);
    expect(blocks[0].nodes.map((n) => n.depth)).toEqual([0, 1]);
  });

  it("treats a parent that is not in view as no parent and survives cycles", () => {
    const blocks = buildTimeline(
      [drop("a", "08:00", { parent_id: "gone" }), drop("p", "09:00", { parent_id: "q" }), drop("q", "09:10", { parent_id: "p" })],
      [],
    );
    const ids = blocks.flatMap((b) => b.nodes.map((n) => n.drop.id)).sort();
    expect(ids).toEqual(["a", "p", "q"]);
  });
});

describe("wording", () => {
  it("describes proposals", () => {
    expect(proposalText(null)).toBe("");
    expect(proposalText({ action: "attach", thread_id: "T" }, "Kitchen")).toBe('Nest under "Kitchen"');
    expect(proposalText({ action: "new_thread", title: "Trip" })).toBe('Start thread "Trip"');
    expect(proposalText({ action: "standalone" })).toBe("Keep standalone");
  });

  it("uses the title or the first line as a headline", () => {
    expect(headline(drop("a", "08:00", { title: "Named" }))).toBe("Named");
    expect(headline(drop("a", "08:00", { text: "one\ntwo" }))).toBe("one");
    expect(headline(drop("a", "08:00", { text: "x".repeat(200) }), 10)).toHaveLength(10);
  });
});
