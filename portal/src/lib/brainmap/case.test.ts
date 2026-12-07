import { describe, expect, it } from "vitest";
import type { BrainGraph } from "@/api";
import { edge, node } from "./fixtures";
import { caseLayout, diagnosticity, fold, sideOf, sinceParts } from "./case";

/** Must we fix things with Rob first? Two claims and some evidence. */
function board(): BrainGraph {
  return {
    board: "b-1",
    meta: { name: "b-1", title: "Rob", kind: "question", subject_id: "q", since: { link: 3, drop: 1 } },
    emergence_enabled: true,
    truncated: false,
    suggestions: [],
    nodes: [
      node("subject:q", "question", { title: "Must we fix things with Rob first?" }),
      node("subject:a", "hypothesis", { title: "Rob blocks the escalation" }),
      node("subject:b", "hypothesis", { title: "The vendor is the problem", proposed: true, status: "proposed" }),
      node("subject:old", "hypothesis", { status: "dismissed" }),
      node("obs:1", "scrap", { title: "Rob refused the Q1 path", meta: { stack: [{ id: "obs:1b", title: "again" }] } }),
      node("obs:2", "scrap", { title: "Vendor missed two dates" }),
      node("obs:3", "scrap", { title: "Rob agreed in March" }),
      node("item:9", "item", { title: "Call the vendor", meta: { new: true } }),
      node("wire:w", "wire", { title: "Vendor outage on the news" }),
      node("subject:t", "thread", { title: "Vendor relations" }),
      node("person:rob", "person", { title: "Rob" }),
    ],
    edges: [
      edge("subject:a", "subject:q", { role: "parent" }),
      edge("subject:b", "subject:q", { role: "parent" }),
      edge("subject:old", "subject:q", { role: "parent" }),
      edge("obs:1", "subject:a", { role: "evidence_for", why: "he said no twice", score: 0.9 }),
      edge("obs:1", "subject:b", { role: "evidence_against", score: 0.2 }),
      edge("obs:2", "subject:b", { role: "evidence_for" }),
      edge("obs:3", "subject:a", { role: "contradicts" }),
      edge("item:9", "subject:q", { role: "mentions" }),
      edge("obs:2", "person:rob", { role: "speaker" }),
    ],
  };
}

describe("case layout", () => {
  it("maps string roles to sides", () => {
    expect(["evidence_for", "evidence_against", "contradicts", "resolves", "mentions"].map(sideOf)).toEqual([
      "for",
      "against",
      "against",
      "resolves",
      "context",
    ]);
  });

  it("puts each fact once, beside the claim its strongest string goes to", () => {
    const c = caseLayout(board());
    expect(c.question?.id).toBe("subject:q");
    const a = c.claims.find((x) => x.claim.id === "subject:a")!;
    expect(a.sides.for.map((f) => f.node.id)).toEqual(["obs:1"]);
    expect(a.sides.for[0].why).toBe("he said no twice");
    expect(a.sides.for[0].weight).toBe(2); // one restatement stacked under it
    // It also bears on claim B: a cross-claim chip there, not a second card.
    expect(a.sides.for[0].cross.map((l) => [l.claim, l.side])).toEqual([["subject:b", "against"]]);
    const b = c.claims.find((x) => x.claim.id === "subject:b")!;
    expect(b.sides.for.map((f) => f.node.id)).toEqual(["obs:2"]);
    expect(b.sides.against).toEqual([]);
    expect(a.sides.against.map((f) => f.node.id)).toEqual(["obs:3"]);
    // Dismissed claims are gone; people are Web-view only.
    expect(c.claims.map((x) => x.claim.id)).not.toContain("subject:old");
    expect(c.onQuestion.map((f) => f.node.id)).toEqual(["item:9"]);
    expect(c.unsorted.map((n) => n.id)).toEqual(["wire:w"]);
    expect(c.context.map((n) => n.id)).toEqual(["subject:t"]);
  });

  it("ranks claims by what goes against them and names a leader only when one stands out", () => {
    const c = caseLayout(board());
    // A: for 2 (stacked), against 1. B: for 1, against 2 (obs:1 weighs 2).
    expect(c.claims.map((x) => [x.claim.id, x.forWeight, x.againstWeight])).toEqual([
      ["subject:a", 2, 1],
      ["subject:b", 1, 2],
    ]);
    expect(c.leading).toBe("subject:a");
    const tied = board();
    tied.edges = tied.edges.filter((e) => e.to !== "subject:b" || e.role === "parent");
    tied.edges.push(edge("obs:2", "subject:b", { role: "evidence_against" }));
    tied.edges = tied.edges.filter((e) => !(e.from === "obs:1"));
    tied.edges.push(edge("obs:1", "subject:b", { role: "evidence_for" }));
    // A: for 0, against 1. B: for 2, against 1: same against, B has more for.
    expect(caseLayout(tied).leading).toBe("subject:b");
    const empty = board();
    empty.edges = empty.edges.filter((e) => e.role === "parent");
    expect(caseLayout(empty).leading).toBeNull();
    expect(caseLayout(empty).claims.every((x) => x.facts === 0)).toBe(true);
  });

  it("rates diagnosticity across the claims", () => {
    expect(diagnosticity(["for", "against"], 2)).toBe(1.5);
    expect(diagnosticity(["for", "for"], 2)).toBe(0.5); // fits both: tells nothing apart
    expect(diagnosticity(["against"], 3)).toBe(1);
    expect(diagnosticity(["for"], 1)).toBe(1);
    const m = caseLayout(board()).matrix;
    expect(m[0].fact.id).toBe("obs:1");
    expect(m[0].cells).toEqual({ "subject:a": "for", "subject:b": "against" });
    expect(m[0].diag).toBe(1.5);
  });

  it("folds long sides", () => {
    expect(fold([1, 2, 3, 4, 5, 6, 7], 5, false)).toEqual({ shown: [1, 2, 3, 4, 5], more: 2 });
    expect(fold([1, 2, 3, 4, 5, 6, 7], 5, true).more).toBe(0);
    expect(fold([1, 2], 5, false)).toEqual({ shown: [1, 2], more: 0 });
  });

  it("without a question, every hypothesis on the board is a claim", () => {
    const g = board();
    g.meta = { ...g.meta!, subject_id: null };
    const c = caseLayout(g);
    expect(c.question).toBeNull();
    expect(c.claims.map((x) => x.claim.id).sort()).toEqual(["subject:a", "subject:b"]);
    expect(c.context.map((n) => n.id)).toContain("subject:q");
  });

  it("treats web pages and saved articles as evidence", () => {
    const g = board();
    g.nodes.push(node("read:r1", "web", { title: "Vendor SLA terms", meta: { url: "https://v.example.com" } }));
    g.nodes.push(node("lib:l1", "article", { title: "Why migrations slip" }));
    g.edges.push(edge("read:r1", "subject:b", { role: "evidence_against" }));
    const c = caseLayout(g);
    const b = c.claims.find((x) => x.claim.id === "subject:b")!;
    expect(b.sides.against.map((f) => f.node.id)).toContain("read:r1");
    expect(c.unsorted.map((n) => n.id)).toContain("lib:l1");
  });

  it("says what changed since the last look", () => {
    expect(sinceParts(board())).toEqual(["+1 fact", "3 strings tied by Pawn", "1 card dropped in the tray"]);
  });
});
