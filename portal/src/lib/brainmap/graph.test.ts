import { describe, expect, it } from "vitest";
import { sampleGraph, node } from "./fixtures";
import {
  boardCounts,
  edgeBetween,
  egoGraph,
  filterGraph,
  interrogationQueue,
  mergeGraph,
  neighbourhood,
  removeNode,
  searchGraph,
  webFor,
} from "./graph";

describe("brainmap graph", () => {
  it("merges spilled evidence without duplicates", () => {
    const g = sampleGraph();
    const merged = mergeGraph(g, {
      nodes: [node("obs:x", "scrap"), node("item:1", "item")],
      edges: [{ id: "e:x", from: "obs:x", to: "subject:t1", role: "mentions", by: "pawn", cuttable: true }],
    });
    expect(merged.nodes.length).toBe(g.nodes.length + 1);
    expect(merged.edges.length).toBe(g.edges.length + 1);
  });

  it("takes a card's strings along, not its sibling items", () => {
    const g = sampleGraph();
    expect(webFor(g, ["item:1"]).sort()).toEqual(["item:1", "person:mira", "session:s1", "subject:t1"]);
    // A thread brings its child question and its feeding items stay behind.
    expect(webFor(g, ["subject:t1"]).sort()).toEqual(["subject:q1", "subject:t1"]);
    expect(webFor(g, ["note:x", "prop:y"])).toEqual([]);
  });

  it("walks neighbourhoods by hops", () => {
    const g = sampleGraph();
    expect([...neighbourhood(g, "subject:q1", 1, false)].sort()).toEqual(["subject:q1", "subject:t1"]);
    const two = neighbourhood(g, "subject:q1", 2, false);
    expect(two.has("item:1")).toBe(true);
    expect(two.has("item:2")).toBe(false);
    expect(neighbourhood(g, "subject:q1", 1, true).has("item:2")).toBe(true);
  });

  it("filters kinds, done cards and suggestions", () => {
    const g = sampleGraph();
    const kinds = new Set(g.nodes.map((n) => n.kind));
    kinds.delete("person");
    const f = filterGraph(g, { kinds, showSuggestions: false, showDone: false });
    expect(f.nodes.some((n) => n.kind === "person")).toBe(false);
    expect(f.nodes.some((n) => n.id === "subject:d1")).toBe(false);
    expect(f.edges.some((e) => e.to === "person:mira")).toBe(false);
    expect(f.suggestions).toEqual([]);
  });

  it("queues suggestions by closeness, then proposed cards", () => {
    const q = interrogationQueue(sampleGraph());
    expect(q.map((e) => e.id)).toEqual(["subject:h1", "sug:o2:t1", "sug:o2:q1"]);
  });

  it("counts, searches and removes", () => {
    const g = sampleGraph();
    expect(boardCounts(g)).toEqual({ leads: 3, hubs: 4, strings: 4, suggestions: 2, proposed: 1 });
    expect([...searchGraph(g, "mira")]).toEqual(["item:1", "person:mira"]);
    expect(edgeBetween(g, "subject:t1", "item:1")).toBeDefined();
    const r = removeNode(g, "item:1");
    expect(r.edges.some((e) => e.from === "item:1")).toBe(false);
  });

  it("cuts the board down to the web around one card", () => {
    const g = sampleGraph();
    const center = g.nodes[0].id;
    const web = egoGraph(g, center, 1, 100);
    const ids = new Set(web.nodes.map((n) => n.id));
    expect(web.nodes[0].id).toBe(center);
    expect(web.meta?.web).toBe(center);
    expect(ids).toEqual(neighbourhood(g, center, 1));
    for (const e of web.edges) expect(ids.has(e.from) && ids.has(e.to)).toBe(true);
    expect(egoGraph(g, center, 2, 2).nodes).toHaveLength(2);
    expect(egoGraph(g, "nope")).toBe(g);
  });
});
