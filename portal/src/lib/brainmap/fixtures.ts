// Small board used by the brainmap unit tests.
import type { BrainEdge, BrainGraph, BrainNode } from "@/api";

export function node(id: string, kind: BrainNode["kind"], extra: Partial<BrainNode> = {}): BrainNode {
  return { id, kind, title: id, status: "active", proposed: false, meta: {}, actions: [], ...extra };
}

export function edge(from: string, to: string, extra: Partial<BrainEdge> = {}): BrainEdge {
  return { id: `e:${from}->${to}`, from, to, role: "mentions", by: "pawn", cuttable: true, ...extra };
}

export function sampleGraph(): BrainGraph {
  return {
    board: "items",
    emergence_enabled: true,
    truncated: false,
    nodes: [
      node("item:1", "item", { meta: { observation_id: "o1", owner: "Mira" }, title: "Freeze the API" }),
      node("item:2", "item", { meta: { observation_id: "o2" }, title: "Send migration plan" }),
      node("item:3", "item", { title: "Legacy item" }),
      node("subject:t1", "thread", { title: "Platform migration" }),
      node("subject:q1", "question", { title: "Is Q2 realistic?" }),
      node("subject:h1", "hypothesis", { proposed: true, status: "proposed", actions: ["accept", "dismiss"] }),
      node("person:mira", "person", { title: "Mira" }),
      node("session:s1", "session", { title: "Weekly sync" }),
      node("subject:d1", "decision", { status: "done" }),
    ],
    edges: [
      edge("item:1", "subject:t1"),
      edge("subject:q1", "subject:t1", { role: "parent" }),
      edge("item:1", "person:mira", { role: "owner", by: "derived", cuttable: false }),
      edge("item:1", "session:s1", { role: "source", by: "derived", cuttable: false }),
    ],
    suggestions: [
      { id: "sug:o2:t1", from: "item:2", to: "subject:t1", role: "mentions", reason: "close", score: 0.2 },
      { id: "sug:o2:q1", from: "item:2", to: "subject:q1", role: "evidence_for", reason: "far", score: 0.4 },
    ],
  };
}
