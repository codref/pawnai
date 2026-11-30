import { describe, expect, it } from "vitest";
import type { BrainNode } from "@/api";
import { sampleGraph } from "./fixtures";
import { boardDef, kindMeta } from "./boards";
import { interrogationQueue, newSince, withRemoveVerb } from "./graph";
import { canTie } from "./rules";

const note: BrainNode = {
  id: "note:n1",
  kind: "note",
  title: "Mira is overloaded",
  status: "active",
  proposed: false,
  meta: { note_id: "n1" },
  actions: ["remove"],
};
const ghost: BrainNode = {
  id: "prop:p1",
  kind: "note",
  title: "Renewal at risk",
  status: "proposed",
  proposed: true,
  meta: { proposal_id: "p1" },
  actions: ["accept", "dismiss"],
};

describe("user boards", () => {
  it("lets a note card point at anything but another note, even with emergence off", () => {
    const g = { ...sampleGraph(), emergence_enabled: false };
    const item = g.nodes.find((n) => n.id === "item:1")!;
    expect(canTie(g, item, note)).toMatchObject({ ok: true, mode: "note", from: "note:n1", to: "item:1" });
    expect(canTie(g, note, { ...note, id: "note:n2" }).ok).toBe(false);
  });

  it("refuses strings to a ghost until it is accepted", () => {
    const g = sampleGraph();
    expect(canTie(g, g.nodes[0], ghost)).toMatchObject({ ok: false, reason: "Accept or burn the ghost first." });
  });

  it("adds Take off to owned cards, not to ghosts", () => {
    const g = withRemoveVerb({ ...sampleGraph(), nodes: [...sampleGraph().nodes, ghost] });
    expect(g.nodes.find((n) => n.id === "item:1")!.actions).toContain("remove");
    expect(g.nodes.find((n) => n.id === "prop:p1")!.actions).toEqual(["accept", "dismiss"]);
  });

  it("collects what is new since the last look", () => {
    const base = sampleGraph();
    const g = {
      ...base,
      nodes: base.nodes.map((n) => (n.id === "subject:q1" ? { ...n, meta: { ...n.meta, new: true } } : n)),
      edges: base.edges.map((e, i) => (i === 0 ? { ...e, new: true } : e)),
    };
    const ids = newSince(g);
    expect(ids.has("subject:q1")).toBe(true);
    expect(ids.has(base.edges[0].from)).toBe(true);
  });

  it("queues ghost cards for a verdict", () => {
    const g = { ...sampleGraph(), nodes: [...sampleGraph().nodes, ghost] };
    expect(interrogationQueue(g).some((e) => e.id === "prop:p1")).toBe(true);
  });

  it("describes a board by its kind", () => {
    expect(boardDef("b-1", { name: "b-1", title: "Vendor", kind: "question" })).toMatchObject({
      id: "b-1",
      title: "Vendor",
      subtitle: "A question Pawn works on overnight",
    });
    expect(boardDef("items").title).toBe("Leads");
    expect(kindMeta("note").label).toBe("Note");
  });
});
