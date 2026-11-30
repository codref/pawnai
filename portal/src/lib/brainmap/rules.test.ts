import { describe, expect, it } from "vitest";
import { sampleGraph } from "./fixtures";
import { canTie } from "./rules";

function n(id: string) {
  return sampleGraph().nodes.find((x) => x.id === id)!;
}

describe("brainmap tie rules", () => {
  it("links evidence to a hub, normalised evidence → hub", () => {
    const v = canTie(sampleGraph(), n("subject:q1"), n("item:2"));
    expect(v).toMatchObject({ ok: true, mode: "link", from: "item:2", to: "subject:q1" });
    if (v.ok) expect(v.roles[0].role).toBe("evidence_for");
  });

  it("refuses items without an observation", () => {
    expect(canTie(sampleGraph(), n("item:3"), n("subject:t1"))).toMatchObject({ ok: false });
  });

  it("turns two leads into a lasso", () => {
    expect(canTie(sampleGraph(), n("item:1"), n("item:2"))).toMatchObject({ ok: true, mode: "lasso" });
  });

  it("files a hub under a thread", () => {
    expect(canTie(sampleGraph(), n("subject:t1"), n("subject:h1"))).toMatchObject({
      ok: true,
      mode: "parent",
      from: "subject:h1",
      to: "subject:t1",
    });
  });

  it("refuses people, duplicates, self and disabled emergence", () => {
    const g = sampleGraph();
    expect(canTie(g, n("person:mira"), n("subject:t1")).ok).toBe(false);
    expect(canTie(g, n("item:1"), n("subject:t1")).ok).toBe(false);
    expect(canTie(g, n("item:1"), n("item:1")).ok).toBe(false);
    expect(canTie({ ...g, emergence_enabled: false }, n("item:2"), n("subject:t1")).ok).toBe(false);
  });
});
