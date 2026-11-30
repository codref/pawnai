import { describe, expect, it } from "vitest";
import { bounds, createSim, hashSeed, reheat, rng, settle, settled, syncBodies, tick } from "./physics";

const cards = [
  { id: "a", kind: "item", w: 200, h: 100 },
  { id: "b", kind: "item", w: 200, h: 100 },
  { id: "t", kind: "thread", w: 260, h: 150 },
  { id: "p", kind: "person", w: 130, h: 150 },
];

describe("brainmap physics", () => {
  it("is deterministic for a seed", () => {
    const one = createSim(cards, [{ from: "a", to: "t" }], {}, 42);
    const two = createSim(cards, [{ from: "a", to: "t" }], {}, 42);
    settle(one, 200);
    settle(two, 200);
    expect(one.bodies.map((b) => [b.x, b.y])).toEqual(two.bodies.map((b) => [b.x, b.y]));
    expect(rng(1)()).toBe(rng(1)());
    expect(hashSeed("items")).toBe(hashSeed("items"));
  });

  it("cools down and stops", () => {
    const sim = createSim(cards, [], {}, 3);
    const ticks = settle(sim, 2000);
    expect(settled(sim)).toBe(true);
    expect(ticks).toBeLessThan(2000);
    reheat(sim);
    expect(settled(sim)).toBe(false);
  });

  it("pulls tied cards closer than untied ones and keeps boxes apart", () => {
    const sim = createSim(
      [
        { id: "a", kind: "item", w: 200, h: 100, x: -800, y: 0 },
        { id: "b", kind: "item", w: 200, h: 100, x: 800, y: 0 },
        { id: "c", kind: "item", w: 200, h: 100, x: 0, y: 900 },
      ],
      [{ from: "a", to: "b", role: "mentions" }],
      {},
      5,
    );
    settle(sim, 1500);
    const [a, b, c] = sim.bodies;
    const ab = Math.hypot(a.x - b.x, a.y - b.y);
    expect(ab).toBeLessThan(700);
    for (const [p, q] of [[a, b], [a, c], [b, c]] as const) {
      const overlap = Math.abs(p.x - q.x) < (p.w + q.w) / 2 && Math.abs(p.y - q.y) < (p.h + q.h) / 2;
      expect(overlap).toBe(false);
    }
  });

  it("never moves pinned cards", () => {
    const sim = createSim([{ ...cards[0], x: 10, y: 20, pinned: true }, cards[1]], [{ from: "a", to: "b" }], {}, 9);
    for (let i = 0; i < 50; i++) tick(sim);
    expect(sim.byId.get("a")).toMatchObject({ x: 10, y: 20 });
  });

  it("sends people to the left lane", () => {
    const sim = createSim(cards, [], {}, 8);
    settle(sim, 1500);
    expect(sim.byId.get("p")!.x).toBeLessThan(sim.byId.get("t")!.x);
  });

  it("syncs bodies and keeps survivors in place", () => {
    const sim = createSim(cards, [], {}, 1);
    const a = sim.byId.get("a")!;
    const ax = a.x;
    syncBodies(sim, [cards[0], { id: "new", kind: "scrap", w: 180, h: 90 }]);
    expect(sim.bodies.map((b) => b.id).sort()).toEqual(["a", "new"]);
    expect(sim.byId.get("a")!.x).toBe(ax);
    expect(bounds(sim.bodies)).not.toBeNull();
    expect(bounds([])).toBeNull();
  });
});
