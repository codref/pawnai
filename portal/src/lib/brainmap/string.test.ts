import { describe, expect, it } from "vitest";
import {
  distanceToString,
  midpoint,
  pluck,
  pointInPolygon,
  polygonPath,
  sagControl,
  stepWobble,
  stringPath,
  zigzagPath,
} from "./string";

describe("brainmap string", () => {
  it("hangs a horizontal string below its span, capped", () => {
    const c = sagControl({ x: 0, y: 0 }, { x: 400, y: 0 });
    expect(c.x).toBe(200);
    expect(c.y).toBeCloseTo(64);
    const long = sagControl({ x: 0, y: 0 }, { x: 5000, y: 0 });
    expect(long.y).toBe(140);
  });

  it("barely sags when vertical", () => {
    const c = sagControl({ x: 0, y: 0 }, { x: 0, y: 400 });
    expect(c.y - 200).toBeLessThan(20);
  });

  it("wobble moves the control point sideways", () => {
    const still = sagControl({ x: 0, y: 0 }, { x: 400, y: 0 });
    const moved = sagControl({ x: 0, y: 0 }, { x: 400, y: 0 }, { wobble: 20 });
    expect(moved.y - still.y).toBeCloseTo(20);
  });

  it("builds svg paths", () => {
    expect(stringPath({ x: 0, y: 0 }, { x: 100, y: 0 })).toMatch(/^M0,0 Q50,16 100,0$/);
    const zig = zigzagPath({ x: 0, y: 0 }, { x: 300, y: 0 }, { segments: 6 });
    expect(zig.split(" L").length).toBe(7);
  });

  it("hit-tests near the curve, not the chord", () => {
    const a = { x: 0, y: 0 };
    const b = { x: 400, y: 0 };
    const mid = midpoint(a, b);
    expect(mid.y).toBeGreaterThan(20);
    expect(distanceToString(mid, a, b)).toBeLessThan(1);
    expect(distanceToString({ x: 200, y: 0 }, a, b)).toBeGreaterThan(20);
  });

  it("a plucked string settles", () => {
    const w = pluck(30);
    let frames = 0;
    while (stepWobble(w) && frames < 1000) frames++;
    expect(frames).toBeLessThan(1000);
    expect(w.amp).toBe(0);
  });

  it("lasso polygon contains points", () => {
    const sq = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(pointInPolygon({ x: 5, y: 5 }, sq)).toBe(true);
    expect(pointInPolygon({ x: 15, y: 5 }, sq)).toBe(false);
    expect(polygonPath(sq)).toBe("M0,0 L10,0 L10,10 L0,10 Z");
  });
});
