import { describe, expect, it } from "vitest";
import { nextSegmentIndex } from "./segment";

describe("nextSegmentIndex", () => {
  it("moves right and wraps", () => {
    expect(nextSegmentIndex("ArrowRight", 0, 3)).toBe(1);
    expect(nextSegmentIndex("ArrowRight", 2, 3)).toBe(0);
    expect(nextSegmentIndex("ArrowDown", 1, 3)).toBe(2);
  });

  it("moves left and wraps", () => {
    expect(nextSegmentIndex("ArrowLeft", 0, 3)).toBe(2);
    expect(nextSegmentIndex("ArrowUp", 2, 3)).toBe(1);
  });

  it("jumps with Home and End", () => {
    expect(nextSegmentIndex("Home", 2, 4)).toBe(0);
    expect(nextSegmentIndex("End", 0, 4)).toBe(3);
  });

  it("treats no selection as the first segment", () => {
    expect(nextSegmentIndex("ArrowRight", -1, 3)).toBe(1);
  });

  it("ignores other keys and empty controls", () => {
    expect(nextSegmentIndex("Enter", 0, 3)).toBeNull();
    expect(nextSegmentIndex("ArrowRight", 0, 0)).toBeNull();
  });
});
