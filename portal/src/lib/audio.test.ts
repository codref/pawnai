import { describe, expect, it } from "vitest";
import { fileAt, formatClock, globalTime, spansKnown, totalDuration } from "./audio";

const files = [
  { index: 0, offset: 0, duration: 1800 },
  { index: 1, offset: 1800, duration: 900 },
];

describe("fileAt", () => {
  it("keeps a time inside the first file", () => {
    expect(fileAt(files, 12)).toEqual({ index: 0, local: 12 });
  });

  it("switches to the next file on the boundary", () => {
    expect(fileAt(files, 1800)).toEqual({ index: 1, local: 0 });
    expect(fileAt(files, 1800.5)).toEqual({ index: 1, local: 0.5 });
  });

  it("stays on the last file past the end", () => {
    expect(fileAt(files, 4000)).toEqual({ index: 1, local: 2200 });
  });

  it("round-trips through globalTime", () => {
    const hit = fileAt(files, 1900);
    expect(globalTime(files, hit.index, hit.local)).toBe(1900);
  });
});

describe("totalDuration", () => {
  it("uses the later of the spans and the fallback", () => {
    expect(totalDuration(files, 0)).toBe(2700);
    expect(totalDuration([], 42)).toBe(42);
  });
});

describe("formatClock", () => {
  it("pads minutes and hours", () => {
    expect(formatClock(12)).toBe("0:12");
    expect(formatClock(75)).toBe("1:15");
    expect(formatClock(3661)).toBe("1:01:01");
  });
});

describe("recorder chunks", () => {
  const chunks = Array.from({ length: 6 }, (_, i) => ({ index: i, offset: i * 300, duration: 300 }));

  it("maps 20:00 into the fifth chunk", () => {
    expect(fileAt(chunks, 1200)).toEqual({ index: 4, local: 0 });
    expect(fileAt(chunks, 1234.5)).toEqual({ index: 4, local: 34.5 });
  });

  it("round-trips through globalTime", () => {
    const pos = fileAt(chunks, 1501);
    expect(globalTime(chunks, pos.index, pos.local)).toBe(1501);
  });

  it("falls back to the first file when no span is known", () => {
    const zero = chunks.map((c) => ({ ...c, offset: 0, duration: 0 }));
    expect(spansKnown(zero)).toBe(false);
    expect(fileAt(zero, 600)).toEqual({ index: 0, local: 600 });
  });
});
