import { describe, expect, it } from "vitest";
import {
  layoutOverlaps,
  minutesToPx,
  moveAcrossDays,
  moveSpan,
  pxToMinutes,
  resizeSpan,
  snapMinutes,
  type TimeSpan,
} from "./timegrid";

const span = (start: number, end: number, kind = "event"): TimeSpan => ({ start, end, kind });

describe("layoutOverlaps", () => {
  it("gives a lone span the full width", () => {
    expect(layoutOverlaps([span(0, 30)])).toEqual([{ start: 0, end: 30, kind: "event", col: 0, cols: 1 }]);
  });

  it("places overlapping spans side by side", () => {
    const placed = layoutOverlaps([span(0, 60), span(15, 45)]);
    expect(placed.map((p) => p.col)).toEqual([0, 1]);
    expect(placed.every((p) => p.cols === 2)).toBe(true);
  });

  it("reuses a column once the earlier span has ended, including a shared edge", () => {
    const placed = layoutOverlaps([span(0, 30), span(10, 40), span(30, 50)]);
    const byStart = [...placed].sort((a, b) => a.start - b.start);
    expect(byStart.map((p) => p.col)).toEqual([0, 1, 0]);
    expect(byStart.every((p) => p.cols === 2)).toBe(true);
  });

  it("gives three mutual overlaps three columns", () => {
    const placed = layoutOverlaps([span(0, 60), span(0, 60, "session"), span(10, 40)]);
    expect(new Set(placed.map((p) => p.col)).size).toBe(3);
    expect(placed.every((p) => p.cols === 3)).toBe(true);
  });

  it("does not widen a later cluster because an earlier one was wider", () => {
    const placed = layoutOverlaps([span(0, 30), span(0, 30, "session"), span(60, 90)]);
    const late = placed.find((p) => p.start === 60)!;
    expect(late.cols).toBe(1);
    expect(late.col).toBe(0);
  });
});

describe("minute mapping and snapping", () => {
  it("maps minutes and pixels at 48 px per hour", () => {
    expect(minutesToPx(60)).toBe(48);
    expect(minutesToPx(15)).toBe(12);
    expect(pxToMinutes(48)).toBe(60);
    expect(pxToMinutes(12)).toBe(15);
  });

  it("snaps to the nearest step", () => {
    expect(snapMinutes(7)).toBe(0);
    expect(snapMinutes(8)).toBe(15);
    expect(snapMinutes(15)).toBe(15);
    expect(snapMinutes(22.4)).toBe(15);
  });
});

describe("drag math", () => {
  it("moves a span and keeps it inside the day", () => {
    expect(moveSpan(9 * 60, 9 * 60 + 45, 20)).toEqual({ start: 9 * 60 + 15, end: 10 * 60 });
    expect(moveSpan(10, 40, -30)).toEqual({ start: 0, end: 30 });
    expect(moveSpan(23 * 60, 23 * 60 + 30, 90)).toEqual({ start: 24 * 60 - 30, end: 24 * 60 });
  });

  it("resizes from the bottom edge without shrinking under the minimum", () => {
    expect(resizeSpan(9 * 60, 10 * 60, 20)).toEqual({ start: 9 * 60, end: 10 * 60 + 15 });
    expect(resizeSpan(9 * 60, 9 * 60 + 30, -40)).toEqual({ start: 9 * 60, end: 9 * 60 + 15 });
  });

  it("moves across days and clamps to the week", () => {
    expect(moveAcrossDays(0, 23 * 60, 23 * 60 + 30, 90)).toEqual({
      dayIndex: 1,
      start: 30,
      end: 60,
    });
    expect(moveAcrossDays(0, 15, 45, -60).dayIndex).toBe(0);
    expect(moveAcrossDays(0, 15, 45, -60).start).toBe(0);
    const last = moveAcrossDays(6, 23 * 60, 23 * 60 + 45, 120);
    expect(last.dayIndex).toBe(6);
    expect(last.end).toBe(24 * 60);
  });
});
