import { beforeEach, describe, expect, it } from "vitest";
import {
  captureMark,
  loadMark,
  nextStop,
  planTop,
  resetMarkCache,
  restorePlan,
  saveMark,
  turnAt,
  type Box,
  type Metrics,
  type MsgMeta,
  type ReadMark,
} from "./chatScroll";

const msgs: MsgMeta[] = [
  { key: "a", id: "a", seq: 0, role: "user", content: "first question" },
  { key: "b", id: "b", seq: 1, role: "assistant", content: "long answer" },
  { key: "c", id: "c", seq: 2, role: "user", content: "second question" },
  { key: "d", id: "d", seq: 3, role: "assistant", content: "short answer" },
];

// a: 0–100, b: 100–1100, c: 1100–1150, d: 1150–1400
const boxes: Box[] = [
  { key: "a", id: "a", seq: 0, role: "user", top: 0, height: 100, label: "first question" },
  { key: "b", id: "b", seq: 1, role: "assistant", top: 100, height: 1000, label: "" },
  { key: "c", id: "c", seq: 2, role: "user", top: 1100, height: 50, label: "second question" },
  { key: "d", id: "d", seq: 3, role: "assistant", top: 1150, height: 250, label: "" },
];
const at = (scrollTop: number): Metrics => ({ scrollTop, clientHeight: 400, scrollHeight: 1400 });
const mark = (over: Partial<ReadMark>): ReadMark => ({ anchor: null, offset: 0, seen: 3, bottom: false, at: 0, ...over });

describe("restorePlan", () => {
  it("goes to the bottom for a chat never opened here", () => {
    expect(restorePlan(null, msgs)).toEqual({ kind: "bottom" });
  });

  it("lands on the first unread message", () => {
    expect(restorePlan(mark({ seen: 1, bottom: true }), msgs)).toEqual({ kind: "unread", key: "c", count: 2 });
  });

  it("returns to the saved anchor when nothing is new", () => {
    expect(restorePlan(mark({ anchor: "b", offset: 300 }), msgs)).toEqual({ kind: "anchor", key: "b", offset: 300 });
  });

  it("falls back to the bottom when the anchor is gone or the reader was at the bottom", () => {
    expect(restorePlan(mark({ anchor: "zz" }), msgs)).toEqual({ kind: "bottom" });
    expect(restorePlan(mark({ anchor: "b", bottom: true }), msgs)).toEqual({ kind: "bottom" });
  });
});

describe("captureMark", () => {
  it("anchors on the message at the viewport top and counts what was in view as seen", () => {
    const m = captureMark(boxes, at(400), -1);
    expect(m.anchor).toBe("b");
    expect(m.offset).toBe(300);
    expect(m.seen).toBe(1);
    expect(m.bottom).toBe(false);
  });

  it("sees everything at the bottom", () => {
    const m = captureMark(boxes, at(1000), 0);
    expect(m.bottom).toBe(true);
    expect(m.seen).toBe(3);
  });

  it("never lowers seen", () => {
    expect(captureMark(boxes, at(0), 3).seen).toBe(3);
  });
});

describe("planTop", () => {
  it("resolves each plan kind and clamps to the scroll range", () => {
    expect(planTop({ kind: "bottom" }, boxes, at(0))).toBe(1000);
    expect(planTop({ kind: "unread", key: "c", count: 2 }, boxes, at(0))).toBe(1000);
    expect(planTop({ kind: "unread", key: "b", count: 3 }, boxes, at(0))).toBe(88);
    expect(planTop({ kind: "anchor", key: "b", offset: 300 }, boxes, at(0))).toBe(400);
    expect(planTop({ kind: "anchor", key: "missing", offset: 0 }, boxes, at(0))).toBeNull();
  });
});

describe("nextStop", () => {
  it("steps down through message tops, then to the bottom", () => {
    expect(nextStop(boxes, at(0), 1)).toBe(88);
    expect(nextStop(boxes, at(88), 1)).toBe(1000); // c's top is past the bottom: clamp
    expect(nextStop(boxes, at(1000), 1)).toBeNull();
  });

  it("goes up to the start of the answer being read, then the previous message", () => {
    expect(nextStop(boxes, at(600), -1)).toBe(88);
    expect(nextStop(boxes, at(88), -1)).toBe(0);
    expect(nextStop(boxes, at(0), -1)).toBeNull();
  });
});

describe("turnAt", () => {
  it("names the prompt whose turn holds the offset", () => {
    expect(turnAt(boxes, 500)?.key).toBe("a");
    expect(turnAt(boxes, 1300)?.key).toBe("c");
  });
});

describe("marks storage", () => {
  beforeEach(() => {
    localStorage.clear();
    resetMarkCache();
  });

  it("round-trips through localStorage", () => {
    saveMark("chat1", mark({ anchor: "b", offset: 12 }));
    resetMarkCache();
    expect(loadMark("chat1")?.anchor).toBe("b");
    expect(loadMark("other")).toBeNull();
  });
});
