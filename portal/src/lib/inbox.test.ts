import { describe, expect, it } from "vitest";
import type { InboxItem } from "@/api";
import { importance, inScope, nextMonday, nextWorkingDay, sourceLabel, splitTop, statusesForScope, verbsFor, webSourceOf } from "./inbox";

function item(id: string, over: Partial<InboxItem> = {}): InboxItem {
  return {
    id,
    short_id: id,
    source_kind: "session",
    source_ref: "weekly",
    kind: "open_question",
    text: id,
    interrupt: false,
    movement: false,
    recurrence: 0,
    status: "new",
    payload: {},
    created_at: null,
    updated_at: null,
    ...over,
  };
}

describe("inbox scopes", () => {
  it("keeps muted items out of open and closed", () => {
    expect(statusesForScope("muted")).toBe("muted");
    expect(inScope("open", "muted")).toBe(false);
    expect(inScope("closed", "muted")).toBe(false);
    expect(inScope("muted", "muted")).toBe(true);
    expect(inScope("all", "muted")).toBe(true);
    expect(inScope("open", "snoozed")).toBe(true);
  });

  it("offers check and mute on triage items, keep instead of file, no TODO", () => {
    const verbs = verbsFor(item("a"));
    expect(verbs.map((v) => v.action)).toContain("mute");
    expect(verbs.map((v) => v.action)).toContain("check");
    expect(verbs.map((v) => v.action)).not.toContain("todo");
    expect(verbs.find((v) => v.action === "file")?.label).toBe("Keep");
  });
});

describe("importance and splitTop", () => {
  it("puts interrupts, ranked and weighty kinds first, stable otherwise", () => {
    const rows = [
      item("q1"),
      item("dec", { kind: "decision" }),
      item("q2"),
      item("ranked", { payload: { rank_score: 0.9 } }),
      item("int", { interrupt: true }),
    ];
    const { top, background } = splitTop(rows, 2);
    expect(top.map((r) => r.id)).toEqual(["int", "ranked"]);
    expect(background.map((r) => r.id)).toEqual(["dec", "q1", "q2"]);
    expect(importance(rows[1])).toBeGreaterThan(importance(rows[0]));
  });

  it("does not fold a group that fits", () => {
    const { top, background } = splitTop([item("a"), item("b")], 2);
    expect(top).toHaveLength(2);
    expect(background).toHaveLength(0);
  });
});

describe("sourceLabel", () => {
  it("prefers the session title", () => {
    expect(sourceLabel(item("a", { source_title: "Weekly sync" }))).toBe("Weekly sync");
    expect(sourceLabel(item("a"))).toBe("Session · weekly");
  });
});

describe("check days", () => {
  it("skips the weekend", () => {
    expect(nextWorkingDay(new Date(2026, 11, 4, 9))).toBe("2026-12-07"); // Fri → Mon
    expect(nextWorkingDay(new Date(2026, 11, 1, 9))).toBe("2026-12-02"); // Tue → Wed
    expect(nextMonday(new Date(2026, 11, 7, 9))).toBe("2026-12-14"); // Mon → next Mon
  });

  it("keeps checks out of Open", () => {
    expect(inScope("open", "planned")).toBe(false);
    expect(inScope("closed", "planned")).toBe(true);
    expect(inScope("closed", "done")).toBe(true);
  });
});

describe("learned importance and task suggestions", () => {
  it("lets the learned importance reorder a group", () => {
    const rows = [item("a", { kind: "decision" }), item("b", { payload: { importance_score: 0.9 } })];
    expect(splitTop(rows, 1).top[0].id).toBe("b");
  });

  it("treats task suggestions as proposals", () => {
    expect(verbsFor(item("p", { kind: "task_proposal" }))[0].action).toBe("approve");
  });
});

describe("webSourceOf", () => {
  it("reads a check's web page and rejects non-web urls", () => {
    expect(
      webSourceOf({ payload: { source: { url: "https://www.example.org/a", title: " RFC ", quote: "q" } } }),
    ).toEqual({ url: "https://www.example.org/a", title: "RFC", quote: "q", host: "example.org" });
    expect(webSourceOf({ payload: { source: { url: "javascript:alert(1)" } } })).toBeNull();
    expect(webSourceOf({ payload: { check_day: "2026-12-14" } })).toBeNull();
  });
});
