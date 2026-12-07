import { describe, expect, it } from "vitest";
import type { InboxBoard, InboxItem } from "@/api";
import {
  KEY_ZONES,
  addDays,
  boardOrder,
  cardItems,
  dropPlan,
  moveLocal,
  overLimit,
  sessionCountsLine,
  watchGroupLine,
  workingDayAfter,
} from "./inboxBoard";

function item(id: string, over: Partial<InboxItem> = {}): InboxItem {
  return {
    id,
    short_id: id,
    source_kind: "session",
    source_ref: "weekly",
    kind: "commitment",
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

function board(): InboxBoard {
  return {
    today: "2026-12-07",
    limits: { today: 5 },
    watch_days: 7,
    approvals: [item("p", { kind: "task_proposal", lane: "approvals" })],
    incoming: [
      {
        key: "session:weekly",
        source_kind: "session",
        source_ref: "weekly",
        title: "Weekly",
        summary: null,
        created_at: null,
        items: [item("a"), item("b")],
        counts: { for_you: 2, ledger: 12, impacts: 2, fold: 0, unknown_speakers: 1 },
      },
      { key: "item:m", item: item("m", { source_kind: "manual" }), created_at: null },
    ],
    today_items: [],
    week: [
      { day: "2026-12-08", items: [] },
      { day: "2026-12-09", items: [] },
    ],
    watch: [{ person: "Paul", items: [{ ...item("w", { lane: "watch" }), reason: "it names you" }], threads: [], kinds: { commitment: 1 } }],
    snoozed: [],
    done: [],
    lanes: {},
  };
}

const CTX = { today: "2026-12-07", watchDays: 7 };

describe("inbox board drops", () => {
  it("maps every zone to an existing action", () => {
    expect(dropPlan("today", CTX)).toMatchObject({ action: "check", arg: "2026-12-07" });
    expect(dropPlan("week", { ...CTX, day: "2026-12-09" })).toMatchObject({ action: "check", arg: "2026-12-09" });
    expect(dropPlan("week", CTX).arg).toBe("2026-12-08"); // Monday → Tuesday
    expect(dropPlan("watch", CTX)).toMatchObject({ action: "later", arg: "2026-12-14" });
    expect(dropPlan("done", CTX).action).toBe("done");
    expect(dropPlan("keep", CTX).action).toBe("file");
    expect(dropPlan("background", CTX).action).toBe("mute");
    expect(dropPlan("never", CTX).action).toBe("ignore");
    expect(KEY_ZONES["1"]).toBe("today");
  });

  it("skips weekends and counts days", () => {
    expect(workingDayAfter("2026-12-11")).toBe("2026-12-14"); // Friday → Monday
    expect(addDays("2026-12-30", 3)).toBe("2027-01-02");
    expect(overLimit(6, 5)).toBe(true);
    expect(overLimit(5, 5)).toBe(false);
  });

  it("a session card carries all its inbox items", () => {
    const b = board();
    expect(cardItems(b.incoming[0]).map((i) => i.id)).toEqual(["a", "b"]);
    expect(boardOrder(b)).toEqual(["a", "b", "m", "w"]);
  });

  it("moves a whole session card to Today locally", () => {
    const b = board();
    const next = moveLocal(b, ["a", "b"], "today", dropPlan("today", CTX));
    expect(next.incoming.map((c) => c.key)).toEqual(["item:m"]);
    expect(next.today_items.map((i) => [i.id, i.status, i.payload.check_day])).toEqual([
      ["a", "planned", "2026-12-07"],
      ["b", "planned", "2026-12-07"],
    ]);
  });

  it("moves one item to a week day, to watch, and drops on Keep", () => {
    let b = moveLocal(board(), ["a"], "week", dropPlan("week", { ...CTX, day: "2026-12-09" }));
    expect(b.week[1].items.map((i) => i.id)).toEqual(["a"]);
    expect(b.incoming[0]).toMatchObject({ counts: { for_you: 1 } });
    b = moveLocal(b, ["w"], "watch", dropPlan("watch", CTX));
    expect(b.watch).toEqual([]);
    expect(b.snoozed[0]).toMatchObject({ id: "w", status: "snoozed", snooze_until: "2026-12-14" });
    b = moveLocal(b, ["m"], "keep", dropPlan("keep", CTX));
    expect(b.incoming.map((c) => c.key)).toEqual(["session:weekly"]);
  });

  it("summarises session cards and watch groups", () => {
    const card = board().incoming[0];
    if (!("items" in card)) throw new Error("session card expected");
    expect(sessionCountsLine(card)).toBe("2 for you · 12 in ledger · 2 impacts · 1 unknown speaker");
    expect(watchGroupLine({ commitment: 2, decision: 1 }, ["Q1 planning"])).toBe("2 commitments · 1 decision · Q1 planning");
  });
});
