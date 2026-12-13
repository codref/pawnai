import { describe, expect, it } from "vitest";
import type { TrailPage, TrailVisit } from "@/api/types";
import { dwellLabel, groupVisits, spanRange, startOfLocalDay } from "./trail";

function page(id: string): TrailPage {
  return {
    id,
    url: `https://${id}.example/`,
    open_url: `https://${id}.example/`,
    title: id,
    domain: `${id}.example`,
    first_seen: null,
    last_seen: null,
    visit_count: 1,
    dwell_total_s: 0,
    has_text: false,
    indexed: false,
    library_id: null,
  };
}

function visit(id: string, p: string, at: Date, dwell = 10): TrailVisit {
  return { id, visited_at: at.toISOString(), left_at: null, dwell_s: dwell, referrer: null, transition: null, device: null, page: page(p) };
}

describe("groupVisits", () => {
  it("one row per page per local day, newest first", () => {
    const day = startOfLocalDay(new Date(2026, 11, 10, 15));
    const at = (h: number, d = 0) => new Date(day.getFullYear(), day.getMonth(), day.getDate() - d, h, 0);
    const days = groupVisits([
      visit("v4", "a", at(18)),
      visit("v3", "b", at(12)),
      visit("v2", "a", at(9), 30),
      visit("v1", "a", at(20, 1)),
    ]);
    expect(days.map((d) => d.visits)).toEqual([3, 1]);
    expect(days[0].rows.map((r) => [r.page.id, r.count, r.dwell])).toEqual([
      ["a", 2, 40],
      ["b", 1, 10],
    ]);
    expect(days[1].rows[0].page.id).toBe("a");
  });
});

describe("helpers", () => {
  it("formats dwell", () => {
    expect(dwellLabel(42)).toBe("42s");
    expect(dwellLabel(185)).toBe("3 min");
    expect(dwellLabel(4800)).toBe("1 h 20");
  });
  it("spans start at local midnight", () => {
    const now = new Date(2026, 11, 13, 15).getTime();
    expect(spanRange("all", now)).toEqual({});
    expect(new Date(spanRange("today", now).from!).getHours()).toBe(0);
    expect(new Date(spanRange("week", now).from!).getDate()).toBe(7);
  });
});
