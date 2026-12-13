import { describe, expect, it } from "vitest";
import { agoLabel, dayKey, dayLabel } from "./time";

const at = (y: number, mo: number, d: number, h = 12, mi = 0): number => new Date(y, mo - 1, d, h, mi).getTime();
const iso = (ms: number): string => new Date(ms).toISOString();

describe("chat time labels", () => {
  const now = at(2026, 12, 14, 10, 0);

  it("labels recent days by name", () => {
    expect(dayLabel(iso(at(2026, 12, 14, 0, 5)), now)).toBe("Today");
    expect(dayLabel(iso(at(2026, 12, 13, 23, 59)), now)).toBe("Yesterday");
    expect(dayLabel(iso(at(2026, 12, 10)), now)).toBe(
      new Date(at(2026, 12, 10)).toLocaleDateString(undefined, { weekday: "long" }),
    );
  });

  it("adds the year only for other years", () => {
    expect(dayLabel(iso(at(2025, 3, 1)), now)).toMatch(/2025/);
    expect(dayLabel(iso(at(2026, 3, 1)), now)).not.toMatch(/2026/);
  });

  it("groups by local day", () => {
    expect(dayKey(iso(at(2026, 12, 14, 0, 1)))).toBe("2026-12-14");
    expect(dayKey(null)).toBe("");
  });

  it("says how long ago within a day", () => {
    expect(agoLabel(iso(now - 20_000), now)).toBe("just now");
    expect(agoLabel(iso(now - 5 * 60_000), now)).toBe("5m ago");
    expect(agoLabel(iso(now - 2 * 3_600_000), now)).toBe("2h ago");
    expect(agoLabel(iso(now - 30 * 3_600_000), now)).toBe("");
  });
});
