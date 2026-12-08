import { describe, expect, it } from "vitest";
import { daysUntil, purgeLabel } from "./sessionTrash";

describe("session trash labels", () => {
  const now = Date.parse("2026-12-08T10:00:00Z");

  it("rounds days up and never goes negative", () => {
    expect(daysUntil("2026-12-09T09:00:00Z", now)).toBe(1);
    expect(daysUntil("2027-01-07T10:00:00Z", now)).toBe(30);
    expect(daysUntil("2026-12-01T10:00:00Z", now)).toBe(0);
    expect(daysUntil(null, now)).toBeNull();
    expect(daysUntil("nope", now)).toBeNull();
  });

  it("says when the session goes for good", () => {
    expect(purgeLabel("2026-12-09T10:00:00Z", now)).toBe("deleted for good in 1 day");
    expect(purgeLabel("2026-12-11T10:00:00Z", now)).toBe("deleted for good in 3 days");
    expect(purgeLabel("2026-12-08T09:00:00Z", now)).toBe("deleted for good on the next pass");
    expect(purgeLabel(undefined, now)).toBe("");
  });
});
