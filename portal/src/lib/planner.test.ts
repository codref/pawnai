import { describe, expect, it } from "vitest";
import { addDays, minutesOf, recordingSpan, stampAt, startOfWeek } from "./planner";

describe("planner dates", () => {
  it("starts the week on Monday", () => {
    expect(startOfWeek("2026-11-27")).toBe("2026-11-23");
    expect(startOfWeek("2026-11-23")).toBe("2026-11-23");
  });

  it("rolls across a month", () => {
    expect(addDays("2026-11-30", 1)).toBe("2026-12-01");
    expect(addDays("2026-12-01", -1)).toBe("2026-11-30");
  });

  it("treats a date-only stamp as untimed", () => {
    expect(minutesOf("2026-11-27")).toBeNull();
    expect(minutesOf("2026-11-27T09:30:00")).toBe(9 * 60 + 30);
    expect(stampAt("2026-11-27", 9 * 60 + 30)).toBe("2026-11-27T09:30:00");
  });
});

describe("recordingSpan", () => {
  const end = new Date("2026-11-27T10:44:00");

  it("places a one-shot upload duration before the finish stamp", () => {
    const span = recordingSpan({
      created_at: end.toISOString(),
      updated_at: end.toISOString(),
      duration_seconds: 42 * 60,
    });
    expect(span).not.toBeNull();
    expect(span!.end.getTime()).toBe(end.getTime());
    expect(span!.end.getTime() - span!.start.getTime()).toBe(42 * 60 * 1000);
  });

  it("places a chunked recording at the earliest stamp", () => {
    const first = new Date(end.getTime() - 40 * 60 * 1000);
    const span = recordingSpan({
      created_at: first.toISOString(),
      updated_at: end.toISOString(),
      duration_seconds: 42 * 60,
    });
    expect(span!.start.getTime()).toBe(first.getTime());
    expect(span!.end.getTime() - span!.start.getTime()).toBe(42 * 60 * 1000);
  });

  it("prefers an explicit start and end", () => {
    const start = new Date("2026-11-27T15:10:00");
    const finish = new Date("2026-11-27T15:30:00");
    const span = recordingSpan({
      start: start.toISOString(),
      end: finish.toISOString(),
      created_at: end.toISOString(),
      duration_seconds: 5,
    });
    expect(span!.start.getTime()).toBe(start.getTime());
    expect(span!.end.getTime()).toBe(finish.getTime());
  });
});
