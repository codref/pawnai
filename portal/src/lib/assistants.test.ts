import { describe, expect, it } from "vitest";
import { clipTotal, commandSummary, linuxConfigSnippet, presenceFlags, presenceLevel } from "./assistants";

const NOW = Date.parse("2026-11-27T12:00:00Z");
const ago = (s: number) => new Date(NOW - s * 1000).toISOString();

describe("presenceLevel", () => {
  it("uses a fresh report", () => {
    expect(presenceLevel({ presence: { state: "away" }, presence_at: ago(30), last_seen: ago(30) }, 600, NOW)).toBe("away");
    expect(presenceLevel({ presence: {}, presence_at: ago(30), last_seen: null }, 600, NOW)).toBe("active");
  });
  it("falls back to last_seen, then offline", () => {
    expect(presenceLevel({ presence: { state: "active" }, presence_at: ago(3600), last_seen: ago(60) }, 600, NOW)).toBe("idle");
    expect(presenceLevel({ presence: { state: "active" }, presence_at: ago(3600), last_seen: ago(3600) }, 600, NOW)).toBe("offline");
    expect(presenceLevel({ presence: {}, presence_at: null, last_seen: null }, 600, NOW)).toBe("offline");
  });
});

describe("presenceLevel with server timestamps", () => {
  it("treats naive (no zone) timestamps as UTC", () => {
    const naive = (s: number) => new Date(NOW - s * 1000).toISOString().replace("Z", "");
    expect(presenceLevel({ presence: { state: "active" }, presence_at: naive(30), last_seen: naive(30) }, 600, NOW)).toBe("active");
    expect(presenceLevel({ presence: {}, presence_at: null, last_seen: naive(60) }, 600, NOW)).toBe("idle");
  });
});

describe("labels", () => {
  it("summarises commands", () => {
    expect(commandSummary({ tool: "timer_set", args: { seconds: "600", label: "pasta" } })).toBe("10 min · pasta");
    expect(commandSummary({ tool: "timer_set", args: { seconds: "45" } })).toBe("45 s");
    expect(commandSummary({ tool: "access_approve", args: { requester: "laptop", minutes: "15" } })).toBe("laptop for 15 min");
    expect(commandSummary({ tool: "speak", args: { text: "ciao" } })).toBe("ciao");
  });
  it("lists presence flags and clip totals", () => {
    expect(presenceFlags({ presence: { headset: true, on_call: true } })).toEqual(["headset", "on a call"]);
    expect(clipTotal({ confirmed: 3, barge: 2 })).toBe(5);
  });
  it("builds the Linux snippet", () => {
    const text = linuxConfigSnippet("http://pawn:8000", "abc", "tok");
    expect(text).toContain("--device-id abc --device-token tok");
    expect(text).toContain("  device_id: abc");
  });
});
