import { describe, expect, it } from "vitest";
import { parseArchiveCommand } from "./archive";

describe("parseArchiveCommand", () => {
  it("ignores other text", () => {
    expect(parseArchiveCommand("hello")).toBeNull();
    expect(parseArchiveCommand("/archived stuff")).toBeNull();
  });

  it("sends a date as the local midnight", () => {
    const cmd = parseArchiveCommand("/archive 2026-12-01");
    expect(cmd?.kind).toBe("archive");
    if (cmd?.kind !== "archive") return;
    expect(new Date(cmd.before).getTime()).toBe(new Date(2026, 11, 1).getTime());
    expect(cmd.label).toBe("before 2026-12-01");
  });

  it("passes relative ages through", () => {
    expect(parseArchiveCommand("/archive 30d")).toEqual({ kind: "archive", before: "30d", label: "older than 30 days" });
    expect(parseArchiveCommand("/archive 1 w")).toEqual({ kind: "archive", before: "1w", label: "older than 1 week" });
  });

  it("explains bad input", () => {
    expect(parseArchiveCommand("/archive")?.kind).toBe("usage");
    expect(parseArchiveCommand("/archive 2026-02-31")?.kind).toBe("usage");
    expect(parseArchiveCommand("/unarchive now")?.kind).toBe("usage");
    expect(parseArchiveCommand("/unarchive")).toEqual({ kind: "unarchive" });
  });
});
