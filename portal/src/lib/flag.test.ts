import { describe, expect, it } from "vitest";
import { parseFlagCommand, systemIssueId } from "./flag";

describe("parseFlagCommand", () => {
  it("reads the note", () => {
    expect(parseFlagCommand("/flag")).toBe("");
    expect(parseFlagCommand(" /FLAG  it printed JSON\nagain ")).toBe("it printed JSON\nagain");
  });

  it("ignores other text", () => {
    expect(parseFlagCommand("/flagged")).toBeNull();
    expect(parseFlagCommand("please /flag this")).toBeNull();
  });
});

describe("systemIssueId", () => {
  it("knows System chats by their id", () => {
    expect(systemIssueId("sys-3a9c")).toBe("3a9c");
    expect(systemIssueId("0071336e")).toBeNull();
  });
});
