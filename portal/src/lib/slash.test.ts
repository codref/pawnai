import { describe, expect, it } from "vitest";
import { filterSlash, slashQuery } from "./slash";
import type { SlashPayload } from "@/api";

const DATA: SlashPayload = {
  builtin: [
    { command: "/idea", usage: "/idea <line>", help: "Write an idea note." },
    { command: "/research", usage: "/research <q>", help: "Background web read." },
    { command: "/reset", usage: "/reset", help: "Clear this conversation." },
  ],
  skills: [
    { command: "/teams", aliases: ["/teams_message"], usage: "/teams <request>", help: "Message a colleague on Teams", skill: "teams_message" },
    { command: "/standup", usage: "/standup <request>", help: "Daily standup", skill: "standup" },
  ],
};

describe("slashQuery", () => {
  it("only matches a lone first word", () => {
    expect(slashQuery("/")).toBe("");
    expect(slashQuery("/Te")).toBe("te");
    expect(slashQuery("/teams hi")).toBeNull();
    expect(slashQuery("hello /teams")).toBeNull();
  });
});

describe("filterSlash", () => {
  it("lists skills before built-ins", () => {
    expect(filterSlash(DATA, "").map((o) => o.command)).toEqual(["/teams", "/standup", "/idea", "/research", "/reset"]);
  });
  it("matches prefixes, aliases, then help text", () => {
    expect(filterSlash(DATA, "re").map((o) => o.command)).toEqual(["/research", "/reset"]);
    expect(filterSlash(DATA, "teams_m").map((o) => o.skill)).toEqual(["teams_message"]);
    expect(filterSlash(DATA, "colleague").map((o) => o.command)).toEqual(["/teams"]);
    expect(filterSlash(null, "x")).toEqual([]);
  });
});
