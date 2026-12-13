import { describe, expect, it } from "vitest";
import { webQuoteDraft } from "./quoteDraft";

describe("webQuoteDraft", () => {
  it("quotes the passage of a web side chat", () => {
    expect(webQuoteDraft({ kind: "web", ref: "https://x.example/", quote: " one\n\ntwo " })).toBe("> one\n>\n> two\n\n");
  });
  it("is empty for other origins, no quote, or promoted chats", () => {
    expect(webQuoteDraft({ kind: "file", ref: "a.md", quote: "q" })).toBe("");
    expect(webQuoteDraft({ kind: "web", ref: "https://x.example/" })).toBe("");
    expect(webQuoteDraft({ kind: "web", ref: "https://x.example/", quote: "q", promoted: true })).toBe("");
    expect(webQuoteDraft(null)).toBe("");
  });
});
