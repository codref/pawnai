import { describe, expect, it } from "vitest";
import { codePathCandidate, findPathCandidates, matchKnownKey } from "./pathLinks";

function variants(text: string): string[][] {
  return findPathCandidates(text).map((c) => c.variants);
}

describe("findPathCandidates", () => {
  it("finds a full path in prose and peels leading words", () => {
    const text = "I saved it to Pawn/Analyses/2026-12-13 Weekly sync.md, have a look.";
    const [c] = findPathCandidates(text);
    expect(c.hasSlash).toBe(true);
    expect(c.variants).toContain("Pawn/Analyses/2026-12-13 Weekly sync.md");
    expect(text.slice(c.end - "Pawn/Analyses/2026-12-13 Weekly sync.md".length, c.end)).toBe(
      "Pawn/Analyses/2026-12-13 Weekly sync.md",
    );
  });

  it("finds path fragments and bare names", () => {
    expect(variants("see Analyses/x.md")[0]).toContain("Analyses/x.md");
    const [c] = findPathCandidates("Created Weekly sync.md today");
    expect(c.hasSlash).toBe(false);
    expect(c.variants).toContain("Weekly sync.md");
  });

  it("ignores URLs and prose without an extension", () => {
    expect(findPathCandidates("open https://example.com/a/b.png now")).toEqual([]);
    expect(findPathCandidates("www.example.com/a.md")).toEqual([]);
    expect(findPathCandidates("and/or something else. Then more.")).toEqual([]);
    expect(findPathCandidates("version 1.2 is out")).toEqual([]);
  });

  it("handles several paths in one run", () => {
    const cs = findPathCandidates("Wrote Pawn/A.md and Pawn/B/c.pdf.");
    expect(cs.map((c) => c.variants.at(-1))).toEqual(["Pawn/A.md", "Pawn/B/c.pdf"]);
  });
});

describe("codePathCandidate", () => {
  it("accepts paths with or without extension", () => {
    expect(codePathCandidate("Pawn/Analyses/x.md")).toBe("Pawn/Analyses/x.md");
    expect(codePathCandidate("Pawn/People/Davide")).toBe("Pawn/People/Davide");
    expect(codePathCandidate("notes.md")).toBe("notes.md");
  });

  it("rejects code that is not a path", () => {
    expect(codePathCandidate("x = a / b")).toBeNull();
    expect(codePathCandidate("npm run build")).toBeNull();
    expect(codePathCandidate("https://x.com/a.md")).toBeNull();
  });
});

describe("matchKnownKey", () => {
  const keys = ["Pawn/Analyses/Weekly sync.md", "Pawn/People/Ann.md", "Pawn/Other/Ann.md"];
  it("matches exact, without .md, and by suffix", () => {
    expect(matchKnownKey("Pawn/Analyses/Weekly sync.md", keys)).toBe("Pawn/Analyses/Weekly sync.md");
    expect(matchKnownKey("Pawn/Analyses/Weekly sync", keys)).toBe("Pawn/Analyses/Weekly sync.md");
    expect(matchKnownKey("weekly sync.md", keys)).toBe("Pawn/Analyses/Weekly sync.md");
  });
  it("refuses ambiguous suffixes", () => {
    expect(matchKnownKey("Ann.md", keys)).toBeNull();
    expect(matchKnownKey("People/Ann.md", keys)).toBe("Pawn/People/Ann.md");
  });
});
