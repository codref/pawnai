import { describe, expect, it } from "vitest";
import { frontForCopy, frontFromYaml, frontYaml, isEncryptedKey, labelledKey, noteName, splitHead } from "./noteText";
import { minimalChange } from "./textDiff";

describe("splitHead", () => {
  it.each(["plain", "---\na: 1\n---\n\nbody\n", "---\na: 1\n---\nbody", "---\na: 1\n---", "--- not\nfm", "---\na: 1\n---\n\n\n  x"])(
    "front + body is the text: %j",
    (t) => {
      const { front, body } = splitHead(t);
      expect(front + body).toBe(t);
    },
  );
  it("takes one blank line with the fence", () => {
    expect(splitHead("---\na: 1\n---\n\n\nx").body).toBe("\nx");
  });
});

it("yaml round trip and copies", () => {
  const front = "---\nid: 1\ntitle: T\ncreated: x\n---\n\n";
  expect(frontYaml(front)).toBe("id: 1\ntitle: T\ncreated: x");
  expect(frontFromYaml(frontYaml(front))).toBe(front);
  expect(frontForCopy(front)).toBe("---\ntitle: T\n---\n\n");
  expect(frontFromYaml("  ")).toBe("");
});

it("names", () => {
  expect(labelledKey("a/b.md.enc", "copy")).toBe("a/b (copy).md.enc");
  expect(labelledKey("a/b.md", "copy")).toBe("a/b (copy).md");
  expect(noteName("a/b.md.enc")).toBe("b");
  expect(isEncryptedKey("a/b.md")).toBe(false);
});

it("minimalChange", () => {
  expect(minimalChange("abc", "abc")).toBeNull();
  for (const [a, b] of [["aaa", "aa"], ["hello world", "hello big world"], ["", "x"], ["x", ""]]) {
    const c = minimalChange(a, b)!;
    expect(a.slice(0, c.from) + c.insert + a.slice(c.to)).toBe(b);
  }
});
