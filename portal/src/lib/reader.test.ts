import { describe, expect, it } from "vitest";
import { initialMode, stepSize } from "./reader";

describe("reader prefs", () => {
  it("steps the text size within bounds", () => {
    expect(stepSize({ size: 17, serif: true }, 1).size).toBe(18);
    expect(stepSize({ size: 14, serif: true }, -1).size).toBe(14);
    expect(stepSize({ size: 22, serif: false }, 1)).toEqual({ size: 22, serif: false });
    expect(stepSize({ size: 99, serif: true }, -1).size).toBe(16);
  });

  it("opens in the reader unless the read failed and the page can be framed", () => {
    expect(initialMode(false, true)).toBe("reader");
    expect(initialMode(false, false)).toBe("reader");
    expect(initialMode(true, undefined)).toBe("reader");
    expect(initialMode(true, false)).toBe("reader");
    expect(initialMode(true, true)).toBe("page");
  });
});
