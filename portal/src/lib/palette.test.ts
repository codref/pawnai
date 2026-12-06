import { describe, expect, it } from "vitest";
import {
  GRADIENT_KEYS,
  SWATCH_KEYS,
  gradientCss,
  headerAccent,
  headerBackground,
  headerInk,
  swatchVar,
  tagColor,
  tagDots,
} from "./palette";

describe("palette", () => {
  it("matches the server allowlist", () => {
    expect([...SWATCH_KEYS].sort()).toEqual(
      ["red", "neon", "volt", "toxic", "violet", "ember", "hot", "ice", "steel"].sort(),
    );
    expect([...GRADIENT_KEYS].sort()).toEqual(
      ["synthwave", "glacier", "acid", "sunset", "nightcity", "blackwall"].sort(),
    );
  });

  it("maps keys to CSS and refuses unknown ones", () => {
    expect(swatchVar("hot")).toBe("var(--pawn-sw-hot)");
    expect(swatchVar("#ff0000")).toBeNull();
    expect(gradientCss("synthwave")).toBe("linear-gradient(90deg, var(--pawn-sw-hot), var(--pawn-sw-violet))");
    expect(gradientCss("blackwall", "180deg")).toContain("180deg, #0d141c, var(--pawn-sw-red)");
    expect(gradientCss("rainbow")).toBeNull();
  });

  it("derives header background, ink and accent", () => {
    expect(headerBackground({ type: "solid", swatch: "neon" })).toBe("var(--pawn-sw-neon)");
    expect(headerBackground(null)).toBeNull();
    expect(headerInk({ type: "solid", swatch: "volt" })).toBe("var(--pawn-sw-volt-ink)");
    expect(headerInk({ type: "gradient", gradient: "blackwall" })).toBe("#f4f7fa");
    expect(headerAccent({ type: "gradient", gradient: "blackwall" })).toBe("var(--pawn-sw-red)");
  });

  it("inherits tag colours from parents", () => {
    const map = { work: "neon", "work/acme": "hot" };
    expect(tagColor("work/acme/q3", map)).toEqual({ key: "hot", inherited: true });
    expect(tagColor("work/beta", map)).toEqual({ key: "neon", inherited: true });
    expect(tagColor("work", map)).toEqual({ key: "neon", inherited: false });
    expect(tagColor("home", map)).toBeNull();
    expect(tagColor("x", { x: "magenta" })).toBeNull();
  });

  it("draws a few distinct dots", () => {
    const map = { a: "red", b: "neon", c: "volt", d: "toxic", e: "red" };
    const dots = tagDots(["a", "e", "b", "plain", "c", "d"], map);
    expect(dots.colors).toEqual(["red", "neon", "volt"]);
    expect(dots.extra).toBe(1);
    expect(dots.all.find((t) => t.tag === "plain")?.color).toBeNull();
  });
});
