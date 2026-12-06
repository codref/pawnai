import { beforeEach, describe, expect, it } from "vitest";
import { FONT_OPTIONS, applyFont, font, fontOption, setFont } from "./fonts";

beforeEach(() => {
  localStorage.clear();
  document.body.removeAttribute("style");
  delete document.body.dataset.pawnFont;
  font.value = "default";
});

describe("fonts", () => {
  it("keeps Quasar's font by default", () => {
    applyFont("default");
    expect(document.body.style.getPropertyValue("--pawn-font")).toBe("");
    expect(document.body.dataset.pawnFont).toBe("default");
  });

  it("falls back to default for unknown ids", () => {
    expect(fontOption("comic-sans").id).toBe("default");
    setFont("comic-sans" as never);
    expect(font.value).toBe("default");
    expect(localStorage.getItem("pawn.portal.font")).toBeNull();
  });

  it("persists the choice and paints the stack and size adjust", () => {
    setFont("vt323");
    expect(localStorage.getItem("pawn.portal.font")).toBe("vt323");
    expect(document.body.style.getPropertyValue("--pawn-font")).toContain('"VT323"');
    expect(document.body.style.getPropertyValue("--pawn-font-adjust")).toBe("0.6");
    setFont("system-mono");
    expect(document.body.style.getPropertyValue("--pawn-font-adjust")).toBe("");
    setFont("default");
    expect(document.body.style.getPropertyValue("--pawn-font")).toBe("");
  });

  it("gives every bundled font a fallback family", () => {
    for (const f of FONT_OPTIONS.filter((o) => o.stack)) {
      expect(f.stack).toMatch(/(sans-serif|monospace)$/);
    }
  });
});
