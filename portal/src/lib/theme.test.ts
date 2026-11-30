import { beforeEach, describe, expect, it } from "vitest";
import { CYBER_BRAND, SKIN_CLASS, STOCK_BRAND, applySkin, mode, setMode, setSkin, skin } from "./theme";

beforeEach(() => {
  localStorage.clear();
  document.body.className = "";
  document.body.removeAttribute("style");
  mode.value = "dark";
  skin.value = "default";
});

describe("applySkin", () => {
  it("restores the stock primary and clears the skin class", () => {
    document.body.classList.add(SKIN_CLASS);
    applySkin("default");
    expect(document.body.classList.contains(SKIN_CLASS)).toBe(false);
    expect(document.body.style.getPropertyValue("--q-primary")).toBe(STOCK_BRAND.primary);
  });

  it("applies the cyberpunk class and the deep-cyan primary", () => {
    applySkin("cyberpunk");
    expect(document.body.classList.contains(SKIN_CLASS)).toBe(true);
    expect(document.body.style.getPropertyValue("--q-primary")).toBe(CYBER_BRAND.primary);
  });
});

describe("setMode / setSkin", () => {
  it("persists both keys and paints the skin", () => {
    setSkin("cyberpunk");
    setMode("light");
    expect(localStorage.getItem("pawn.portal.skin")).toBe("cyberpunk");
    expect(localStorage.getItem("pawn.portal.theme")).toBe("light");
    expect(skin.value).toBe("cyberpunk");
    expect(mode.value).toBe("light");
    expect(document.body.classList.contains(SKIN_CLASS)).toBe(true);
    expect(document.body.style.getPropertyValue("--q-primary")).toBe(CYBER_BRAND.primary);
  });
});
