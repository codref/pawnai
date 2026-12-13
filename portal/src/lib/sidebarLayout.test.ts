import { describe, expect, it } from "vitest";
import { DEFAULT_WIDTH, effectiveMode, readPrefs, toggled, type ToggleState } from "./sidebarLayout";

const loader = (saved: Record<string, string>) => (key: string, fallback: string) => saved[key] ?? fallback;

describe("readPrefs", () => {
  it("defaults to a docked vault on the right, chats open, on a wide screen", () => {
    const p = readPrefs(loader({}), true);
    expect(p).toMatchObject({ place: "right", mode: "docked", leftTab: "chats", leftOpen: true });
    expect(p.vaultWidth).toBe(DEFAULT_WIDTH);
  });

  it("starts closed and as an overlay on a narrow screen", () => {
    expect(readPrefs(loader({}), false)).toMatchObject({ mode: "overlay", leftOpen: false });
  });

  it("migrates the old right-drawer keys", () => {
    const p = readPrefs(loader({ "layout.right": "0", "layout.rightWidth": "420" }), true);
    expect(p.mode).toBe("hidden");
    expect(p.vaultWidth).toBe(420);
    expect(readPrefs(loader({ "layout.right": "1" }), false).mode).toBe("docked");
  });

  it("remembers a closed left drawer and the saved vault prefs", () => {
    const p = readPrefs(
      loader({
        "layout.left": "0",
        "layout.vault.place": "left-tab",
        "layout.vault.mode": "overlay",
        "layout.vault.leftTab": "vault",
        "layout.right": "1",
      }),
      true,
    );
    expect(p).toMatchObject({ place: "left-tab", mode: "overlay", leftTab: "vault", leftOpen: false });
  });

  it("ignores junk", () => {
    const p = readPrefs(loader({ "layout.vault.place": "top", "layout.vaultWidth": "9000" }), true);
    expect(p.place).toBe("right");
    expect(p.vaultWidth).toBe(DEFAULT_WIDTH);
  });
});

describe("toggled", () => {
  const base: ToggleState = { place: "right", mode: "docked", peek: false, leftOpen: true, leftTab: "chats" };

  it("hides and re-docks a docked vault", () => {
    const hidden = toggled(base);
    expect(hidden.mode).toBe("hidden");
    expect(toggled(hidden).mode).toBe("docked");
  });

  it("slides an overlay in and out without changing the mode", () => {
    const out = toggled({ ...base, mode: "overlay" });
    expect(out).toMatchObject({ mode: "overlay", peek: true });
    expect(toggled(out).peek).toBe(false);
  });

  it("treats docked as overlay on a narrow screen", () => {
    expect(effectiveMode("docked", true)).toBe("overlay");
    expect(toggled(base, true)).toMatchObject({ mode: "docked", peek: true });
  });

  it("switches the left drawer's tab in left-tab", () => {
    const onVault = toggled({ ...base, place: "left-tab", leftOpen: false });
    expect(onVault).toMatchObject({ leftOpen: true, leftTab: "vault" });
    expect(toggled(onVault)).toMatchObject({ leftOpen: true, leftTab: "chats" });
  });
});
