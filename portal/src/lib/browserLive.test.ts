import { describe, expect, it } from "vitest";
import {
  endedText,
  liveSocketUrl,
  loginUrl,
  modifiersOf,
  mouseButton,
  needsHuman,
  normalizeAddress,
  tabLabel,
  toPageCoords,
} from "./browserLive";

describe("browser live view helpers", () => {
  it("builds the socket URL on the page's host", () => {
    expect(liveSocketUrl({ protocol: "https:", host: "pawn.lan:8000" })).toBe(
      "wss://pawn.lan:8000/v1/portal/browser/live",
    );
    expect(liveSocketUrl({ protocol: "http:", host: "localhost" }, "https://t.example/a?b=1")).toBe(
      "ws://localhost/v1/portal/browser/live?url=https%3A%2F%2Ft.example%2Fa%3Fb%3D1",
    );
  });

  it("maps a point on the scaled frame to page pixels", () => {
    const rect = { left: 10, top: 20, width: 683, height: 450 };
    const meta = { deviceWidth: 1366, deviceHeight: 900 };
    expect(toPageCoords(10, 20, rect, meta)).toEqual({ x: 0, y: 0 });
    expect(toPageCoords(10 + 341.5, 20 + 225, rect, meta)).toEqual({ x: 683, y: 450 });
    expect(toPageCoords(-50, 9999, rect, meta)).toEqual({ x: 0, y: 900 });
  });

  it("encodes modifiers and buttons the DevTools way", () => {
    expect(modifiersOf({ altKey: true, ctrlKey: true, metaKey: false, shiftKey: true })).toBe(11);
    expect(mouseButton(0)).toBe("left");
    expect(mouseButton(2)).toBe("right");
    expect(mouseButton(9)).toBe("none");
  });

  it("finds the login URL on needs_human items", () => {
    expect(loginUrl({ payload: { needs_human: true, url: "https://a.example/", login_url: "https://login.example/x" } })).toBe(
      "https://login.example/x",
    );
    expect(loginUrl({ payload: { code: "needs_human", url: "https://a.example/" } })).toBe("https://a.example/");
    expect(loginUrl({ payload: { needs_human: true, url: "file:///etc/passwd" } })).toBe("");
    expect(loginUrl({ payload: { url: "https://a.example/" } })).toBe("");
    expect(needsHuman({ payload: { needs_human: true } })).toBe(true);
    expect(needsHuman({ payload: null })).toBe(false);
  });

  it("normalises the address bar and labels", () => {
    expect(normalizeAddress(" teams.microsoft.com ")).toBe("https://teams.microsoft.com");
    expect(normalizeAddress("http://x.io")).toBe("http://x.io");
    expect(normalizeAddress("")).toBe("");
    expect(tabLabel({ url: "https://teams.example/v2", title: "" })).toBe("teams.example");
    expect(tabLabel({ url: "about:blank", title: "" })).toBe("about:blank");
    expect(tabLabel({ url: "x", title: " Inbox " })).toBe("Inbox");
    expect(endedText("idle")).toMatch(/without input/);
    expect(endedText("other", "Setup missing")).toBe("Setup missing");
  });
});
