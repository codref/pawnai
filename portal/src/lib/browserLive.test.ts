import { describe, expect, it } from "vitest";
import {
  addressMark,
  endedText,
  liveSocketUrl,
  loginUrl,
  modifiersOf,
  mouseButton,
  needsHuman,
  normalizeAddress,
  openToOthers,
  phoneViewport,
  sizeLabel,
  tabLabel,
  toPageCoords,
  TouchGesture,
} from "./browserLive";

const ONION = "2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion";

describe("browser live view helpers", () => {
  it("builds the socket URL on the page's host", () => {
    expect(liveSocketUrl({ protocol: "https:", host: "pawn.lan:8000" })).toBe(
      "wss://pawn.lan:8000/v1/portal/browser/live?profile=server",
    );
    expect(liveSocketUrl({ protocol: "http:", host: "localhost" }, "tor", true)).toBe(
      "ws://localhost/v1/portal/browser/live?profile=tor&private=1",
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

  it("says how the page is reached", () => {
    expect(addressMark(`http://${ONION}/`)).toMatchObject({ icon: "vpn_lock", warn: false });
    expect(addressMark("https://a.example/")).toMatchObject({ icon: "lock", warn: false });
    expect(addressMark("http://a.example/b.onion")).toMatchObject({ icon: "lock_open", warn: true });
    expect(openToOthers({ protocol: "http:", hostname: "192.168.1.4" })).toBe(true);
    expect(openToOthers({ protocol: "http:", hostname: "localhost" })).toBe(false);
    expect(openToOthers({ protocol: "https:", hostname: "pawn.lan" })).toBe(false);
  });

  it("fits pages to a phone, coarsely over Tor", () => {
    expect(phoneViewport(1200, 800, "tor")).toBeNull();
    expect(phoneViewport(0, 0, "tor")).toBeNull();
    expect(phoneViewport(412, 733, "server")).toEqual({ width: 412, height: 733 });
    expect(phoneViewport(412, 733, "tor")).toEqual({ width: 400, height: 700 });
    expect(phoneViewport(360, 180, "tor")).toEqual({ width: 350, height: 300 });
  });

  it("tells a tap from a scroll", () => {
    const g = new TouchGesture();
    g.down(100, 100);
    expect(g.move(103, 102)).toBeNull();
    expect(g.up()).toBe(true);
    g.down(100, 100);
    expect(g.move(100, 60)).toEqual({ dx: 0, dy: 40 });
    expect(g.move(100, 59)).toEqual({ dx: 0, dy: 1 }); // past the slop every pixel counts
    expect(g.up()).toBe(false);
    g.down(1, 1);
    g.cancel();
    expect(g.up()).toBe(false);
  });

  it("labels sizes", () => {
    expect(sizeLabel({ state: "running", received: 3_200_000, size: 12_000_000 })).toBe("3.2 MB of 12 MB");
    expect(sizeLabel({ state: "running", received: 840_000, size: 0 })).toBe("840 kB");
    expect(sizeLabel({ state: "ready", received: 5, size: 5 })).toBe("1 kB");
  });

  it("normalises the address bar and labels", () => {
    expect(normalizeAddress(" teams.microsoft.com ")).toBe("https://teams.microsoft.com");
    expect(normalizeAddress("http://x.io")).toBe("http://x.io");
    expect(normalizeAddress("")).toBe("");
    expect(tabLabel({ url: "https://teams.example/v2", title: "" })).toBe("teams.example");
    expect(normalizeAddress(`${ONION}/x`)).toBe(`http://${ONION}/x`);
    expect(tabLabel({ url: "about:blank", title: "about:blank" })).toBe("New tab");
    expect(tabLabel({ url: "x", title: " Inbox " })).toBe("Inbox");
    expect(endedText("idle")).toMatch(/without input/);
    expect(endedText("other", "Setup missing")).toBe("Setup missing");
  });
});
