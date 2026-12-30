import { beforeEach, describe, expect, it } from "vitest";
import { renderMarkdown, repairUrl } from "./markdown";
import {
  carryPreview,
  clampRect,
  clampTray,
  closePreview,
  defaultRect,
  dragRect,
  frontPreview,
  hostOf,
  minimizePreview,
  MIN_H,
  MIN_W,
  openPreview,
  previews,
  previewTarget,
  restorePreview,
  takeCarried,
} from "./linkPreview";

const click = { button: 0, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, defaultPrevented: false };

function linkIn(md: string): HTMLAnchorElement {
  const div = document.createElement("div");
  div.innerHTML = renderMarkdown(md);
  return div.querySelector("a") as HTMLAnchorElement;
}

describe("previewTarget", () => {
  it("previews plain clicks on web links rendered from Markdown", () => {
    const a = linkIn("see [HN](https://news.ycombinator.com/item?id=1)");
    expect(a.classList.contains("ext-link")).toBe(true);
    expect(a.target).toBe("_blank");
    expect(previewTarget(click, a)).toBe("https://news.ycombinator.com/item?id=1");
  });

  it("previews clicks on elements inside the link", () => {
    const a = linkIn("[**bold**](https://example.org/)");
    expect(previewTarget(click, a.querySelector("strong"))).toBe("https://example.org/");
  });

  it("leaves modifier, middle and handled clicks to the browser", () => {
    const a = linkIn("https://example.org/");
    expect(previewTarget({ ...click, ctrlKey: true }, a)).toBeNull();
    expect(previewTarget({ ...click, metaKey: true }, a)).toBeNull();
    expect(previewTarget({ ...click, shiftKey: true }, a)).toBeNull();
    expect(previewTarget({ ...click, button: 1 }, a)).toBeNull();
    expect(previewTarget({ ...click, defaultPrevented: true }, a)).toBeNull();
  });

  it("ignores wikilinks and non-web links", () => {
    expect(previewTarget(click, linkIn("[[Some note]]"))).toBeNull();
    expect(previewTarget(click, linkIn("[mail](mailto:a@b.c)"))).toBeNull();
    expect(previewTarget(click, null)).toBeNull();
  });

  it("repairs doubled schemes models write", () => {
    expect(repairUrl("httpshttps://words.filippo.io/nsa-advisory/")).toBe("https://words.filippo.io/nsa-advisory/");
    expect(repairUrl("https://https://a.example/x")).toBe("https://a.example/x");
    expect(repairUrl("httphttps://a.example/")).toBe("https://a.example/");
    expect(repairUrl("https//a.example/")).toBe("https://a.example/");
    expect(repairUrl("https://a.example/https://b")).toBe("https://a.example/https://b");
    const a = linkIn("3. [Advisory](httpshttps://words.filippo.io/nsa-advisory/)");
    expect(a.getAttribute("href")).toBe("https://words.filippo.io/nsa-advisory/");
    expect(previewTarget(click, a)).toBe("https://words.filippo.io/nsa-advisory/");
  });

  it("shows the host", () => {
    expect(hostOf("https://en.wikipedia.org/wiki/X")).toBe("en.wikipedia.org");
    expect(hostOf("not a url")).toBe("not a url");
  });
});

describe("popup window geometry", () => {
  it("starts centred and stays on screen", () => {
    expect(defaultRect(1000, 800)).toEqual({ x: 100, y: 80, w: 800, h: 640 });
    expect(clampRect({ x: -50, y: 900, w: 100, h: 100 }, 1000, 800)).toEqual({ x: 0, y: 560, w: MIN_W, h: MIN_H });
    expect(clampRect({ x: 0, y: 0, w: 5000, h: 5000 }, 1000, 800)).toEqual({ x: 0, y: 0, w: 1000, h: 800 });
  });

  it("moves and resizes from any edge", () => {
    const start = { x: 100, y: 100, w: 600, h: 400 };
    expect(dragRect(start, "move", 30, -20)).toEqual({ x: 130, y: 80, w: 600, h: 400 });
    expect(dragRect(start, "se", 50, 60)).toEqual({ x: 100, y: 100, w: 650, h: 460 });
    expect(dragRect(start, "nw", 40, 30)).toEqual({ x: 140, y: 130, w: 560, h: 370 });
    expect(dragRect(start, "w", 1000, 0)).toEqual({ x: 340, y: 100, w: MIN_W, h: 400 });
  });
});

describe("preview windows and chips", () => {
  beforeEach(() => (previews.value = []));
  const state = () => previews.value.map((w) => [w.url, w.minimized]);

  it("swaps the open window's page, but leaves a minimized one alone", () => {
    openPreview("https://a/");
    openPreview("https://b/");
    expect(state()).toEqual([["https://b/", false]]);
    minimizePreview(previews.value[0].id);
    expect(frontPreview()).toBeNull();
    openPreview("https://c/");
    expect(state()).toEqual([["https://b/", true], ["https://c/", false]]);
  });

  it("restores a chip when its link is clicked again, one window at a time", () => {
    openPreview("https://a/");
    minimizePreview(previews.value[0].id);
    openPreview("https://b/");
    openPreview("https://a/");
    expect(state()).toEqual([["https://a/", false], ["https://b/", true]]);
    restorePreview(previews.value[1].id);
    expect(state()).toEqual([["https://a/", true], ["https://b/", false]]);
    closePreview(previews.value[1].id);
    expect(state()).toEqual([["https://a/", true]]);
  });

  it("hands its state to the docked tab once", () => {
    carryPreview("https://a/", { mode: "page", chat: null, quote: "q" });
    expect(takeCarried("https://b/")).toBeNull();
    expect(takeCarried("https://a/")?.quote).toBe("q");
    expect(takeCarried("https://a/")).toBeNull();
  });

  it("keeps the chip tray on screen", () => {
    expect(clampTray(null, 1000, 800, 260, 40)).toEqual({ right: 16, bottom: 84 });
    expect(clampTray({ right: 5000, bottom: -20 }, 1000, 800, 260, 40)).toEqual({ right: 732, bottom: 8 });
  });
});
