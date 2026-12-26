import { describe, expect, it } from "vitest";
import { clock, countdown, renderShared } from "./render";

function dom(text: string): HTMLElement {
  const el = document.createElement("div");
  el.innerHTML = renderShared(text);
  return el;
}

describe("renderShared", () => {
  it("shows raw HTML as text", () => {
    const el = dom('<img src=x onerror="alert(1)"><script>alert(2)</script>');
    expect(el.querySelector("img, script")).toBeNull();
    expect(el.textContent).toContain("<script>");
  });

  it("loads no remote images", () => {
    expect(dom("![tracker](https://evil.test/p.png)").querySelector("img")).toBeNull();
  });

  it("keeps web links and kills the rest", () => {
    const el = dom("[web](https://a.test) [vault](Notes/x.md) [js](javascript:alert(1))");
    const links = Array.from(el.querySelectorAll("a"));
    expect(links.filter((a) => a.getAttribute("href")).map((a) => a.getAttribute("href"))).toEqual([
      "https://a.test",
    ]);
    expect(links[0].getAttribute("rel")).toContain("noreferrer");
  });
});

describe("times", () => {
  it("formats", () => {
    expect(clock(3725)).toBe("1:02:05");
    expect(countdown(90_000_000)).toBe("1d 1h");
    expect(countdown(65_000)).toBe("1m 05s");
  });
});
