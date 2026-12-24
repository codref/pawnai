import { describe, expect, it } from "vitest";
import { fullLink, lifeLeft, ttlChoices, ttlMs } from "./shareText";
import type { Share, ShareLink } from "@/api";

describe("share lifetimes", () => {
  it("respects the server's limits", () => {
    expect(ttlMs("2d")).toBe(172_800_000);
    expect(ttlChoices("7d", "7d", false).map((o) => o.value)).toEqual(["1h", "24h", "7d"]);
    expect(ttlChoices("12h", "90d", true).map((o) => o.value)).toEqual(["12h", "1h", "24h", "7d", "30d", "never"]);
  });

  it("measures what is left of a link", () => {
    const share = { created_at: "2026-01-01T00:00:00Z", expires_at: "2026-01-05T00:00:00Z" } as Share;
    expect(lifeLeft(share, Date.parse("2026-01-02T00:00:00Z"))).toBe(75);
    expect(lifeLeft(share, Date.parse("2026-01-06T00:00:00Z"))).toBe(0);
    expect(lifeLeft({ ...share, expires_at: null })).toBeNull();
  });

  it("builds the link from the portal's origin unless a public one is set", () => {
    const res = { path: "/s#t", link: "" } as ShareLink;
    expect(fullLink(res, "https://a.test")).toBe("https://a.test/s#t");
    expect(fullLink({ ...res, link: "https://pub.test/s#t" }, "https://a.test")).toBe("https://pub.test/s#t");
  });
});
