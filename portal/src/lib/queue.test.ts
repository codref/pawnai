import { describe, expect, it } from "vitest";
import type { LibraryItem, PlayerEntry } from "@/api/types";
import { browserName, nextKey, startAt, trackTime } from "./queue";
import { groupTracks } from "./listen";
import { coverArt } from "./coverArt";

const entry = (key: string, over: Partial<PlayerEntry> = {}): PlayerEntry => ({
  key, item_id: key, title: key, artist: "", album: "", collection: "", kind: "audio", podcast: false,
  chapters: [], seconds: 200, audio: true, narration_status: "done", resume_s: 0, cover_url: "", ...over,
});

describe("queue order", () => {
  const list = [entry("a"), entry("b", { audio: false }), entry("c")];
  it("skips entries without audio and stops at the end", () => {
    expect(nextKey(list, "a", "off")).toBe("c");
    expect(nextKey(list, "c", "off")).toBe("");
    expect(nextKey(list, "c", "all")).toBe("a");
  });
  it("repeats one only when the track ends by itself", () => {
    expect(nextKey(list, "a", "one")).toBe("a");
    expect(nextKey(list, "a", "one", false)).toBe("c");
  });
});

describe("start position", () => {
  it("music starts at the top unless the queue says where it was", () => {
    expect(startAt(entry("a", { resume_s: 40 }), 0)).toBe(0);
    expect(startAt(entry("a", { resume_s: 40 }), 12)).toBe(12);
  });
  it("podcasts and narrations resume, but not at the very end", () => {
    expect(startAt(entry("a", { podcast: true, resume_s: 40 }), 0)).toBe(40);
    expect(startAt(entry("a", { kind: "article", resume_s: 198 }), 0)).toBe(0);
  });
});

describe("formatting", () => {
  it("shows hours only when there are any", () => {
    expect(trackTime(243)).toBe("4:03");
    expect(trackTime(3729)).toBe("1:02:09");
  });
  it("names the browser for the other devices", () => {
    expect(browserName("Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0")).toBe("Firefox · Linux");
  });
});

describe("listening view grouping", () => {
  const item = (id: string, over: Partial<LibraryItem>): LibraryItem =>
    ({ id, title: id, artist: "", author: "", album: "", collection: "", position: 0, audio_seconds: 10, ...over }) as LibraryItem;
  it("keeps same-named albums of two artists apart, in track order", () => {
    const groups = groupTracks(
      [item("b", { album: "One", artist: "X", track: 2 }), item("a", { album: "One", artist: "X", track: 1 }), item("c", { album: "One", artist: "Y" }), item("d", {})],
      "albums",
    );
    expect(groups.map((g) => [g.name, g.sub, g.tracks.map((t) => t.id).join("")])).toEqual([
      ["One", "X", "ab"],
      ["One", "Y", "c"],
      ["Loose tracks", "", "d"],
    ]);
  });
  it("draws the same missing cover every time", () => {
    expect(coverArt("Chrome Rain|Neon")).toEqual(coverArt("chrome rain|neon"));
    expect(coverArt("x").a).not.toBe(coverArt("x").b);
  });
});
