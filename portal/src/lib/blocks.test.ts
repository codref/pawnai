import { describe, expect, it } from "vitest";
import { bars, filterRows, guessColumns, hostOf, linePoints, sortRows, toNumber, trend, type BlockColumn } from "./blocks";
import { discussDraft, entryLine, feedColumns, feedRows, runValue } from "./pulseDisplay";
import type { PulseDisplay, PulseEntry, PulseRun } from "@/api";

const score: BlockColumn = { field: "score", label: "score", type: "number" };
const title: BlockColumn = { field: "title", label: "title", type: "title", link: "url" };
const rows = [
  { title: "Prelude 9B", score: 589, url: "https://openeurollm.eu/x" },
  { title: "NixOS 26.11", score: "216", url: "https://nixos.org/y" },
  { title: "Cancer", score: 1205, url: "https://www.science.org/z" },
  { title: "No score", url: "https://example.com" },
];

describe("blocks", () => {
  it("parses numbers like the server", () => {
    expect(toNumber("€ 1.299,00")).toBe(1299);
    expect(toNumber("$1,299.99")).toBe(1299.99);
    expect(toNumber("12%")).toBe(12);
    expect(Number.isNaN(toNumber("n/a"))).toBe(true);
  });

  it("sorts numerically and keeps missing values last", () => {
    expect(sortRows(rows, score, true).map((r) => r.title)).toEqual(["Cancer", "Prelude 9B", "NixOS 26.11", "No score"]);
    expect(sortRows(rows, score, false).map((r) => r.title)).toEqual(["NixOS 26.11", "Prelude 9B", "Cancer", "No score"]);
  });

  it("filters by text and by number range", () => {
    expect(filterRows(rows, [title], "nix").map((r) => r.title)).toEqual(["NixOS 26.11"]);
    expect(filterRows(rows, [title, score], "", { score: { min: 500 } }).map((r) => r.title)).toEqual(["Prelude 9B", "Cancer"]);
    expect(filterRows(rows, [title], "", { title: { contains: "PRE" } }).map((r) => r.title)).toEqual(["Prelude 9B"]);
  });

  it("guesses column types", () => {
    const cols = guessColumns(rows);
    expect(cols.find((c) => c.field === "url")?.type).toBe("link");
    expect(cols.find((c) => c.field === "score")?.type).toBe("number");
    expect(hostOf("https://www.science.org/z")).toBe("science.org");
  });

  it("scales charts", () => {
    expect(linePoints([0, 10], 10, 10, 0)).toBe("0.0,10.0 10.0,0.0");
    expect(bars([0, 5, 10], 32, 10, 1).map((b) => b.h)).toEqual([0, 5, 10]);
    expect(trend([1, 3, 2])).toBe("up");
  });
});

const display: PulseDisplay = {
  title: "title",
  link: "url",
  columns: [
    { field: "score", type: "number", chart: "spark" },
    { field: "url", type: "link", label: "site" },
  ],
  sort: { field: "score", desc: true },
  view: "table",
  charts: [{ kind: "line", y: "score.max" }],
};

function entry(data: Record<string, unknown>, history: PulseEntry["history"] = []): PulseEntry {
  return {
    key: String(data.url),
    data,
    first_seen_at: "2026-12-03T10:00:00",
    last_seen_at: null,
    changed_at: null,
    gone_at: null,
    alerted_at: null,
    read: false,
    saved: false,
    fresh: false,
    updated: false,
    history,
  };
}

describe("pulseDisplay", () => {
  it("puts a linked title first, then the spec's columns", () => {
    const cols = feedColumns(display, [entry(rows[0])]);
    expect(cols[0]).toMatchObject({ field: "title", type: "title", link: "url" });
    expect(cols[1]).toMatchObject({ field: "score", spark: true });
    expect(cols.map((c) => c.field)).toContain("_first_seen");
  });

  it("guesses columns without a spec", () => {
    const cols = feedColumns(null, [entry(rows[0])]);
    expect(cols[0]).toMatchObject({ field: "title", type: "title", link: "url" });
  });

  it("collects history per field", () => {
    const [row] = feedRows([entry(rows[0], [{ t: "a", score: 500 }, { t: "b", score: 589 }])]);
    expect(row.__history.score).toEqual([500, 589]);
    expect(row.__key).toBe(rows[0].url);
  });

  it("reads run values", () => {
    const run = { t: "x", count: 11, new: 2, changed: 0, gone: 0, alerted: 0, metrics: { score: { min: 1, max: 9, avg: 5, sum: 20 } } } as PulseRun;
    expect(runValue(run, "count")).toBe(11);
    expect(runValue(run, "score.max")).toBe(9);
  });

  it("writes discuss drafts as quoted markdown links", () => {
    expect(entryLine(entry(rows[0]), display)).toBe("[Prelude 9B](https://openeurollm.eu/x) (score 589)");
    expect(discussDraft("HN", [entry(rows[0])], display)).toContain("> - [Prelude 9B]");
  });
});

import { splitBlocks } from "./markdown";

describe("pawn-block fences", () => {
  it("cuts valid fences out of the markdown", () => {
    const text = 'Here:\n\n```pawn-block\n{"type": "pulse", "pulse": "abc", "status": "unread"}\n```\n\nDone.';
    const segs = splitBlocks(text);
    expect(segs.map((s) => s.kind)).toEqual(["md", "block", "md"]);
    expect(segs[1]).toMatchObject({ kind: "block", spec: { type: "pulse", pulse: "abc" } });
  });

  it("leaves broken or unknown fences as markdown", () => {
    expect(splitBlocks('```pawn-block\n{"type": "pulse"}\n```').map((s) => s.kind)).toEqual(["md"]);
    expect(splitBlocks("```pawn-block\n{nope\n```").map((s) => s.kind)).toEqual(["md"]);
    expect(splitBlocks("plain")).toEqual([{ kind: "md", text: "plain" }]);
  });

  it("accepts tables, charts and stats", () => {
    const t = splitBlocks('```pawn-block\n{"type": "table", "rows": [{"a": 1}]}\n```');
    expect(t[0]).toMatchObject({ kind: "block", spec: { type: "table" } });
    const c = splitBlocks('```pawn-block\n{"type": "chart", "points": [{"x": 1, "y": 2}]}\n```');
    expect(c[0]).toMatchObject({ kind: "block", spec: { type: "chart" } });
  });
});
