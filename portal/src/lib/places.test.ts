import { describe, expect, it } from "vitest";
import { parseBlock, splitBlocks } from "./markdown";
import { bounds, formatDuration, heatOpacity, pins, totalsLine } from "./places";
import type { PlacesView } from "@/api";

const view: PlacesView = {
  device: "d1",
  from: null,
  to: null,
  tiles: { url: "u", attribution: "a" },
  marks: [{ lat: 45, lon: 7, kind: "parking", label: "Parking", address: "Via Roma 1", auto: true, accuracy_m: 5, ts: "2026-12-01T10:00:00Z" }],
  path: [],
  heat: [],
  heat_cell_m: 150,
  totals: { windows: 4, distance_m: 3400, steps: 4800, still_s: 0, walking_s: 5400, vehicle_s: 30 },
};

describe("map blocks", () => {
  it("parses the server's map block", () => {
    const text =
      'Here:\n```pawn-block\n{"type":"map","title":"Car","device":"d1","points":[{"lat":45.07549,"lon":7.67823,"label":"Parking","kind":"parking"}]}\n```\n';
    const segs = splitBlocks(text);
    expect(segs.map((s) => s.kind)).toEqual(["md", "block"]);
    const spec = segs[1].kind === "block" ? segs[1].spec : null;
    expect(spec).toEqual({
      type: "map",
      title: "Car",
      device: "d1",
      points: [{ lat: 45.07549, lon: 7.67823, label: "Parking", kind: "parking" }],
    });
  });

  it("keeps a trace only with a device, drops bad points", () => {
    expect(parseBlock('{"type":"map","trace":{"from":"2026-12-01T00:00:00Z"}}')).toBeNull();
    expect(parseBlock('{"type":"map","device":"d","trace":{"from":"2026-12-01T00:00:00Z","to":null}}')).toEqual({
      type: "map",
      device: "d",
      points: [],
      trace: { from: "2026-12-01T00:00:00Z", to: null },
    });
    expect(parseBlock('{"type":"map","points":[{"lat":"x","lon":1},{"lat":95,"lon":1}]}')).toBeNull();
  });

  it("computes bounds, heat and totals", () => {
    expect(bounds([])).toBeNull();
    expect(bounds([[45, 7], [44, 8], [46, 6.5]])).toEqual([[44, 6.5], [46, 8]]);
    expect(heatOpacity(0, 10)).toBe(0);
    expect(heatOpacity(10, 10)).toBeCloseTo(0.62);
    expect(formatDuration(5400)).toBe("1 h 30 min");
    expect(totalsLine(view.totals)).toBe("3.4 km · 4800 steps · walking 1 h 30 min");
    expect(totalsLine({ ...view.totals, windows: 0 })).toBe("");
  });

  it("prefers the block's points over the server's marks", () => {
    expect(pins([{ lat: 1, lon: 2, kind: "parking" }], view)).toEqual([
      { lat: 1, lon: 2, label: "Parking", kind: "parking", detail: "" },
    ]);
    const fromView = pins([], view);
    expect(fromView).toHaveLength(1);
    expect(fromView[0].detail).toContain("Via Roma 1 · detected");
  });
});
