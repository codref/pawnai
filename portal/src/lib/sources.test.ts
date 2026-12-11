import { describe, expect, it } from "vitest";
import { lengthLabel, saveProgress, stamp } from "./sources";

describe("saveProgress", () => {
  it("shows a download fraction when the size is known", () => {
    const p = saveProgress({
      status: "running",
      payload: { progress: { step: "downloading", done: 67108864, total: 164441264 } },
    });
    expect(p.label).toBe("downloading 64 of 157 MB");
    expect(p.fraction).toBeCloseTo(0.408, 2);
    expect(p.state).toBe("running");
  });

  it("is indeterminate without a size", () => {
    expect(saveProgress({ status: "running", payload: { progress: { step: "downloading", done: 0, total: null } } })).toEqual({
      label: "downloading…",
      fraction: null,
      state: "running",
    });
  });

  it("names the later steps", () => {
    expect(saveProgress({ status: "running", payload: { progress: { step: "extras" } } }).label).toMatch(/transcript/);
    expect(saveProgress({ status: "queued", payload: {} }).label).toBe("queued…");
  });

  it("ends done or failed with the job's reason", () => {
    expect(saveProgress({ status: "done", payload: {} }).state).toBe("done");
    const failed = saveProgress({ status: "blocked", payload: {}, result: "the file is not available (HTTP 404)" });
    expect(failed).toEqual({ label: "the file is not available (HTTP 404)", fraction: null, state: "failed" });
  });
});

describe("time labels", () => {
  it("stamps chapters with hours when needed", () => {
    expect(stamp(146)).toBe("2:26");
    expect(stamp(3617)).toBe("1:00:17");
  });

  it("gives an episode length in hours and minutes", () => {
    expect(lengthLabel(13681)).toBe("3 h 48 min");
    expect(lengthLabel(2520)).toBe("42 min");
    expect(lengthLabel(null)).toBe("");
  });
});
