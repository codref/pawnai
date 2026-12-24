import { describe, expect, it } from "vitest";
import {
  ageLabel,
  clickSelect,
  clock,
  ledOf,
  moveFocus,
  narrationFailure,
  parseQuery,
  positionBetween,
  withToken,
  withoutToken,
} from "./library";

describe("command bar", () => {
  it("parses key tokens and free words", () => {
    const t = parseQuery('tag:pqc site:"schneier.com" status:unread quantum foo:bar');
    expect(t.map((x) => [x.key, x.value])).toEqual([
      ["tag", "pqc"],
      ["site", "schneier.com"],
      ["status", "unread"],
      ["", "quantum"],
      ["", "foo:bar"],
    ]);
  });

  it("adds tags, replaces other keys, removes by raw token", () => {
    let q = withToken("", "tag", "pqc");
    q = withToken(q, "tag", "nsa");
    q = withToken(q, "tag", "pqc");
    q = withToken(q, "status", "unread");
    q = withToken(q, "status", "read");
    expect(q).toBe("tag:pqc tag:nsa status:read");
    expect(withToken("", "col", "Deep reads")).toBe('col:"Deep reads"');
    expect(withoutToken(q, "tag:nsa")).toBe("tag:pqc status:read");
  });
});

describe("selection", () => {
  const ids = ["a", "b", "c", "d", "e"];

  it("plain click selects one, ctrl toggles, shift extends", () => {
    let s = clickSelect(ids, new Set(), -1, 1, {});
    expect([...s.selected]).toEqual(["b"]);
    s = clickSelect(ids, s.selected, s.anchor, 3, { shift: true });
    expect([...s.selected]).toEqual(["b", "c", "d"]);
    s = clickSelect(ids, s.selected, s.anchor, 2, { toggle: true });
    expect([...s.selected].sort()).toEqual(["b", "d"]);
    s = clickSelect(ids, s.selected, s.anchor, 4, { shift: true, toggle: true });
    expect([...s.selected].sort()).toEqual(["b", "c", "d", "e"]);
    expect(clickSelect(ids, s.selected, 0, 99, {}).selected.size).toBe(4);
  });

  it("moves focus within bounds", () => {
    expect(moveFocus(ids, "", 1)).toBe("a");
    expect(moveFocus(ids, "", -1)).toBe("e");
    expect(moveFocus(ids, "a", -1)).toBe("a");
    expect(moveFocus(ids, "c", 1)).toBe("d");
    expect(moveFocus([], "x", 1)).toBe("");
  });

  it("finds a position between neighbours", () => {
    expect(positionBetween(null, null)).toBe(1);
    expect(positionBetween(null, 3)).toBe(2);
    expect(positionBetween(3, null)).toBe(4);
    expect(positionBetween(1, 2)).toBe(1.5);
  });
});

describe("formatters", () => {
  const now = Date.parse("2026-12-05T12:00:00Z");

  it("labels ages and clocks", () => {
    expect(ageLabel("2026-12-05T11:30:00Z", now)).toBe("30m");
    expect(ageLabel("2026-12-05T02:00:00", now)).toBe("10h");
    expect(ageLabel("2026-11-20T12:00:00Z", now)).toBe("15d");
    expect(ageLabel(null, now)).toBe("");
    expect(clock(214)).toBe("3:34");
    expect(clock(null)).toBe("0:00");
  });

  it("picks the row LED", () => {
    const base = { status: "unread", check_status: "ok", enrich_status: "done", triaged_at: null };
    expect(ledOf({ ...base, saved_at: "2026-12-05T10:00:00Z" }, now)).toBe("fresh");
    expect(ledOf({ ...base, saved_at: "2026-12-01T10:00:00Z" }, now)).toBe("unread");
    expect(ledOf({ ...base, saved_at: null, check_status: "dead" }, now)).toBe("dead");
    expect(ledOf({ ...base, saved_at: null, enrich_status: "running" }, now)).toBe("busy");
    expect(ledOf({ ...base, saved_at: null, status: "read" }, now)).toBe("read");
  });
});

describe("narrationFailure", () => {
  it("gives the reason of the last listen attempt only", () => {
    expect(narrationFailure(["16:22 [listen] failed: the model wrote no script", "16:30 [enrich] tags"])).toBe(
      "the model wrote no script",
    );
    expect(narrationFailure(["16:22 [listen] failed: x", "16:23 [listen] writing the script"])).toBe("");
    expect(narrationFailure(undefined)).toBe("");
  });
});
