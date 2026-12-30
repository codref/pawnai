import { describe, expect, it } from "vitest";
import { ANCHOR_ROOT_ATTR, anchorRootOf, locate, rangeFromOffsets, resolveAnchor, type TextAnchor } from "./anchoring";
import { anchorFor } from "./targets";

function anchorAt(text: string, start: number, end: number): TextAnchor {
  return {
    exact: text.slice(start, end),
    prefix: text.slice(Math.max(0, start - 32), start),
    suffix: text.slice(end, end + 32),
    start,
    end,
  };
}

describe("locate", () => {
  const text = "The team agreed on a Q4 launch. Ana owns the budget, Davide drafts the plan.";

  it("finds a unique exact quote", () => {
    const a = anchorAt(text, 9, 30);
    expect(locate(text, a)).toEqual({ start: 9, end: 30, how: "exact" });
  });

  it("follows the quote when text is inserted before it", () => {
    const a = anchorAt(text, 32, 51);
    const edited = "Intro paragraph added later.\n" + text;
    const hit = locate(edited, a)!;
    expect(edited.slice(hit.start, hit.end)).toBe("Ana owns the budget");
    expect(hit.how).toBe("exact");
  });

  it("picks the repeated quote whose context matches", () => {
    const t = "alpha budget one. beta budget two. gamma budget three.";
    const second = t.indexOf("budget", 20);
    const a = anchorAt(t, second, second + 6);
    // Even with a misleading hint, context decides.
    const hit = locate(t, { ...a, start: 0, end: 6 })!;
    expect(hit.start).toBe(second);
  });

  it("uses the start hint only to break ties", () => {
    const t = "x budget x budget x budget";
    const third = t.lastIndexOf("budget");
    const hit = locate(t, { exact: "budget", prefix: "", suffix: "", start: third, end: third + 6 })!;
    expect(hit.start).toBe(third);
  });

  it("matches across re-rendered whitespace", () => {
    const a: TextAnchor = { exact: "Q4\nlaunch.  Ana", prefix: "agreed on a ", suffix: " owns", start: 21, end: 36 };
    const hit = locate(text, a)!;
    expect(hit.how).toBe("normalized");
    expect(text.slice(hit.start, hit.end)).toBe("Q4 launch. Ana");
  });

  it("bridges prefix and suffix when the quote itself was edited", () => {
    const a = anchorAt(text, 32, 51); // "Ana owns the budget"
    const edited = text.replace("Ana owns the budget", "Ana now owns the whole budget");
    const hit = locate(edited, a)!;
    expect(hit.how).toBe("context");
    expect(edited.slice(hit.start, hit.end)).toBe("Ana now owns the whole budget");
  });

  it("falls back to the offset hint when context around it still matches", () => {
    const t = "Header line\nOwner: Ana. Status: open.";
    const a: TextAnchor = { exact: "Ana Smith", prefix: "Owner: ", suffix: "!!", start: 19, end: 22 };
    const hit = locate(t, a)!;
    expect(hit.how).toBe("hint");
    expect(t.slice(hit.start, hit.end)).toBe("Ana");
  });

  it("rejects the hint when no context matches (orphaned)", () => {
    const a: TextAnchor = { exact: "the old marketing budget", prefix: "We cut ", suffix: " in half.", start: 5, end: 20 };
    expect(locate(text, a)).toBeNull();
  });

  it("orphans an empty quote", () => {
    expect(locate(text, { exact: "  ", prefix: "", suffix: "", start: 0, end: 2 })).toBeNull();
  });
});

describe("DOM ranges", () => {
  function mount(html: string): HTMLElement {
    document.body.innerHTML = html;
    return document.body.firstElementChild as HTMLElement;
  }

  it("maps offsets across inline elements", () => {
    const root = mount(`<div><p>We agreed on a <strong>Q4 launch</strong>. See <a href="#">Davide</a>.</p></div>`);
    const text = root.textContent ?? "";
    const start = text.indexOf("a Q4");
    const end = text.indexOf("Davide") + "Davide".length;
    expect(rangeFromOffsets(root, start, end)?.toString()).toBe("a Q4 launch. See Davide");
    expect(rangeFromOffsets(root, 0, text.length + 5)).toBeNull();
  });

  it("round-trips a selection through anchorFor → resolveAnchor", () => {
    const root = mount(`<div><h1>Title</h1>\n<p>Alpha <em>beta</em> gamma beta delta.</p></div>`);
    const em = root.querySelector("em")!;
    const sel = document.createRange();
    sel.setStart(em.firstChild!, 1);
    sel.setEnd(root.querySelector("p")!.lastChild!, 6);
    const anchor = anchorFor(root, sel)!;
    expect(anchor.exact).toBe("eta gamma");
    // Re-render: a new paragraph above.
    root.innerHTML = `<h1>Title</h1>\n<p>New intro.</p>\n<p>Alpha <em>beta</em> gamma beta delta.</p>`;
    expect(resolveAnchor(root, anchor)?.range.toString()).toBe("eta gamma");
  });

  it("measures on the anchor root and falls back to the whole target", () => {
    const target = mount(
      `<div><details><summary>2 steps</summary>step one</details><div ${ANCHOR_ROOT_ATTR}>The answer text.</div></div>`,
    );
    const root = anchorRootOf(target);
    expect(root.textContent).toBe("The answer text.");
    const inner = root.firstChild!;
    expect(anchorRootOf(target, inner)).toBe(root);
    expect(anchorRootOf(target, target.querySelector("summary")!.firstChild)).toBe(target);

    // Anchor taken across the root (on the target): still resolves.
    const whole = target.textContent ?? "";
    const s = whole.indexOf("one");
    const across = anchorAt(whole, s, whole.indexOf("answer") + 6);
    expect(resolveAnchor(target, across)?.range.toString()).toBe("oneThe answer");
  });

  it("does not start a range in an empty node before the text", () => {
    const root = document.createElement("div");
    root.append(document.createTextNode(""));
    const page = root.appendChild(document.createElement("div"));
    page.textContent = "Title of the paper";
    const range = rangeFromOffsets(root, 0, 5)!;
    expect(range.toString()).toBe("Title");
    expect(range.startContainer.parentNode).toBe(page);
  });
});
