import { describe, expect, it } from "vitest";
import { baseName, leftElement, moveDestination } from "./dnd";

describe("baseName", () => {
  it("returns the last segment", () => {
    expect(baseName("Pawn/Analyses/a.md")).toBe("a.md");
    expect(baseName("a.md")).toBe("a.md");
    expect(baseName("Pawn/Analyses/")).toBe("Analyses");
  });
});

describe("moveDestination", () => {
  it("joins the folder and the file name", () => {
    expect(moveDestination("Pawn/Scratch/note.md", "Pawn/Analyses")).toBe("Pawn/Analyses/note.md");
    expect(moveDestination("Pawn/Scratch/note.md", "Pawn/Analyses/")).toBe("Pawn/Analyses/note.md");
  });

  it("moves to the vault root", () => {
    expect(moveDestination("Pawn/note.md", "")).toBe("note.md");
  });

  it("is null when the file is already there", () => {
    expect(moveDestination("Pawn/Analyses/note.md", "Pawn/Analyses")).toBeNull();
  });
});

describe("leftElement", () => {
  function fakeLeave(target: HTMLElement, related: Node | null): DragEvent {
    return { currentTarget: target, relatedTarget: related } as unknown as DragEvent;
  }

  it("is false when moving into a child", () => {
    const parent = document.createElement("div");
    const child = document.createElement("span");
    parent.appendChild(child);
    expect(leftElement(fakeLeave(parent, child))).toBe(false);
  });

  it("is true when moving outside or out of the window", () => {
    const parent = document.createElement("div");
    expect(leftElement(fakeLeave(parent, document.createElement("div")))).toBe(true);
    expect(leftElement(fakeLeave(parent, null))).toBe(true);
  });
});
