import { describe, expect, it } from "vitest";
import type { Board, Chat } from "@/api";
import { kindShown, mergeItems, type SidebarItem } from "./sidebarTypes";

const chat = (id: string, o: Partial<Chat> = {}): Chat =>
  ({ id, title: id, tags: [], last_message_at: null, created_at: null, updated_at: null, ...o }) as Chat;
const board = (name: string, o: Partial<Board> = {}): Board =>
  ({ name, title: name, tags: [], created_at: null, updated_at: null, ...o }) as Board;
const ids = (items: SidebarItem[]) => items.map((i) => (i.kind === "chat" ? i.chat.id : i.board.name));

describe("mergeItems", () => {
  const c1 = chat("c1", { last_message_at: "2026-12-05T10:00:00Z", created_at: "2026-12-01T00:00:00Z" });
  const c2 = chat("c2", { updated_at: "2026-12-03T10:00:00Z", created_at: "2026-12-03T00:00:00Z", tags: ["b"] });
  const b1 = board("b1", { updated_at: "2026-12-04T10:00:00Z", created_at: "2026-12-02T00:00:00Z", tags: ["a"] });

  it("interleaves boards and chats by last activity", () => {
    expect(ids(mergeItems([b1], [c1, c2], { sort: "updated", order: "desc" }))).toEqual(["c1", "b1", "c2"]);
    expect(ids(mergeItems([b1], [c1, c2], { sort: "updated", order: "asc" }))).toEqual(["c2", "b1", "c1"]);
  });

  it("sorts by creation", () => {
    expect(ids(mergeItems([b1], [c1, c2], { sort: "created", order: "asc" }))).toEqual(["c1", "b1", "c2"]);
  });

  it("sorts by name", () => {
    expect(ids(mergeItems([b1], [c2, c1], { sort: "name", order: "asc" }))).toEqual(["b1", "c1", "c2"]);
  });

  it("sorts by first tag with untagged last", () => {
    expect(ids(mergeItems([b1], [c1, c2], { sort: "tag", order: "asc" }))).toEqual(["b1", "c2", "c1"]);
  });
});

describe("kindShown", () => {
  it("shows everything when the filter is empty", () => {
    expect(kindShown([], "board")).toBe(true);
    expect(kindShown(["chat"], "board")).toBe(false);
    expect(kindShown(["chat", "board"], "board")).toBe(true);
  });
});
