// What the chat sidebar lists side by side in its folders: chats, boards and,
// later, other types. The "New" menu and the type filter both read this list.
import type { Board, Chat, ChatSort } from "@/api";
import { ICONS } from "@/lib/icons";

export type SidebarKind = "chat" | "board";

export interface SidebarType {
  kind: SidebarKind;
  label: string;
  icon: string;
}

export const SIDEBAR_TYPES: SidebarType[] = [
  { kind: "chat", label: "Chat", icon: ICONS.chat },
  { kind: "board", label: "Board", icon: "dashboard" },
];

/** True when `kind` passes the type filter (an empty filter shows everything). */
export function kindShown(filter: readonly SidebarKind[], kind: SidebarKind): boolean {
  return !filter.length || filter.includes(kind);
}

export type SidebarItem = { kind: "chat"; chat: Chat } | { kind: "board"; board: Board };

function title(it: SidebarItem): string {
  return ((it.kind === "chat" ? it.chat.title : it.board.title) || "").toLowerCase();
}
function tags(it: SidebarItem): string[] {
  return it.kind === "chat" ? it.chat.tags : it.board.tags;
}
function stamp(it: SidebarItem, sort: ChatSort): number {
  const raw =
    it.kind === "chat"
      ? sort === "created"
        ? it.chat.created_at
        : (it.chat.last_message_at ?? it.chat.updated_at ?? it.chat.created_at)
      : sort === "created"
        ? it.board.created_at
        : (it.board.updated_at ?? it.board.created_at);
  const t = raw ? Date.parse(raw) : NaN;
  return Number.isNaN(t) ? 0 : t;
}

/**
 * Chats and boards in one list, ordered like the server orders chats
 * (portal_api.sort_chats): by last activity, creation, name, or first tag
 * (untagged last, by name).
 */
export function mergeItems(
  boards: Board[],
  chats: Chat[],
  sort: { sort: ChatSort; order: "asc" | "desc" },
): SidebarItem[] {
  const items: SidebarItem[] = [
    ...boards.map((board) => ({ kind: "board" as const, board })),
    ...chats.map((chat) => ({ kind: "chat" as const, chat })),
  ];
  const dir = sort.order === "desc" ? -1 : 1;
  const byName = (a: SidebarItem, b: SidebarItem) => title(a).localeCompare(title(b));
  if (sort.sort === "name") return items.sort((a, b) => dir * byName(a, b));
  if (sort.sort === "tag") {
    const first = (it: SidebarItem) => [...tags(it)].sort()[0]?.toLowerCase() ?? "";
    const tagged = items.filter((it) => tags(it).length);
    const untagged = items.filter((it) => !tags(it).length);
    tagged.sort((a, b) => dir * (first(a).localeCompare(first(b)) || byName(a, b)));
    untagged.sort(byName);
    return [...tagged, ...untagged];
  }
  // Stable sort keeps the server's chat order on ties.
  return items.sort((a, b) => dir * (stamp(a, sort.sort) - stamp(b, sort.sort)));
}
