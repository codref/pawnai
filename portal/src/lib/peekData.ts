// What the sidebar hover card (lib/peek.ts) says about a chat, board or file.
import type { Board, Chat, FolderNode } from "@/api";
import type { PeekData, PeekFact } from "@/lib/peek";
import { fullTime, relativeTime } from "@/lib/time";
import { isBook } from "@/lib/bookRef";

function when(label: string, iso: string | null | undefined, icon: string): PeekFact | null {
  const rel = relativeTime(iso);
  if (!rel) return null;
  return { icon, label, value: rel === "now" ? "just now" : `${rel} ago`, title: fullTime(iso) };
}

function compact(list: (PeekFact | null | false | "" | undefined)[]): PeekFact[] {
  return list.filter((f): f is PeekFact => Boolean(f));
}

export function folderPath(folders: FolderNode[], id: string | null): string | null {
  if (!id) return null;
  const walk = (list: FolderNode[], trail: string[]): string | null => {
    for (const f of list) {
      const here = [...trail, f.name];
      if (f.id === id) return here.join(" / ");
      const hit = walk(f.children, here);
      if (hit) return hit;
    }
    return null;
  };
  return walk(folders, []);
}

const ORIGIN_LABEL: Record<string, string> = {
  file: "side chat · file",
  message: "side chat · message",
  annotation: "side chat · note",
  web: "side chat · web page",
  clip: "side chat · clip",
  session: "side chat · session",
  board: "board chat",
  item_task: "task chat",
  voice: "voice chat",
  drops: "side chat · drops",
};

function basename(ref: string): string {
  const parts = ref.split("/").filter(Boolean);
  return parts[parts.length - 1] ?? ref;
}

export function chatPeek(
  chat: Chat,
  opts: { side: boolean; sideCount: number; folders: FolderNode[]; parentTitle?: string | null; icon?: string; iconStyle?: Record<string, string> | null },
): PeekData {
  const origin = chat.origin && !chat.origin.promoted ? chat.origin : null;
  const kind = (origin && ORIGIN_LABEL[origin.kind]) || (opts.side ? "side chat" : "chat");
  const from =
    opts.parentTitle ??
    (origin?.kind === "file" || origin?.kind === "web" ? (isBook(origin.ref) ? origin.title || "book on the e-reader" : basename(origin.ref)) : null);
  return {
    kind,
    title: chat.title || "Untitled chat",
    icon: opts.icon,
    iconStyle: opts.iconStyle,
    sub: chat.archived ? "Archive" : folderPath(opts.folders, chat.folder_id) ?? "Unfiled",
    quote: origin?.quote,
    tags: chat.tags,
    tagsAuto: chat.tags_auto && chat.tags.length > 0,
    facts: compact([
      from ? { icon: "call_split", label: "From", value: from } : null,
      chat.message_count !== undefined && {
        icon: "forum",
        label: "Messages",
        value: String(chat.message_count),
      },
      opts.sideCount > 0 && { icon: "subdirectory_arrow_right", label: "Side chats", value: String(opts.sideCount) },
      when("Last message", chat.last_message_at, "schedule"),
      when("Created", chat.created_at, "add_circle_outline"),
      chat.pinned && { icon: "push_pin", label: "Pinned", value: "yes", hot: true },
      chat.title_auto && { icon: "auto_awesome", label: "Title", value: "named by Pawn" },
    ]),
  };
}

const BOARD_KIND: Record<string, string> = {
  manual: "board",
  lens: "lens board",
  question: "question board",
  items: "items board",
};

export function boardPeek(
  board: Board,
  opts: { folders: FolderNode[]; icon?: string; iconStyle?: Record<string, string> | null },
): PeekData {
  const unseen = board.updated_at && (!board.seen_at || board.seen_at < board.updated_at);
  return {
    kind: BOARD_KIND[board.kind] ?? "board",
    title: board.title,
    icon: opts.icon,
    iconStyle: opts.iconStyle,
    sub: board.kind === "items" ? "Built in" : folderPath(opts.folders, board.folder_id) ?? "Unfiled",
    quote: board.spec?.q || undefined,
    tags: board.tags,
    facts: compact([
      board.kind === "question" && { icon: "bedtime", label: "Worked", value: "overnight" },
      board.pins.length > 0 && { icon: "push_pin", label: "Pinned cards", value: String(board.pins.length) },
      board.notes.length > 0 && { icon: "sticky_note_2", label: "Notes", value: String(board.notes.length) },
      board.hidden.length > 0 && { icon: "visibility_off", label: "Hidden", value: String(board.hidden.length) },
      board.chat_id && { icon: "forum", label: "Board chat", value: "yes" },
      when("Updated", board.updated_at, "schedule"),
      when("Created", board.created_at, "add_circle_outline"),
      unseen && board.seen_at && { icon: "fiber_new", label: "Changes", value: "since your last look", hot: true },
      board.pinned && { icon: "push_pin", label: "Pinned", value: "yes", hot: true },
    ]),
  };
}

export function formatBytes(n: number | null | undefined): string | null {
  if (n === null || n === undefined) return null;
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`;
}

export function filePeek(
  file: { path: string; label: string; modified?: string | null; size?: number | null; tags?: string[] },
  opts: { unseen: boolean; icon?: string; iconStyle?: Record<string, string> | null },
): PeekData {
  const dot = file.label.lastIndexOf(".");
  const ext = dot > 0 ? file.label.slice(dot + 1).toLowerCase() : "";
  const dir = file.path.includes("/") ? file.path.slice(0, file.path.lastIndexOf("/")) : "";
  const size = formatBytes(file.size);
  return {
    kind: ext === "md" ? "note" : ext ? `${ext} file` : "file",
    title: file.label,
    icon: opts.icon,
    iconStyle: opts.iconStyle,
    sub: dir ? `${dir}/` : "vault root",
    tags: file.tags,
    facts: compact([
      size && { icon: "data_usage", label: "Size", value: size },
      when("Modified", file.modified, "schedule"),
      opts.unseen && { icon: "fiber_new", label: "Status", value: "changed since you looked", hot: true },
    ]),
  };
}
