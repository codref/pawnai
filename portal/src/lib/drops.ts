// Grouping and wording for the Drops timeline. A drop nests under a thread
// (`thread_id`) and optionally under another drop (`parent_id`); standalone
// drops chain through `parent_id` only.
import type { Drop, DropProposal, DropSource } from "@/api";

export interface TimelineNode {
  drop: Drop;
  depth: number;
}

export interface TimelineBlock {
  key: string;
  /** The thread this block belongs to, or null for standalone drops. */
  thread: Drop | null;
  at: string;
  nodes: TimelineNode[];
}

function stamp(d: Drop): string {
  return d.captured_at ?? "";
}

function byTime(a: Drop, b: Drop): number {
  return stamp(a).localeCompare(stamp(b)) || a.id.localeCompare(b.id);
}

/** Standalone drops share a block with the standalone root they hang from. */
function blockKey(d: Drop, byId: Map<string, Drop>): string {
  if (d.thread_id) return `t:${d.thread_id}`;
  const seen = new Set<string>([d.id]);
  let cur = d;
  while (cur.parent_id) {
    const up = byId.get(cur.parent_id);
    if (!up || up.thread_id || seen.has(up.id)) break;
    seen.add(up.id);
    cur = up;
  }
  return `d:${cur.id}`;
}

/**
 * Chronological blocks. Inside a block, roots come first in time order and
 * each drop's children follow it, indented. A parent in another block (or a
 * cycle) counts as no parent, so nothing is ever dropped from the view.
 */
export function buildTimeline(drops: Drop[], threads: Drop[]): TimelineBlock[] {
  const byId = new Map(drops.map((d) => [d.id, d]));
  const threadById = new Map(threads.map((t) => [t.id, t]));
  const groups = new Map<string, Drop[]>();
  for (const d of [...drops].sort(byTime)) {
    const key = blockKey(d, byId);
    const list = groups.get(key);
    if (list) list.push(d);
    else groups.set(key, [d]);
  }

  const blocks: TimelineBlock[] = [];
  for (const [key, members] of groups) {
    const ids = new Set(members.map((m) => m.id));
    const children = new Map<string, Drop[]>();
    const roots: Drop[] = [];
    for (const m of members) {
      if (m.parent_id && m.parent_id !== m.id && ids.has(m.parent_id)) {
        const list = children.get(m.parent_id);
        if (list) list.push(m);
        else children.set(m.parent_id, [m]);
      } else roots.push(m);
    }
    const nodes: TimelineNode[] = [];
    const placed = new Set<string>();
    const walk = (d: Drop, depth: number): void => {
      if (placed.has(d.id)) return;
      placed.add(d.id);
      nodes.push({ drop: d, depth });
      for (const c of children.get(d.id) ?? []) walk(c, depth + 1);
    };
    for (const r of roots) walk(r, 0);
    // A parent cycle has no root; place what is left flat.
    for (const m of members) walk(m, 0);
    blocks.push({
      key,
      thread: key.startsWith("t:") ? (threadById.get(key.slice(2)) ?? null) : null,
      at: stamp(members[0]),
      nodes,
    });
  }
  return blocks.sort((a, b) => a.at.localeCompare(b.at));
}

export function sourceLabel(source: DropSource): string {
  return { portal: "portal", voice: "voice", chat: "chat", matrix: "matrix", obsidian: "obsidian" }[source] ?? source;
}

export function sourceIcon(source: DropSource): string {
  return (
    { portal: "edit_note", voice: "mic", chat: "chat_bubble", matrix: "forum", obsidian: "description" }[source] ??
    "edit_note"
  );
}

/** `HH:MM` in the viewer's timezone. */
export function clockLabel(iso: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
}

/** One line the user can accept or reject: what the background model suggests. */
export function proposalText(p: DropProposal | null, threadTitle?: string): string {
  if (!p) return "";
  const title = p.title ? `"${p.title}"` : "";
  if (p.action === "attach") return `Nest under ${threadTitle ? `"${threadTitle}"` : title || "a thread"}`;
  if (p.action === "new_thread") return `Start thread ${title}`.trim();
  return title ? `Keep standalone as ${title}` : "Keep standalone";
}

/** First line, trimmed, for a heading when a drop has no title yet. */
export function headline(d: Drop, max = 80): string {
  if (d.title) return d.title;
  const line = (d.text ?? "").split("\n", 1)[0].trim();
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}
