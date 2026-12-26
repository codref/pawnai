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

// ── reminders ───────────────────────────────────────────────────────────────

export type DueTone = "soon" | "later" | "overdue" | "fired" | "done" | "failed";

/** Short due badge for a reminder drop: "in 20 min", "in 3 h", "tomorrow 09:00",
 * "overdue 5 min", "fired 14:02", "done". Empty for plain notes. */
export function dueLabel(d: Drop, now: Date = new Date()): { text: string; tone: DueTone } | null {
  if (!d.remind_at) return null;
  const state = d.remind_state ?? "pending";
  const at = new Date(d.remind_at);
  if (Number.isNaN(at.getTime())) return null;
  const clock = (x: Date) => x.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
  if (state === "done") return { text: "done", tone: "done" };
  if (state === "failed") return { text: "not delivered", tone: "failed" };
  if (state === "fired") return { text: `fired ${clock(d.fired_at ? new Date(d.fired_at) : at)}`, tone: "fired" };
  const mins = Math.round((at.getTime() - now.getTime()) / 60_000);
  if (mins < 0) return { text: `overdue ${spanLabel(-mins)}`, tone: "overdue" };
  if (mins < 60) return { text: `in ${Math.max(1, mins)} min`, tone: "soon" };
  const sameDay = at.toDateString() === now.toDateString();
  if (sameDay && mins < 6 * 60) return { text: `in ${Math.round(mins / 60)} h · ${clock(at)}`, tone: "later" };
  if (sameDay) return { text: `today ${clock(at)}`, tone: "later" };
  const tomorrow = new Date(now);
  tomorrow.setDate(now.getDate() + 1);
  if (at.toDateString() === tomorrow.toDateString()) return { text: `tomorrow ${clock(at)}`, tone: "later" };
  const day = at.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
  return { text: `${day} ${clock(at)}`, tone: "later" };
}

function spanLabel(mins: number): string {
  if (mins < 60) return `${mins} min`;
  if (mins < 48 * 60) return `${Math.round(mins / 60)} h`;
  return `${Math.round(mins / 1440)} d`;
}

export interface RemindPreset {
  label: string;
  /** Local ISO without offset (`YYYY-MM-DDTHH:MM`); the server reads it as local time. */
  at: string;
}

/** Local `YYYY-MM-DDTHH:MM` for a Date (what `<input type="datetime-local">` uses). */
export function localInput(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
}

/** Quick picks for "remind me": in 1 h, this evening (if still ahead), tomorrow 9:00, Monday 9:00. */
export function remindPresets(now: Date = new Date()): RemindPreset[] {
  const out: RemindPreset[] = [];
  const hour = new Date(now.getTime() + 3600_000);
  hour.setSeconds(0, 0);
  out.push({ label: "In 1 hour", at: localInput(hour) });
  const evening = new Date(now);
  evening.setHours(19, 0, 0, 0);
  if (evening.getTime() - now.getTime() > 30 * 60_000) out.push({ label: "This evening 19:00", at: localInput(evening) });
  const tomorrow = new Date(now);
  tomorrow.setDate(now.getDate() + 1);
  tomorrow.setHours(9, 0, 0, 0);
  out.push({ label: "Tomorrow 9:00", at: localInput(tomorrow) });
  const monday = new Date(now);
  monday.setDate(now.getDate() + (((8 - now.getDay()) % 7) || 7));
  monday.setHours(9, 0, 0, 0);
  if (monday.toDateString() !== tomorrow.toDateString()) out.push({ label: "Monday 9:00", at: localInput(monday) });
  return out;
}

/** `Drop`s whose text or reminder matches the Notes / Reminders filter. */
export function matchesKind(d: Drop, kind: "all" | "notes" | "reminders"): boolean {
  if (kind === "all") return true;
  return kind === "reminders" ? Boolean(d.remind_at) : !d.remind_at;
}
