// Inbox board (kanban) logic: which action a drop means, the ids a card
// carries, and the local (optimistic) move a drop makes before the server
// answers. Every drop is an existing item action (docs/plans/INBOX_V2.md).
import type { BoardCard, BoardSessionCard, InboxBoard, InboxItem, ItemBulkAction } from "@/api";

/** Where a card can be dropped: a column, a day of the week, or a drop zone. */
export type BoardZone = "today" | "week" | "watch" | "done" | "keep" | "background" | "never";

export interface DropPlan {
  action: ItemBulkAction;
  arg?: string;
  /** Past tense for the receipt ("Checked today"). */
  label: string;
}

export const ZONE_LABEL: Record<BoardZone, string> = {
  today: "Today",
  week: "This week",
  watch: "Watch",
  done: "Done",
  keep: "Keep",
  background: "Not important",
  never: "Never again",
};

/** Keyboard: 1–5 move the focused card to a column (or Keep). */
export const KEY_ZONES: Record<string, BoardZone> = {
  "1": "today",
  "2": "week",
  "3": "watch",
  "4": "done",
  "5": "keep",
};

function parseDay(day: string): Date {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, (m || 1) - 1, d || 1, 12);
}

function iso(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function addDays(day: string, n: number): string {
  const d = parseDay(day);
  d.setDate(d.getDate() + n);
  return iso(d);
}

/** The next Monday–Friday after *day*. */
export function workingDayAfter(day: string): string {
  const d = parseDay(day);
  do d.setDate(d.getDate() + 1);
  while (d.getDay() === 0 || d.getDay() === 6);
  return iso(d);
}

export function dropPlan(zone: BoardZone, ctx: { today: string; day?: string; watchDays: number }): DropPlan {
  switch (zone) {
    case "today":
      return { action: "check", arg: ctx.today, label: "Checking today" };
    case "week": {
      const day = ctx.day ?? workingDayAfter(ctx.today);
      return { action: "check", arg: day, label: `Checking on ${day}` };
    }
    case "watch": {
      const until = addDays(ctx.today, ctx.watchDays);
      return { action: "later", arg: until, label: `Watching until ${until}` };
    }
    case "done":
      return { action: "done", label: "Done" };
    case "keep":
      return { action: "file", label: "Kept" };
    case "background":
      return { action: "mute", label: "Not important" };
    case "never":
      return { action: "ignore", label: "Never again" };
  }
}

export function isSessionCard(card: BoardCard): card is BoardSessionCard {
  return "items" in card;
}

/** The items a drag of this card moves (a session card: all its inbox items). */
export function cardItems(card: BoardCard): InboxItem[] {
  return isSessionCard(card) ? card.items : [card.item];
}

/** Whether a Today count is over the nudge limit. */
export function overLimit(count: number, limit: number): boolean {
  return limit > 0 && count > limit;
}

/** Day header for the week column ("Tue 8"). */
export function weekdayLabel(day: string): string {
  return parseDay(day).toLocaleDateString(undefined, { weekday: "short", day: "numeric" });
}

/**
 * The board after moving *ids* to *zone*, without the server: cards leave
 * wherever they are and appear in the target column with their predicted
 * state. Keep / Not important / Never again just remove them. The next load
 * replaces this with the server's view.
 */
export function moveLocal(board: InboxBoard, ids: string[], zone: BoardZone, plan: DropPlan): InboxBoard {
  const gone = new Set(ids);
  const moved: InboxItem[] = [];
  const take = (rows: InboxItem[]): InboxItem[] =>
    rows.filter((r) => {
      if (!gone.has(r.id)) return true;
      if (!moved.some((m) => m.id === r.id)) moved.push(r);
      return false;
    });

  const incoming: BoardCard[] = [];
  for (const card of board.incoming) {
    if (isSessionCard(card)) {
      const items = take(card.items);
      if (items.length) incoming.push({ ...card, items, counts: { ...card.counts, for_you: items.length } });
    } else if (take([card.item]).length) incoming.push(card);
  }
  const next: InboxBoard = {
    ...board,
    approvals: take(board.approvals),
    incoming,
    today_items: take(board.today_items),
    week: board.week.map((w) => ({ ...w, items: take(w.items) })),
    watch: board.watch
      .map((g) => ({ ...g, items: take(g.items) as typeof g.items }))
      .filter((g) => g.items.length > 0),
    snoozed: take(board.snoozed),
    done: take(board.done),
  };

  const stamp = new Date().toISOString();
  const as = (status: string, extra: Partial<InboxItem> = {}): InboxItem[] =>
    moved.map((m) => ({ ...m, status, updated_at: stamp, ...extra }));
  if (zone === "today") {
    next.today_items = [
      ...next.today_items,
      ...as("planned").map((m) => ({ ...m, payload: { ...m.payload, check_day: board.today }, carried: false })),
    ];
  } else if (zone === "week" && plan.arg) {
    const day = plan.arg;
    const rows = as("planned").map((m) => ({ ...m, payload: { ...m.payload, check_day: day } }));
    next.week = next.week.map((w) => (w.day === day ? { ...w, items: [...w.items, ...rows] } : w));
  } else if (zone === "watch") {
    next.snoozed = [...next.snoozed, ...as("snoozed", { snooze_until: plan.arg ?? null })];
  } else if (zone === "done") {
    next.done = [...as("done"), ...next.done];
  }
  return next;
}

/** Item ids on the board in reading order (what j/k walk through). */
export function boardOrder(board: InboxBoard): string[] {
  return [
    ...board.incoming.flatMap((c) => cardItems(c).map((i) => i.id)),
    ...board.today_items.map((i) => i.id),
    ...board.week.flatMap((w) => w.items.map((i) => i.id)),
    ...board.watch.flatMap((g) => g.items.map((i) => i.id)),
    ...board.snoozed.map((i) => i.id),
  ];
}

/** "3 for you · 12 in ledger · 2 impacts · 1 unknown speaker" */
export function sessionCountsLine(card: BoardSessionCard): string {
  const c = card.counts;
  const parts = [`${card.items.length} for you`];
  if (c.ledger) parts.push(`${c.ledger} in ledger`);
  if (c.impacts) parts.push(`${c.impacts} ${c.impacts === 1 ? "impact" : "impacts"}`);
  if (c.fold) parts.push(`${c.fold} below the fold`);
  if (c.unknown_speakers) parts.push(`${c.unknown_speakers} unknown ${c.unknown_speakers === 1 ? "speaker" : "speakers"}`);
  return parts.join(" · ");
}

/** "Paul: 2 commitments · Q1 planning" */
export function watchGroupLine(kinds: Record<string, number>, threads: string[]): string {
  const names: Record<string, [string, string]> = {
    commitment: ["commitment", "commitments"],
    decision: ["decision", "decisions"],
    open_question: ["question", "questions"],
    block: ["block", "blocks"],
  };
  const parts = Object.entries(kinds)
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => {
      const [one, many] = names[k] ?? [k, k];
      return `${n} ${n === 1 ? one : many}`;
    });
  if (threads.length) parts.push(threads.slice(0, 2).join(", "));
  return parts.join(" · ");
}
