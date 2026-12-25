// Inbox helpers: item kinds, scopes, triage verbs and day/session grouping.
import type { InboxItem, ItemAction } from "@/api";

export const OPEN_STATUSES = ["new", "notified", "snoozed"] as const;
/** Planned and done checks live on the Day checklist, not in Open. */
export const CLOSED_STATUSES = ["filed", "task", "dismissed", "planned", "done"] as const;
/** "Not important": out of the inbox and boards, but reversible. */
export const MUTED_STATUSES = ["muted"] as const;
/** Untouched past `expires_at`: not a rejection, Reopen brings it back. */
export const EXPIRED_STATUSES = ["expired"] as const;
export type ItemsScope = "open" | "closed" | "muted" | "expired" | "all";
export type ItemsGroupBy = "day" | "session";
export const PAGE_SIZE = 50;
/** Items shown per source group before the rest folds into Background. */
export const TOP_PER_SOURCE = 2;

const KIND_LABEL: Record<string, string> = {
  decision: "Decision",
  commitment: "Commitment",
  open_question: "Question",
  block: "Block",
  contradiction: "Contradiction",
  proposal: "Research",
  people_update: "People",
  schedule_proposal: "Schedule",
  task_proposal: "Task?",
  pulse: "Pulse",
  pulse_proposal: "Pulse?",
  skill_proposal: "Skill?",
  workflow_action: "Send?",
  workflow_proposal: "Workflow?",
  voice_unknown: "Voice?",
};

/** Kinds that are not filters (manual checks from the Day tab). */
const EXTRA_KIND_LABEL: Record<string, string> = { check: "Check" };

const KIND_COLOR: Record<string, string> = {
  decision: "teal",
  commitment: "indigo",
  open_question: "amber-8",
  block: "red-6",
  contradiction: "deep-orange",
  proposal: "purple",
  people_update: "cyan-8",
  schedule_proposal: "blue-grey",
  task_proposal: "green-8",
  pulse: "pink-7",
  pulse_proposal: "pink-4",
  skill_proposal: "deep-purple-4",
  workflow_action: "orange-8",
  workflow_proposal: "brown-5",
  voice_unknown: "cyan-6",
};

export const ITEM_KINDS = Object.keys(KIND_LABEL);

export function kindLabel(kind: string): string {
  return KIND_LABEL[kind] || EXTRA_KIND_LABEL[kind] || kind || "Item";
}

/** Theme token for an item kind (categorical; follows the skin). */
const KIND_TONE: Record<string, string> = {
  decision: "var(--pawn-spk-2)",
  commitment: "var(--pawn-spk-0)",
  open_question: "var(--pawn-spk-3)",
  block: "var(--pawn-danger)",
  contradiction: "var(--pawn-spk-1)",
  proposal: "var(--pawn-spk-4)",
  people_update: "var(--pawn-spk-5)",
  schedule_proposal: "var(--pawn-muted)",
  task_proposal: "var(--pawn-spk-0)",
};

export function kindTone(kind: string): string {
  return KIND_TONE[kind] || "var(--pawn-muted)";
}

export function kindColor(kind: string): string {
  return KIND_COLOR[kind] || "grey-7";
}

export function statusesForScope(scope: ItemsScope): string | undefined {
  if (scope === "open") return OPEN_STATUSES.join(",");
  if (scope === "closed") return CLOSED_STATUSES.join(",");
  if (scope === "muted") return MUTED_STATUSES.join(",");
  if (scope === "expired") return EXPIRED_STATUSES.join(",");
  return "all";
}

/** Whether an item with *status* belongs in the list for *scope*. */
export function inScope(scope: ItemsScope, status: string): boolean {
  if (scope === "all") return true;
  const list: readonly string[] =
    scope === "open"
      ? OPEN_STATUSES
      : scope === "closed"
        ? CLOSED_STATUSES
        : scope === "expired"
          ? EXPIRED_STATUSES
          : MUTED_STATUSES;
  return list.includes(status);
}

export function isMuted(item: InboxItem): boolean {
  return item.status === "muted";
}

export function isOpen(item: InboxItem): boolean {
  return (OPEN_STATUSES as readonly string[]).includes(item.status);
}

export function isCheck(item: InboxItem): boolean {
  return item.status === "planned" || item.status === "done";
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

export function isoDay(d: Date): string {
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

/** Local `YYYY-MM-DD` *offset* days from *now*. */
export function dayFromNow(offset: number, now = new Date()): string {
  const d = new Date(now);
  d.setDate(d.getDate() + offset);
  return isoDay(d);
}

/** The next Monday–Friday after *now* (what a plain Check picks). */
export function nextWorkingDay(now = new Date()): string {
  const d = new Date(now);
  do d.setDate(d.getDate() + 1);
  while (d.getDay() === 0 || d.getDay() === 6);
  return isoDay(d);
}

/** Next Monday after *now*. */
export function nextMonday(now = new Date()): string {
  const d = new Date(now);
  do d.setDate(d.getDate() + 1);
  while (d.getDay() !== 1);
  return isoDay(d);
}

/** Proposals are approved or rejected; everything else is triaged. */
export function isProposal(item: InboxItem): boolean {
  return [
    "proposal",
    "people_update",
    "schedule_proposal",
    "task_proposal",
    "pulse_proposal",
    "skill_proposal",
    "workflow_action",
    "workflow_proposal",
    "voice_unknown",
  ].includes(item.kind);
}

export interface Verb {
  action: ItemAction;
  label: string;
  icon: string;
  danger?: boolean;
}

export function verbsFor(item: InboxItem): Verb[] {
  if (item.kind === "voice_unknown") {
    return [
      { action: "approve", label: "Name it", icon: "record_voice_over" },
      { action: "reject", label: "Don't ask again", icon: "block" },
      { action: "delete", label: "Delete", icon: "delete", danger: true },
    ];
  }
  if (isProposal(item)) {
    return [
      { action: "approve", label: "Approve", icon: "check" },
      { action: "reject", label: "Reject", icon: "block" },
      { action: "delete", label: "Delete", icon: "delete", danger: true },
    ];
  }
  return [
    { action: "check", label: "Check", icon: "event_available" },
    { action: "file", label: "Keep", icon: "inventory_2" },
    { action: "task", label: "Task", icon: "task_alt" },
    { action: "later", label: "Later", icon: "snooze" },
    { action: "mute", label: "Mute", icon: "volume_off" },
    { action: "ignore", label: "Ignore", icon: "visibility_off" },
    { action: "delete", label: "Delete", icon: "delete", danger: true },
  ];
}

const KIND_WEIGHT: Record<string, number> = {
  decision: 3,
  commitment: 3,
  block: 3,
  contradiction: 2,
  proposal: 2,
  people_update: 2,
  schedule_proposal: 2,
  task_proposal: 2,
  skill_proposal: 2,
  workflow_action: 3,
  workflow_proposal: 2,
  voice_unknown: 2,
  open_question: 1,
};

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/**
 * How much an item deserves attention, higher first: interrupts, then the
 * learned importance (Keep/Check versus Mute) and the ranker score when there
 * are, then kind, recurrence and quote match.
 */
export function importance(item: InboxItem): number {
  const learned = num(item.payload?.importance_score);
  const rank = num(item.payload?.rank_score);
  const quote = num(item.payload?.quote_score) ?? 0;
  return (
    (item.interrupt ? 100 : 0) +
    (learned !== null ? learned * 20 : 0) +
    (rank !== null ? rank * 10 : 0) +
    (KIND_WEIGHT[item.kind] ?? 1) +
    Math.min(item.recurrence || 0, 3) * 0.5 +
    quote * 0.1
  );
}

/** Split one group's rows into the top *n* by importance and the background. */
export function splitTop<T extends InboxItem>(rows: T[], n = TOP_PER_SOURCE): { top: T[]; background: T[] } {
  const order = rows
    .map((row, i) => ({ row, i, score: importance(row) }))
    .sort((a, b) => b.score - a.score || a.i - b.i)
    .map((x) => x.row);
  return { top: order.slice(0, n), background: order.slice(n) };
}

function localDay(iso: string | null | undefined): string {
  if (!iso) return "unknown";
  const t = Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + "Z");
  if (Number.isNaN(t)) return iso.slice(0, 10) || "unknown";
  const d = new Date(t);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function dayLabel(key: string, now = new Date()): string {
  if (key === "unknown") return "Unknown date";
  const today = localDay(now.toISOString());
  const y = new Date(now);
  y.setDate(y.getDate() - 1);
  if (key === today) return "Today";
  if (key === localDay(y.toISOString())) return "Yesterday";
  const [yy, mm, dd] = key.split("-").map(Number);
  return new Date(yy, mm - 1, dd).toLocaleDateString(undefined, {
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

export interface Group<T> {
  key: string;
  label: string;
  rows: T[];
}

/** Newest day first; rows keep their order inside a day. */
export function groupByDay<T>(rows: T[], dateOf: (row: T) => string | null | undefined): Group<T>[] {
  const map = new Map<string, T[]>();
  for (const row of rows) {
    const key = localDay(dateOf(row));
    const list = map.get(key) ?? [];
    list.push(row);
    map.set(key, list);
  }
  return Array.from(map.entries())
    .sort((a, b) => b[0].localeCompare(a[0]))
    .map(([key, list]) => ({ key, label: dayLabel(key), rows: list }));
}

export function groupBySource(items: InboxItem[]): Group<InboxItem>[] {
  const map = new Map<string, InboxItem[]>();
  for (const it of items) {
    const key = `${it.source_kind}:${it.source_ref}`;
    const list = map.get(key) ?? [];
    list.push(it);
    map.set(key, list);
  }
  return Array.from(map.entries()).map(([key, rows]) => ({
    key,
    label: sourceLabel(rows[0]),
    rows,
  }));
}

export function sourceLabel(item: InboxItem): string {
  if (item.source_title) return item.source_title;
  // A schedule proposal's source_ref is a bare uuid; the card text already says what it is.
  if (item.source_kind === "schedule") return "Schedule proposals";
  const kind = item.source_kind === "session" ? "Session" : item.source_kind || "Source";
  return item.source_ref ? `${kind} · ${item.source_ref}` : kind;
}

/** Vault keys whose writes should refresh the Inbox. */
/** An item note under `{agent_root}/Items/` (a mirror of the item row). */
export function isItemNoteKey(key: string): boolean {
  return key.includes("/Items/") || key.endsWith("/Items/");
}

/**
 * The status a triage action will surely leave the item in, or null when it
 * depends on the server (approve/reject, task, unmute of a non-muted item).
 * Used to drop a row before the response arrives.
 */
export function predictedStatus(item: InboxItem, action: ItemAction): string | null {
  switch (action) {
    case "file":
      return "filed";
    case "check":
    case "todo":
    case "remind":
      return "planned";
    case "track":
      return "filed";
    case "done":
      return "done";
    case "later":
      return "snoozed";
    case "ignore":
    case "delete":
      return "dismissed";
    case "mute":
      return "muted";
    case "unmute":
      return item.status === "muted" ? "new" : null;
    case "reopen":
      return item.status === "expired" ? "new" : null;
    default:
      return null;
  }
}

/** How many times a topic came back after expiring or being muted (1 = new). */
export function mentionsOf(item: InboxItem): number {
  const n = Number(item.payload?.mentions ?? 1);
  return Number.isFinite(n) && n > 1 ? n : 1;
}

/** "expires today" / "expires in 2d" for open items, or null. */
export function expiryLabel(item: InboxItem, now: Date = new Date()): string | null {
  if (!item.expires_at || !(OPEN_STATUSES as readonly string[]).includes(item.status)) return null;
  const raw = item.expires_at.endsWith("Z") || /[+-]\d\d:\d\d$/.test(item.expires_at) ? item.expires_at : `${item.expires_at}Z`;
  const ms = new Date(raw).getTime() - now.getTime();
  if (!Number.isFinite(ms)) return null;
  const days = Math.floor(ms / 86_400_000);
  if (days <= 0) return "expires today";
  return `expires in ${days}d`;
}

export function touchesInbox(key: string): boolean {
  return (
    key.startsWith("Ideas/") ||
    key.includes("/Items/") ||
    key.endsWith("/Items/") ||
    key.includes("/Captures/Inbox/") ||
    key === "Goals.md"
  );
}

/** The web page a check came from (browser companion Task: `payload.source`). */
export interface WebSource {
  url: string;
  title: string;
  quote: string;
  host: string;
}

export function webSourceOf(item: Pick<InboxItem, "payload">): WebSource | null {
  const raw = item.payload?.source;
  if (!raw || typeof raw !== "object") return null;
  const src = raw as Record<string, unknown>;
  const url = typeof src.url === "string" ? src.url.trim() : "";
  if (!/^https?:\/\//i.test(url)) return null;
  let host = "";
  try {
    host = new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return null;
  }
  const title = typeof src.title === "string" ? src.title.trim() : "";
  const quote = typeof src.quote === "string" ? src.quote.trim() : "";
  return { url, title, quote, host };
}
