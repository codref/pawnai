// "/archive <date>" and "/unarchive" in a chat composer: hide (or show again)
// the chat's messages older than a date. Archived messages stay searchable.

export type ArchiveCommand =
  | { kind: "archive"; before: string; label: string }
  | { kind: "unarchive" }
  | { kind: "usage"; text: string };

export const ARCHIVE_USAGE = "Usage: /archive YYYY-MM-DD (or 30d, 2w): hides messages before that date. /unarchive shows them again.";

/** The command in *text*, or null when the draft is not /archive or /unarchive. */
export function parseArchiveCommand(text: string): ArchiveCommand | null {
  const m = /^\/(archive|unarchive)(?:\s+(.*))?$/i.exec(text.trim());
  if (!m) return null;
  const arg = (m[2] ?? "").trim();
  if (m[1].toLowerCase() === "unarchive") return arg ? { kind: "usage", text: ARCHIVE_USAGE } : { kind: "unarchive" };
  if (/^\d+\s*[dw]$/i.test(arg)) {
    const n = Number.parseInt(arg, 10);
    const unit = /w$/i.test(arg) ? (n === 1 ? "week" : "weeks") : n === 1 ? "day" : "days";
    return { kind: "archive", before: arg.replace(/\s+/g, ""), label: `older than ${n} ${unit}` };
  }
  const d = /^(\d{4})-(\d{2})-(\d{2})$/.exec(arg);
  if (d) {
    // Local midnight of that day, so "before 2026-12-01" means the user's day.
    const local = new Date(Number(d[1]), Number(d[2]) - 1, Number(d[3]));
    if (!Number.isNaN(local.getTime()) && local.getDate() === Number(d[3])) {
      return { kind: "archive", before: local.toISOString(), label: `before ${arg}` };
    }
  }
  return { kind: "usage", text: ARCHIVE_USAGE };
}
