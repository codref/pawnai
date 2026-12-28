// Flagging bad answers: "/flag [note]" in the composer and the reasons on the button.
import type { FlagReason } from "@/api";

export const FLAG_REASONS: { value: FlagReason; label: string }[] = [
  { value: "broken", label: "Broken output" },
  { value: "wrong", label: "Wrong" },
  { value: "undone", label: "Didn't do it" },
  { value: "tool", label: "Wrong tool" },
  { value: "other", label: "Other" },
];

/** The note of a "/flag" command ("" without one), or null when *text* is something else. */
export function parseFlagCommand(text: string): string | null {
  const m = /^\/flag(?:\s+([\s\S]*))?$/i.exec(text.trim());
  return m ? (m[1] ?? "").trim() : null;
}

const SYSTEM_PREFIX = "sys-";

/** The issue behind a System chat, or null for a normal chat. */
export function systemIssueId(chatId: string): string | null {
  return chatId.startsWith(SYSTEM_PREFIX) ? chatId.slice(SYSTEM_PREFIX.length) : null;
}
