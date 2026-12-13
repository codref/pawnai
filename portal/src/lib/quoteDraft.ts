// The composer's starting text for a page side chat (origin kind `web`, e.g.
// the browser companion's Ask): the passage as a Markdown blockquote. The
// server drops the origin quote from the first turn when the message
// already carries it, so it is not sent twice.
import type { ChatOrigin } from "@/api";

export function webQuoteDraft(origin: ChatOrigin | null | undefined): string {
  if (origin?.kind !== "web" || origin.promoted) return "";
  const quote = (origin.quote ?? "").trim();
  if (!quote) return "";
  return `${quote
    .split("\n")
    .map((l) => `> ${l}`.trimEnd())
    .join("\n")}\n\n`;
}
