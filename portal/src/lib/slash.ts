// The composer's "/" menu: built-in chat commands and the user's skills
// (GET /v1/portal/slash), filtered by what follows the slash.
import { api, type SlashCommand, type SlashPayload } from "@/api";

const TTL_MS = 60_000;
let cache: { at: number; data: SlashPayload } | null = null;
let pending: Promise<SlashPayload> | null = null;

/** Cached for a minute so typing "/" does not hit the server every time. */
export async function loadSlash(force = false): Promise<SlashPayload> {
  if (!force && cache && Date.now() - cache.at < TTL_MS) return cache.data;
  if (!pending) {
    pending = api()
      .slashCommands()
      .then((data) => {
        cache = { at: Date.now(), data };
        return data;
      })
      .finally(() => {
        pending = null;
      });
  }
  return pending;
}

export function invalidateSlash(): void {
  cache = null;
}

/** The word being typed when the draft is a lone "/word" (no space yet), else null. */
export function slashQuery(draft: string): string | null {
  const m = /^\/([\w-]*)$/.exec(draft);
  return m ? m[1].toLowerCase() : null;
}

export interface SlashOption extends SlashCommand {
  kind: "skill" | "builtin";
}

/** Skills first, then built-ins; prefix matches before substring matches. */
export function filterSlash(data: SlashPayload | null, query: string, limit = 8): SlashOption[] {
  if (!data) return [];
  const all: SlashOption[] = [
    ...data.skills.map((s) => ({ ...s, kind: "skill" as const })),
    ...data.builtin.map((s) => ({ ...s, kind: "builtin" as const })),
  ];
  const words = (o: SlashOption) => [o.command, ...(o.aliases ?? [])].map((w) => w.slice(1).toLowerCase());
  const prefix = all.filter((o) => words(o).some((w) => w.startsWith(query)));
  const inner = query
    ? all.filter((o) => !prefix.includes(o) && (words(o).some((w) => w.includes(query)) || o.help.toLowerCase().includes(query)))
    : [];
  return [...prefix, ...inner].slice(0, limit);
}
