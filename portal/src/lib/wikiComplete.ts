// `[[` completion: vault files by name, inserted as the shortest link that
// files.resolveWikilink finds again.
import type { Completion, CompletionContext, CompletionResult } from "@codemirror/autocomplete";

function stem(path: string): string {
  const bare = path.replace(/\.md$/i, "");
  // "Sprig 2.0" would read as a file with the extension "0": keep ".md".
  return /\.[a-z0-9]+$/i.test(bare) ? path : bare;
}

export function wikiOptions(keys: readonly string[]): Completion[] {
  const count = new Map<string, number>();
  const base = (k: string) => k.split("/").pop() ?? k;
  for (const k of keys) count.set(base(k).toLowerCase(), (count.get(base(k).toLowerCase()) ?? 0) + 1);
  return keys
    .filter((k) => !/[[\]|#]/.test(k))
    .map((k) => {
      const name = base(k);
      const unique = count.get(name.toLowerCase()) === 1;
      const dir = k.slice(0, -name.length).replace(/\/$/, "");
      return { label: stem(name), detail: dir || undefined, apply: stem(unique ? name : k), type: "text" };
    });
}

export function wikiSource(keys: () => Promise<readonly string[]>) {
  let from: readonly string[] | null = null;
  let options: Completion[] = [];
  return async (ctx: CompletionContext): Promise<CompletionResult | null> => {
    const open = ctx.matchBefore(/\[\[[^[\]|#\n]*$/);
    if (!open) return null;
    const list = await keys().catch(() => [] as string[]);
    if (list !== from) {
      from = list;
      options = wikiOptions(list);
    }
    return {
      from: open.from + 2,
      options: options.map((o) => ({
        ...o,
        apply: (view, _c, a, b) => {
          const closed = view.state.sliceDoc(b, b + 2) === "]]";
          const insert = o.apply as string;
          view.dispatch({
            changes: { from: a, to: b, insert: closed ? insert : `${insert}]]` },
            selection: { anchor: a + insert.length + 2 },
            userEvent: "input.complete",
          });
        },
      })),
      validFor: /^[^[\]|#\n]*$/,
    };
  };
}
