// Markdown → sanitized HTML. [[wikilinks]] become <a class="wikilink"
// data-wikilink="target"> that the view resolves and opens in the portal.

import MarkdownIt from "markdown-it";
import type StateInline from "markdown-it/lib/rules_inline/state_inline.mjs";
import DOMPurify from "dompurify";

function wikilinks(md: MarkdownIt): void {
  md.inline.ruler.before("link", "wikilink", (state: StateInline, silent: boolean) => {
    const src = state.src;
    let pos = state.pos;
    const embed = src.charCodeAt(pos) === 0x21; /* ! */
    if (embed) pos += 1;
    if (src.charCodeAt(pos) !== 0x5b || src.charCodeAt(pos + 1) !== 0x5b) return false;
    const end = src.indexOf("]]", pos + 2);
    if (end < 0) return false;
    const inner = src.slice(pos + 2, end);
    if (!inner.trim() || inner.includes("\n") || inner.includes("[")) return false;
    if (!silent) {
      const [target, alias] = inner.split("|", 2);
      const label = (alias ?? target.split("#")[0].split("/").pop() ?? target).trim();
      const open = state.push("link_open", "a", 1);
      open.attrs = [
        ["href", "#"],
        ["class", embed ? "wikilink wikilink-embed" : "wikilink"],
        ["data-wikilink", target.trim()],
      ];
      const text = state.push("text", "", 0);
      text.content = embed ? `📎 ${label}` : label;
      state.push("link_close", "a", -1);
    }
    state.pos = end + 2;
    return true;
  });
}

/** `- [ ] task`: the mark is wrapped, not replaced, so textContent (what
 * annotations anchor on) stays the same; styles.css draws it as a box. */
function taskLists(md: MarkdownIt): void {
  md.core.ruler.after("inline", "task_lists", (state) => {
    const { tokens } = state;
    for (let i = 2; i < tokens.length; i++) {
      if (tokens[i].type !== "inline" || tokens[i - 1].type !== "paragraph_open") continue;
      if (tokens[i - 2].type !== "list_item_open") continue;
      const first = tokens[i].children?.[0];
      const m = first?.type === "text" ? /^\[([ xX])\](?=\s)/.exec(first.content) : null;
      if (!first || !m) continue;
      const done = m[1] !== " ";
      const mark = new state.Token("html_inline", "", 0);
      mark.content = `<span class="task-mark${done ? " done" : ""}" role="img" aria-label="${done ? "Done" : "To do"}">${m[0]}</span>`;
      first.content = first.content.slice(m[0].length);
      tokens[i].children!.unshift(mark);
      tokens[i - 2].attrJoin("class", "task");
    }
  });
}

const md = new MarkdownIt({ html: true, linkify: true, breaks: false, typographer: false })
  .use(wikilinks)
  .use(taskLists);
/** Repair the scheme glitches models write ("httpshttps://x", "https://https://x",
 * "https//x"), so the link still works. */
export function repairUrl(href: string): string {
  let h = href.trim();
  let m: RegExpExecArray | null;
  while ((m = /^(?:https?:?\/\/|https?)(?=https?:\/\/)/i.exec(h))) h = h.slice(m[0].length);
  return h.replace(/^(https?)\/\/(?!\/)/i, "$1://");
}

const defaultNormalizeLink = md.normalizeLink.bind(md);
md.normalizeLink = (url: string) => defaultNormalizeLink(repairUrl(url));

// "note.md" must not become http://note.md (.md is a real TLD); require a scheme or www.
md.linkify.set({ fuzzyLink: false });

// External links: a plain click opens the link preview popup (lib/linkPreview),
// a modifier or middle click still opens a new tab.
const defaultLinkOpen =
  md.renderer.rules.link_open ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options));
md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
  const href = tokens[idx].attrGet("href") ?? "";
  if (/^https?:/i.test(href)) {
    tokens[idx].attrSet("target", "_blank");
    tokens[idx].attrSet("rel", "noopener noreferrer");
    tokens[idx].attrJoin("class", "ext-link");
  }
  return defaultLinkOpen(tokens, idx, options, env, self);
};

export interface Frontmatter {
  raw: string;
  fields: [string, string][];
}

/** Split a leading YAML block off; fields are shown flat, not parsed as YAML. */
export function splitFrontmatter(text: string): { frontmatter: Frontmatter | null; body: string } {
  const m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(text);
  if (!m) return { frontmatter: null, body: text };
  const fields: [string, string][] = [];
  for (const line of m[1].split(/\r?\n/)) {
    const kv = /^([A-Za-z0-9_-]+):\s*(.*)$/.exec(line);
    if (kv) fields.push([kv[1], kv[2]]);
    else if (fields.length && line.trim()) fields[fields.length - 1][1] += " " + line.trim();
  }
  return { frontmatter: { raw: m[1], fields }, body: text.slice(m[0].length) };
}

export function renderMarkdown(text: string): string {
  const html = md.render(text ?? "");
  return DOMPurify.sanitize(html, { ADD_ATTR: ["target", "data-wikilink"] });
}

// ── pawn-block fences ─────────────────────────────────────────────────────
// ```pawn-block
// {"type": "pulse", "pulse": "3ff213aad3", "status": "unread"}
// ```
// renders a live block (components/blocks/BlockView.vue) instead of a code
// block: a pulse feed, a sortable table, a chart, a row of numbers. In the
// vault (Obsidian) the fence stays a plain JSON code block.

export type BlockSpec =
  | { type: "pulse"; pulse: string; status?: string; mode?: "full" | "compact" }
  | { type: "table"; rows: Record<string, unknown>[]; columns?: (string | { field: string; label?: string; type?: string })[]; sort?: string; title?: string }
  | { type: "chart"; kind?: "line" | "bar"; label?: string; points: { t?: string | number; x?: string | number; v?: number; y?: number }[] }
  | { type: "stat"; items: { label: string; value: string | number; hint?: string }[] }
  | MapSpec;

/** A map of a phone's places (pawn_server/core/places.py map_block): inline points
 * and, with `trace`, the movement in that range fetched from /v1/devices/{device}/places. */
export interface MapSpec {
  type: "map";
  title?: string;
  device?: string;
  trace?: { from: string; to?: string | null };
  points?: MapPoint[];
}

export interface MapPoint {
  lat: number;
  lon: number;
  label?: string;
  kind?: string;
}

export type Segment = { kind: "md"; text: string } | { kind: "block"; spec: BlockSpec; raw: string };

const FENCE = /^```pawn-block[ \t]*\r?\n([\s\S]*?)\r?\n```[ \t]*$/gm;

export function parseBlock(raw: string): BlockSpec | null {
  let spec: unknown;
  try {
    spec = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!spec || typeof spec !== "object") return null;
  const s = spec as Record<string, unknown>;
  if (s.type === "pulse" && typeof s.pulse === "string" && s.pulse) return s as BlockSpec;
  if (s.type === "table" && Array.isArray(s.rows)) return s as BlockSpec;
  if (s.type === "chart" && Array.isArray(s.points)) return s as BlockSpec;
  if (s.type === "stat" && Array.isArray(s.items)) return s as BlockSpec;
  if (s.type === "map") return parseMap(s);
  return null;
}

function parseMap(s: Record<string, unknown>): MapSpec | null {
  const points = (Array.isArray(s.points) ? s.points : [])
    .filter((p): p is Record<string, unknown> => !!p && typeof p === "object")
    .map((p) => ({
      lat: Number(p.lat),
      lon: Number(p.lon),
      label: typeof p.label === "string" ? p.label : undefined,
      kind: typeof p.kind === "string" ? p.kind : undefined,
    }))
    .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lon) && Math.abs(p.lat) <= 90 && Math.abs(p.lon) <= 180);
  const device = typeof s.device === "string" && s.device ? s.device : undefined;
  const t = s.trace as Record<string, unknown> | undefined;
  const trace =
    device && t && typeof t === "object" && typeof t.from === "string" && t.from
      ? { from: t.from, to: typeof t.to === "string" && t.to ? t.to : null }
      : undefined;
  if (!points.length && !trace) return null;
  const spec: MapSpec = { type: "map", points };
  if (typeof s.title === "string" && s.title) spec.title = s.title;
  if (device) spec.device = device;
  if (trace) spec.trace = trace;
  return spec;
}

/** Markdown and pawn-block fences, in order; a fence that does not parse stays Markdown. */
export function splitBlocks(text: string): Segment[] {
  const src = text ?? "";
  if (!src.includes("```pawn-block")) return [{ kind: "md", text: src }];
  const out: Segment[] = [];
  let last = 0;
  for (const m of src.matchAll(FENCE)) {
    const spec = parseBlock(m[1]);
    if (!spec) continue;
    const at = m.index ?? 0;
    if (at > last) out.push({ kind: "md", text: src.slice(last, at) });
    out.push({ kind: "block", spec, raw: m[1] });
    last = at + m[0].length;
  }
  if (last < src.length) out.push({ kind: "md", text: src.slice(last) });
  return out.filter((s) => s.kind === "block" || s.text.trim());
}
