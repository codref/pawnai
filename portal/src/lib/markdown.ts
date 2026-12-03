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

const md = new MarkdownIt({ html: true, linkify: true, breaks: false, typographer: false }).use(
  wikilinks,
);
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
