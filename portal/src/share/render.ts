// Markdown for the public page. It shares an origin with the portal, so raw
// HTML is off, the result is sanitised, and nothing is fetched from elsewhere.

import MarkdownIt from "markdown-it";
import DOMPurify from "dompurify";

const md = new MarkdownIt({ html: false, linkify: true, breaks: false });
md.linkify.set({ fuzzyLink: false });

// No images from Markdown: a remote one would tell its host who is reading.
md.renderer.rules.image = (tokens, idx) =>
  `<span class="dd-noimg">[image: ${md.utils.escapeHtml(tokens[idx].content || "not shared")}]</span>`;

md.renderer.rules.link_open = (tokens, idx, options, _env, self) => {
  const href = tokens[idx].attrGet("href") ?? "";
  if (/^(https?:|mailto:)/i.test(href)) {
    tokens[idx].attrSet("target", "_blank");
    tokens[idx].attrSet("rel", "noopener noreferrer nofollow");
  } else {
    // Relative and vault links lead nowhere for a recipient.
    tokens[idx].attrs = [["class", "dd-deadlink"]];
  }
  return self.renderToken(tokens, idx, options);
};

export function renderShared(text: string): string {
  return DOMPurify.sanitize(md.render(text ?? ""), {
    ADD_ATTR: ["target"],
    FORBID_TAGS: ["img", "iframe", "form", "input", "style", "video", "audio", "svg"],
  });
}

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rest = `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  return h ? `${h}:${rest}` : rest;
}

/** "6d 23h", "3h 12m", "4m 05s". */
export function countdown(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s >= 86400) return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

export function byteSize(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
