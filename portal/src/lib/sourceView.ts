// Text → highlighted source lines for SourceView.vue. Static HTML rather than a
// read-only editor: the whole text is in the page, so the browser's find, long
// selections and annotation anchors keep working.
import { markdownLanguage } from "@codemirror/lang-markdown";
import { highlightCode, tagHighlighter, tags as t } from "@lezer/highlight";
import { splitHead } from "./noteText";

export type SourceLang = "markdown" | "yaml" | "text";

const highlighter = tagHighlighter([
  { tag: t.heading, class: "sx-heading" },
  { tag: t.strong, class: "sx-strong" },
  { tag: t.emphasis, class: "sx-em" },
  { tag: t.strikethrough, class: "sx-strike" },
  { tag: [t.link, t.url], class: "sx-link" },
  { tag: [t.monospace, t.labelName], class: "sx-code" },
  { tag: t.quote, class: "sx-quote" },
  { tag: t.atom, class: "sx-atom" },
  { tag: [t.processingInstruction, t.contentSeparator, t.meta, t.comment, t.tagName, t.angleBracket], class: "sx-mark" },
]);

const ESC: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
const esc = (s: string): string => s.replace(/[&<>"]/g, (c) => ESC[c]);
const span = (text: string, cls: string): string => (cls ? `<span class="${cls}">${esc(text)}</span>` : esc(text));

export function sourceLang(key: string): SourceLang {
  if (/\.md(\.enc)?$/i.test(key)) return "markdown";
  return /\.(ya?ml|base)$/i.test(key) ? "yaml" : "text";
}

/** Same line breaks everywhere, so line N here is line N of the text. */
export function sourceLines(text: string): string[] {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  // A final newline ends the last line, it does not start another one.
  if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
  return lines;
}

function yamlLine(line: string): string {
  if (/^(---|\.\.\.)\s*$/.test(line) || /^\s*#/.test(line)) return span(line, "sx-mark");
  const m = /^(\s*(?:- +)?)([^\s:#'"[{][^:]*)(:)(?=\s|$)(.*)$/.exec(line);
  if (m) return esc(m[1]) + span(m[2], "sx-key") + span(m[3], "sx-mark") + span(m[4], "sx-value");
  const item = /^(\s*- +)(.*)$/.exec(line);
  return item ? span(item[1], "sx-mark") + span(item[2], "sx-value") : span(line, "sx-value");
}

function markdownLines(text: string): string[] {
  const out: string[] = [""];
  highlightCode(
    text,
    markdownLanguage.parser.parse(text),
    highlighter,
    (code, cls) => {
      out[out.length - 1] += span(code, cls);
    },
    () => out.push(""),
  );
  return out;
}

/** One escaped HTML string per line of `sourceLines(text)`. */
export function highlightLines(text: string, lang: SourceLang): string[] {
  const lines = sourceLines(text);
  if (lang === "text") return lines.map(esc);
  if (lang === "yaml") return lines.map(yamlLine);
  const { front } = splitHead(lines.join("\n"));
  const n = front.endsWith("\n") ? front.split("\n").length - 1 : front ? lines.length : 0;
  const body = lines.slice(n);
  return [...lines.slice(0, n).map(yamlLine), ...(body.length ? markdownLines(body.join("\n")) : [])];
}
