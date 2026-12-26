// Note text helpers shared by the editor and the draft engine.

// Same expression as `_HEAD_RE` in pawn_server/core/note_meta.py.
const HEAD_RE = /^---[ \t]*\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n(?:[ \t]*\r?\n)?|$)/;

/** Split a note into its frontmatter prefix and body; `front + body` is the text. */
export function splitHead(text: string): { front: string; body: string } {
  const front = HEAD_RE.exec(text)?.[0] ?? "";
  return { front, body: text.slice(front.length) };
}

/** `splitHead` for notes; other text files (YAML, CSV…) have no frontmatter. */
export function splitNote(key: string, text: string): { front: string; body: string } {
  return /\.md(\.enc)?$/i.test(key) ? splitHead(text) : { front: "", body: text };
}

/** The YAML between the fences, for the Properties box. */
export function frontYaml(front: string): string {
  return front.replace(/^---[ \t]*\r?\n/, "").replace(/\r?\n?---\s*$/, "");
}

export function frontFromYaml(yaml: string): string {
  const text = yaml.replace(/\s+$/, "");
  return text ? `---\n${text}\n---\n\n` : "";
}

/** Drop the identity fields: a copy of a note is a new note. */
export function frontForCopy(front: string): string {
  const lines = frontYaml(front)
    .split(/\r?\n/)
    .filter((l) => !/^(id|created|updated)\s*:/.test(l));
  return frontFromYaml(lines.join("\n"));
}

const two = (n: number): string => String(n).padStart(2, "0");

/** `2026-12-24 1530`, local time. */
export function fileStamp(d = new Date()): string {
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}${two(d.getMinutes())}`;
}

export const ENC_SUFFIX = ".md.enc";

export function isEncryptedKey(key: string): boolean {
  return key.toLowerCase().endsWith(ENC_SUFFIX);
}

/** File name without folder and note suffix. */
export function noteName(key: string): string {
  return (key.split("/").pop() ?? key).replace(/\.md(\.enc)?$/i, "");
}

/** `a/Note.md` → `a/Note (label).md`; keeps `.md.enc` whole. */
export function labelledKey(key: string, label: string): string {
  const m = /(\.md\.enc|\.[a-z0-9]+)$/i.exec(key);
  const at = m ? m.index : key.length;
  return `${key.slice(0, at)} (${label})${key.slice(at)}`;
}
