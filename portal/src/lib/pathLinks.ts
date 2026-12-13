// Bare vault paths in rendered answers → links (MarkdownView `linkPaths`).
//
// Models often name the notes they wrote as a plain path ("Pawn/Analyses/x.md"),
// a fragment of one ("Analyses/x.md"), an inline-code span, or just the file
// name. This finds those spans; the view resolves each against the vault and
// links only the ones that exist. Pure functions, no DOM (tested in jsdom).

/** File extensions a bare path in prose must end with to be considered. */
export const PATH_EXTS = [
  "md",
  "pdf",
  "png",
  "jpg",
  "jpeg",
  "gif",
  "webp",
  "svg",
  "mp3",
  "wav",
  "m4a",
  "ogg",
  "base",
  "canvas",
  "csv",
  "json",
  "docx",
  "txt",
];

export interface PathCandidate {
  start: number;
  end: number;
  /** Strings to try, best first (leading prose words dropped one by one). */
  variants: string[];
  /** Contains a "/" (a full path or a fragment); else a bare file name. */
  hasSlash: boolean;
}

// One path segment: letters (any script), digits, and the punctuation file
// names commonly carry. Spaces are allowed inside a segment; the leading prose
// that this lets in ("I wrote Pawn/…") is peeled off by `variants`.
const SEG = "[\\p{L}\\p{N}_\\-.()&'’,+@ ]*[\\p{L}\\p{N}_\\-()&'’+@]";
const EXT = `(?:${PATH_EXTS.join("|")})`;
const PATH_RE = new RegExp(`(${SEG}(?:/${SEG})*\\.${EXT})(?![\\p{L}\\p{N}_])`, "giu");

function variantsOf(raw: string): string[] {
  const s = raw.trim();
  const out: string[] = [s];
  // Drop leading prose a word at a time ("I wrote Pawn/x.md" → "wrote Pawn/x.md"
  // → "Pawn/x.md"), never past the last "/" (that would leave a bare name).
  const lastSlash = s.lastIndexOf("/");
  for (let i = s.indexOf(" "); i >= 0; i = s.indexOf(" ", i + 1)) {
    if (lastSlash >= 0 && i > lastSlash) break;
    const rest = s.slice(i + 1).trim();
    if (rest && !out.includes(rest)) out.push(rest);
  }
  return out;
}

/** Path-like spans in a run of plain text. */
export function findPathCandidates(text: string): PathCandidate[] {
  const out: PathCandidate[] = [];
  if (!text || !text.includes(".")) return out;
  PATH_RE.lastIndex = 0;
  for (let m = PATH_RE.exec(text); m; m = PATH_RE.exec(text)) {
    // A greedy match can swallow several paths ("Pawn/A.md and Pawn/B.md"):
    // cut it after every inner ".ext" that a space or comma follows.
    const pieces: [number, string][] = [];
    let from = 0;
    INNER_EXT_RE.lastIndex = 0;
    for (let x = INNER_EXT_RE.exec(m[1]); x; x = INNER_EXT_RE.exec(m[1])) {
      const cut = x.index + x[0].length;
      pieces.push([m.index + from, m[1].slice(from, cut)]);
      from = cut;
    }
    pieces.push([m.index + from, m[1].slice(from)]);
    for (const [at, piece] of pieces) push(out, text, at, piece);
  }
  return out;
}

const INNER_EXT_RE = new RegExp(`\\.${EXT}(?=[\\s,;])`, "giu");

function push(out: PathCandidate[], text: string, at: number, raw: string): void {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 300) return;
  const start = at + (raw.length - raw.trimStart().length);
  const end = start + trimmed.length;
  const before = text.slice(Math.max(0, start - 3), start);
  // Part of a URL or a longer token: "https://x/y.png", "a:b/c.md".
  if (/[/:\\]$/.test(before)) return;
  // A domain-looking first segment is a URL without its scheme.
  if (/^(?:www\.|[a-z0-9-]+\.(?:com|org|net|io|it|dev|ai|co)\/)/i.test(trimmed)) return;
  out.push({ start, end, variants: variantsOf(trimmed), hasSlash: trimmed.includes("/") });
}

/** The whole text of an inline `code` span when it reads as a vault path, else null. */
export function codePathCandidate(text: string): string | null {
  const s = (text || "").trim().replace(/^\/+/, "");
  if (!s || s.length > 300 || /[\n\t`<>|*?"]/.test(s) || /^[a-z]+:\/\//i.test(s)) return null;
  if (s.includes("[[")) return null;
  const ext = new RegExp(`\\.${EXT}$`, "i").test(s);
  if (!ext && !s.includes("/")) return null;
  // A slash with no extension must still look like a note path, not code ("a/b" ok, "x / y" no).
  if (!ext && /\s\/|\/\s/.test(s)) return null;
  return s;
}

/**
 * Resolve *cand* against keys the caller knows exist (this chat's resources):
 * exact, then by path suffix ("Analyses/x.md" or "x.md" match "Pawn/Analyses/x.md").
 * Case-insensitive; a ".md" may be left off.
 */
export function matchKnownKey(cand: string, keys: readonly string[]): string | null {
  const c = cand.trim().replace(/^\/+/, "");
  if (!c) return null;
  const forms = /\.[a-z0-9]+$/i.test(c) ? [c] : [`${c}.md`, c];
  for (const f of forms) if (keys.includes(f)) return f;
  const lower = forms.map((f) => "/" + f.toLowerCase());
  const hits = keys.filter((k) => lower.some((f) => ("/" + k.toLowerCase()).endsWith(f)));
  return hits.length === 1 ? hits[0] : null;
}
