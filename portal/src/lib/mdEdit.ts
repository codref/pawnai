// Markdown editing commands of the note editor (toolbar and shortcuts).
import { EditorSelection, type ChangeSpec, type EditorState, type StateCommand } from "@codemirror/state";

function runBefore(text: string, ch: string): number {
  let n = 0;
  while (n < text.length && text[text.length - 1 - n] === ch) n++;
  return n;
}
function runAfter(text: string, ch: string): number {
  let n = 0;
  while (n < text.length && text[n] === ch) n++;
  return n;
}

/** `*` and `**` share a character: a run of 1 or 3 is italic, 2 or 3 is bold. */
function isOn(run: number, marker: string): boolean {
  return marker === "*" ? run % 2 === 1 : run >= marker.length;
}

/** Wrap each selection (or the word at the cursor) in *marker*, or unwrap it. */
export function toggleInline(marker: string): StateCommand {
  const ch = marker[0];
  const len = marker.length;
  return ({ state, dispatch }) => {
    if (state.readOnly) return false;
    const spec = state.changeByRange((range) => {
      let { from, to } = range;
      if (range.empty) {
        const word = state.wordAt(from);
        if (word) ({ from, to } = word);
      } else {
        const text = state.sliceDoc(from, to);
        if (!text.trim()) return { range };
        from += text.length - text.trimStart().length;
        to -= text.length - text.trimEnd().length;
      }
      const text = state.sliceDoc(from, to);
      const outer = Math.min(runBefore(state.sliceDoc(Math.max(0, from - 3), from), ch), runAfter(state.sliceDoc(to, to + 3), ch));
      const inner = Math.min(runAfter(text, ch), runBefore(text, ch));
      const moved = (delta: number, a = from, b = to) =>
        range.empty ? EditorSelection.cursor(range.from + delta) : EditorSelection.range(a + delta, b + delta);
      if (isOn(outer, marker))
        return {
          changes: [
            { from: from - len, to: from },
            { from: to, to: to + len },
          ],
          range: moved(-len),
        };
      if (text.length > 2 * inner && isOn(inner, marker))
        return {
          changes: [
            { from, to: from + len },
            { from: to - len, to },
          ],
          range: EditorSelection.range(from, to - 2 * len),
        };
      return {
        changes: [
          { from, insert: marker },
          { from: to, insert: marker },
        ],
        range: moved(len),
      };
    });
    dispatch(state.update(spec, { userEvent: "input.format", scrollIntoView: true }));
    return true;
  };
}

interface Line {
  from: number;
  text: string;
}

function selectedLines(state: EditorState): Line[] {
  const seen = new Map<number, Line>();
  for (const r of state.selection.ranges) {
    const last = state.doc.lineAt(r.to);
    // A selection that ends at the start of a line does not include that line.
    const end = !r.empty && r.to === last.from ? last.number - 1 : last.number;
    for (let n = state.doc.lineAt(r.from).number; n <= end; n++) {
      const line = state.doc.line(n);
      seen.set(n, { from: line.from, text: line.text });
    }
  }
  const lines = [...seen.values()];
  const filled = lines.filter((l) => l.text.trim());
  return filled.length ? filled : lines.slice(0, 1);
}

/** Replace the first `cut` characters after `skip` on each line. */
function editLines(edit: (line: Line, i: number, all: Line[]) => { skip: number; cut: number; insert: string } | null): StateCommand {
  return ({ state, dispatch }) => {
    if (state.readOnly) return false;
    const lines = selectedLines(state);
    const changes: ChangeSpec[] = [];
    lines.forEach((line, i) => {
      const e = edit(line, i, lines);
      if (e) changes.push({ from: line.from + e.skip, to: line.from + e.skip + e.cut, insert: e.insert });
    });
    const set = state.changes(changes);
    dispatch(
      state.update({ changes: set, selection: state.selection.map(set, 1), userEvent: "input.format", scrollIntoView: true }),
    );
    return true;
  };
}

export type ListKind = "bullet" | "ordered" | "task";
const ITEM_RE = /^(\s*)((?:[-*+]|\d+[.)])[ \t]+)?(\[[ xX]\][ \t]+)?/;

function parseItem(text: string): { indent: string; prefix: string; kind: ListKind | null } {
  const m = ITEM_RE.exec(text)!;
  const [, indent, bullet = "", box = ""] = m;
  // "[x] " without a bullet is ordinary text.
  if (!bullet) return { indent, prefix: "", kind: null };
  return { indent, prefix: bullet + box, kind: box ? "task" : /^\d/.test(bullet) ? "ordered" : "bullet" };
}

export function toggleList(kind: ListKind): StateCommand {
  return editLines((line, i, all) => {
    const off = all.every((l) => parseItem(l.text).kind === kind);
    const { indent, prefix } = parseItem(line.text);
    const insert = off ? "" : kind === "bullet" ? "- " : kind === "task" ? "- [ ] " : `${i + 1}. `;
    return { skip: indent.length, cut: prefix.length, insert };
  });
}

/** Tick or untick tasks; other lines become open tasks. */
export const toggleTaskDone: StateCommand = editLines((line) => {
  const { indent, prefix, kind } = parseItem(line.text);
  if (kind !== "task") return { skip: indent.length, cut: prefix.length, insert: "- [ ] " };
  const at = indent.length + prefix.indexOf("[") + 1;
  return { skip: at, cut: 1, insert: line.text[at] === " " ? "x" : " " };
});

export const toggleQuote: StateCommand = editLines((line, _i, all) => {
  const off = all.every((l) => /^>/.test(l.text));
  if (off) return { skip: 0, cut: /^> ?/.exec(line.text)![0].length, insert: "" };
  return { skip: 0, cut: 0, insert: "> " };
});

/** Make the lines headings of *level*; the same level again makes them text. */
export function toggleHeading(level: number): StateCommand {
  return editLines((line, _i, all) => {
    const want = "#".repeat(level) + " ";
    const old = (text: string) => /^#{1,6}[ \t]+/.exec(text)?.[0] ?? "";
    const off = all.every((l) => old(l.text).trim() === want.trim());
    return { skip: 0, cut: old(line.text).length, insert: off ? "" : want };
  });
}

export const insertLink: StateCommand = ({ state, dispatch }) => {
  if (state.readOnly) return false;
  const spec = state.changeByRange((range) => {
    const text = state.sliceDoc(range.from, range.to);
    const isUrl = /^https?:\/\/\S+$/i.test(text);
    const insert = isUrl ? `[](${text})` : `[${text}]()`;
    const cursor = range.from + (isUrl || !text ? 1 : insert.length - 1);
    return { changes: { from: range.from, to: range.to, insert }, range: EditorSelection.cursor(cursor) };
  });
  dispatch(state.update(spec, { userEvent: "input.format", scrollIntoView: true }));
  return true;
};

/** Insert a block on lines of its own; NUL, never part of a note, marks the cursor. */
function insertBlock(make: (selected: string) => string): StateCommand {
  return ({ state, dispatch }) => {
    if (state.readOnly) return false;
    const { from, to } = state.selection.main;
    const first = state.doc.lineAt(from);
    const last = state.doc.lineAt(to);
    const useSelection = from !== to;
    // Without a selection the block goes below the current line, if it has text.
    const start = useSelection || !first.text.trim() ? first.from : first.to;
    const end = useSelection ? last.to : start === first.from ? first.to : start;
    const above = start === first.from ? (first.number > 1 && state.doc.line(first.number - 1).text.trim() ? "\n" : "") : "\n\n";
    const below = last.number < state.doc.lines && state.doc.line(last.number + 1).text.trim() ? "\n" : "";
    const [head, tail] = make(useSelection ? state.sliceDoc(start, end) : "").split("\u0000");
    dispatch(
      state.update({
        changes: { from: start, to: end, insert: above + head + tail + below },
        selection: { anchor: start + above.length + head.length },
        userEvent: "input.format",
        scrollIntoView: true,
      }),
    );
    return true;
  };
}

export const insertCode: StateCommand = insertBlock((text) => {
  let fence = "```";
  while (text.includes(fence)) fence += "`";
  return text ? `${fence}\u0000\n${text}\n${fence}` : `${fence}\n\u0000\n${fence}`;
});

export const insertTable: StateCommand = ({ state, dispatch }) => {
  // Never replaces the selection: the table goes below it.
  const at = state.update({ selection: { anchor: state.selection.main.to } }).state;
  return insertBlock(() => "| \u0000 |  |\n|---|---|\n|  |  |")({ state: at, dispatch: (tr) => dispatch(state.update({
    changes: tr.changes,
    selection: tr.selection,
    userEvent: "input.format",
    scrollIntoView: true,
  })) });
};

export function countWords(text: string): number {
  return text.match(/[\p{L}\p{N}]+(?:['’.-][\p{L}\p{N}]+)*/gu)?.length ?? 0;
}
