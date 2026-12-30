<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { copyToClipboard } from "quasar";
import { Compartment, EditorState, type Extension } from "@codemirror/state";
import {
  EditorView,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
  type Command,
} from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab, redo, undo } from "@codemirror/commands";
import { autocompletion, completionKeymap, startCompletion } from "@codemirror/autocomplete";
import { openSearchPanel, search, searchKeymap } from "@codemirror/search";
import { markdown, markdownLanguage } from "@codemirror/lang-markdown";
import { HighlightStyle, syntaxHighlighting, bracketMatching } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import { minimalChange } from "@/lib/textDiff";
import * as md from "@/lib/mdEdit";
import { wikiSource } from "@/lib/wikiComplete";
import { loadString, saveString } from "@/lib/storage";
import { notifyError } from "@/lib/errors";
import { useFilesStore } from "@/stores/files";
import EditorToolbar from "./EditorToolbar.vue";

/** `prose`: the full width of the tab, with the Markdown tools (notes, clips). */
const props = withDefaults(
  defineProps<{
    modelValue: string;
    prose?: boolean;
    /** File line of the first line here: a note's frontmatter is edited apart. */
    firstLine?: number;
  }>(),
  { firstLine: 1 },
);
const emit = defineEmits<{
  "update:modelValue": [value: string];
  save: [];
  blur: [];
  /** How far the text is scrolled, 0 to 1. */
  scrolled: [ratio: number];
}>();
const files = useFilesStore();

const host = ref<HTMLElement | null>(null);
let view: EditorView | null = null;

// Colours are the portal's own variables, so both skins and modes follow.
const highlight = HighlightStyle.define([
  { tag: t.heading1, color: "var(--pawn-ed-heading)", fontWeight: "700", fontSize: "1.35em" },
  { tag: t.heading2, color: "var(--pawn-ed-heading)", fontWeight: "700", fontSize: "1.18em" },
  { tag: t.heading, color: "var(--pawn-ed-heading)", fontWeight: "700" },
  { tag: t.strong, fontWeight: "700" },
  { tag: t.emphasis, fontStyle: "italic" },
  { tag: t.strikethrough, textDecoration: "line-through" },
  { tag: [t.link, t.url], color: "var(--pawn-ed-link)" },
  { tag: t.monospace, color: "var(--pawn-ed-code)" },
  { tag: t.atom, color: "var(--pawn-ed-code)" },
  { tag: t.quote, color: "var(--pawn-muted)", fontStyle: "italic" },
  { tag: [t.processingInstruction, t.contentSeparator, t.meta, t.comment], color: "var(--pawn-ed-mark)" },
]);

// ── line numbers: a click copies the line, Shift+click a range ────────────
const numbersOn = ref(!props.prose || loadString("editor.lineNumbers") !== "off");
const gutter = new Compartment();
const said = ref("");
let lastLine = 0;
let saidTimer: ReturnType<typeof setTimeout> | undefined;

async function copyLines(v: EditorView, pos: number, ev: MouseEvent): Promise<void> {
  const line = v.state.doc.lineAt(pos).number;
  const other = ev.shiftKey && lastLine ? Math.min(lastLine, v.state.doc.lines) : line;
  const [a, b] = [Math.min(other, line), Math.max(other, line)];
  lastLine = line;
  try {
    await copyToClipboard(v.state.sliceDoc(v.state.doc.line(a).from, v.state.doc.line(b).to));
  } catch (e) {
    notifyError(e, "Could not copy");
    return;
  }
  // The copy fallback of insecure pages takes the focus.
  v.focus();
  const at = props.firstLine - 1;
  said.value = a === b ? `Line ${a + at} copied` : `Lines ${a + at} to ${b + at} copied`;
  clearTimeout(saidTimer);
  saidTimer = setTimeout(() => (said.value = ""), 1500);
}

function gutterExt(): Extension {
  if (!numbersOn.value) return [];
  return [
    lineNumbers({
      formatNumber: (n) => String(n + props.firstLine - 1),
      domEventHandlers: {
        mousedown: (_v, _line, ev) => (ev.preventDefault(), true),
        click: (v, line, ev) => (void copyLines(v, line.from, ev as MouseEvent), true),
      },
    }),
    highlightActiveLineGutter(),
  ];
}
watch([numbersOn, () => props.firstLine], () => view?.dispatch({ effects: gutter.reconfigure(gutterExt()) }));
function setNumbers(on: boolean): void {
  numbersOn.value = on;
  saveString("editor.lineNumbers", on ? null : "off");
}

// ── toolbar and shortcuts ────────────────────────────────────────────────
const startWiki: Command = (v) => {
  const { from, to } = v.state.selection.main;
  const text = v.state.sliceDoc(from, to);
  v.dispatch({
    changes: { from, to, insert: `[[${text}]]` },
    selection: { anchor: from + 2 + text.length },
    userEvent: "input",
  });
  return startCompletion(v);
};
const COMMANDS: Record<string, Command> = {
  undo,
  redo,
  h1: md.toggleHeading(1),
  h2: md.toggleHeading(2),
  h3: md.toggleHeading(3),
  bold: md.toggleInline("**"),
  italic: md.toggleInline("*"),
  strike: md.toggleInline("~~"),
  code: md.toggleInline("`"),
  bullet: md.toggleList("bullet"),
  ordered: md.toggleList("ordered"),
  task: md.toggleList("task"),
  quote: md.toggleQuote,
  link: md.insertLink,
  wiki: startWiki,
  block: md.insertCode,
  table: md.insertTable,
  find: openSearchPanel,
};
function run(id: string): void {
  if (!view) return;
  if (id !== "find") view.focus();
  COMMANDS[id]?.(view);
}

function proseExt(): Extension {
  return [
    search({ top: true }),
    autocompletion({ override: [wikiSource(() => files.listAll())], icons: false }),
    keymap.of([
      { key: "Mod-b", run: COMMANDS.bold, preventDefault: true },
      { key: "Mod-i", run: COMMANDS.italic, preventDefault: true },
      { key: "Mod-Shift-x", run: COMMANDS.strike, preventDefault: true },
      { key: "Mod-e", run: COMMANDS.code, preventDefault: true },
      { key: "Mod-Alt-k", run: COMMANDS.link, preventDefault: true },
      { key: "Mod-Alt-1", run: COMMANDS.h1, preventDefault: true },
      { key: "Mod-Alt-2", run: COMMANDS.h2, preventDefault: true },
      { key: "Mod-Alt-3", run: COMMANDS.h3, preventDefault: true },
      { key: "Mod-Enter", run: md.toggleTaskDone, preventDefault: true },
      ...completionKeymap,
      ...searchKeymap,
    ]),
  ];
}

// ── status line ──────────────────────────────────────────────────────────
const cursor = ref({ line: 1, col: 1, selected: 0 });
const words = ref(0);
let wordTimer: ReturnType<typeof setTimeout> | undefined;
const position = computed(() => `Ln ${cursor.value.line + props.firstLine - 1}, Col ${cursor.value.col}`);
function readCursor(state: EditorState): void {
  const { head } = state.selection.main;
  const line = state.doc.lineAt(head);
  const selected = state.selection.ranges.reduce((n, r) => n + r.to - r.from, 0);
  cursor.value = { line: line.number, col: head - line.from + 1, selected };
}

onMounted(() => {
  view = new EditorView({
    parent: host.value!,
    state: EditorState.create({
      doc: props.modelValue,
      extensions: [
        gutter.of(gutterExt()),
        props.prose ? proseExt() : [],
        history(),
        drawSelection(),
        highlightActiveLine(),
        bracketMatching(),
        markdown({ base: markdownLanguage }),
        syntaxHighlighting(highlight),
        EditorView.lineWrapping,
        EditorView.contentAttributes.of({ "aria-label": "Note text", spellcheck: props.prose ? "true" : "false" }),
        keymap.of([
          { key: "Mod-s", preventDefault: true, run: () => (emit("save"), true) },
          indentWithTab,
          ...defaultKeymap,
          ...historyKeymap,
        ]),
        EditorView.updateListener.of((u) => {
          if (u.docChanged) {
            emit("update:modelValue", u.state.doc.toString());
            clearTimeout(wordTimer);
            wordTimer = setTimeout(() => (words.value = md.countWords(u.state.doc.toString())), 300);
          }
          if (u.docChanged || u.selectionSet) readCursor(u.state);
        }),
        EditorView.domEventHandlers({
          blur: () => {
            emit("blur");
            return false;
          },
          scroll: (_ev, v) => {
            const { scrollTop, scrollHeight, clientHeight } = v.scrollDOM;
            emit("scrolled", scrollHeight > clientHeight ? scrollTop / (scrollHeight - clientHeight) : 0);
            return false;
          },
        }),
        // drawSelection() hides the native caret and selection and draws its
        // own, so `caret-color` and `::selection` do nothing here.
        EditorView.theme({
          "&": { height: "100%", fontSize: props.prose ? "15px" : "14px" },
          ".cm-scroller": {
            fontFamily: "var(--pawn-mono)",
            lineHeight: props.prose ? "1.75" : "1.45",
          },
          ".cm-content": props.prose ? { padding: "24px 16px 40vh" } : {},
          ".cm-cursor, .cm-dropCursor": {
            borderLeft: "2px solid var(--pawn-caret)",
            marginLeft: "-1px",
            boxShadow: "var(--pawn-caret-glow)",
          },
          "& > .cm-scroller > .cm-selectionLayer .cm-selectionBackground": { background: "var(--pawn-selection-idle)" },
          "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground": {
            background: "var(--pawn-selection)",
          },
        }),
      ],
    }),
  });
  // A fresh note: start writing below its title. Longer notes open at the top.
  if (props.prose && view.state.doc.length < 200) view.dispatch({ selection: { anchor: view.state.doc.length } });
  readCursor(view.state);
  words.value = md.countWords(props.modelValue);
  view.focus();
});

// External replacement (revert, or a newer version from the server): change
// only the part that differs, so the cursor and undo history survive.
watch(
  () => props.modelValue,
  (value) => {
    if (!view) return;
    const change = minimalChange(view.state.doc.toString(), value);
    if (change) view.dispatch({ changes: change });
  },
);

onBeforeUnmount(() => {
  clearTimeout(wordTimer);
  clearTimeout(saidTimer);
  view?.destroy();
  view = null;
});
</script>

<template>
  <div class="code-editor" :class="{ prose, numbered: numbersOn }">
    <EditorToolbar v-if="prose" :line-numbers="numbersOn" @update:line-numbers="setNumbers" @run="run">
      <slot name="tools" />
    </EditorToolbar>
    <div ref="host" class="ed-host" />
    <div v-if="prose" class="ed-status">
      <span role="status">{{ said }}</span>
      <span class="ed-status-gap" />
      <span v-if="cursor.selected">{{ cursor.selected }} selected</span>
      <span>{{ position }}</span>
      <span>{{ words }} {{ words === 1 ? "word" : "words" }}</span>
    </div>
  </div>
</template>

<style scoped>
.code-editor {
  height: 100%;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  overflow: hidden;
}
.code-editor.prose {
  border: 0;
  border-radius: 0;
}
.code-editor.prose:not(.numbered) :deep(.cm-activeLine) {
  background: transparent !important;
}
.ed-host {
  flex: 1 1 0;
  min-height: 0;
}
.ed-status {
  flex: none;
  display: flex;
  gap: 14px;
  padding: 2px 14px;
  border-top: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
  font: 0.72rem/1.6 var(--pawn-mono);
  white-space: nowrap;
}
.ed-status-gap {
  flex: 1;
}
body .code-editor.prose :deep(.cm-gutters) {
  background: var(--pawn-bg);
  color: var(--pawn-muted);
  border-right: 1px solid var(--pawn-border);
}
.code-editor.prose :deep(.cm-lineNumbers .cm-gutterElement) {
  padding: 0 10px 0 8px;
  cursor: copy;
}
.code-editor.prose :deep(.cm-lineNumbers .cm-gutterElement:hover),
.code-editor.prose :deep(.cm-activeLineGutter) {
  color: var(--pawn-ed-heading);
}
/* Find panel and [[ menu in the portal's colours, both skins and modes. */
.code-editor :deep(.cm-panels) {
  background: var(--pawn-tabbar);
  color: inherit;
  border-color: var(--pawn-border);
}
.code-editor :deep(.cm-panel.cm-search) {
  padding: 6px 28px 6px 12px;
  font-family: inherit;
}
.code-editor :deep(.cm-panel.cm-search [name="close"]) {
  color: inherit;
  font-size: 18px;
  right: 8px;
  cursor: pointer;
}
.code-editor :deep(.cm-textfield) {
  background: var(--pawn-bg);
  color: inherit;
  border: 1px solid var(--pawn-border);
  border-radius: 3px;
  padding: 3px 6px;
}
.code-editor :deep(.cm-button) {
  background: var(--pawn-chip);
  color: inherit;
  border: 1px solid var(--pawn-border);
  border-radius: 3px;
  padding: 2px 8px;
  cursor: pointer;
}
.code-editor :deep(.cm-searchMatch) {
  background: var(--pawn-ann-yellow);
}
.code-editor :deep(.cm-searchMatch-selected) {
  background: var(--pawn-ann-pink);
  outline: 1px solid var(--pawn-ed-code);
}
.code-editor :deep(.cm-tooltip.cm-tooltip-autocomplete) {
  background: var(--pawn-bg);
  color: inherit;
  border: 1px solid var(--pawn-border);
  box-shadow: var(--pawn-shadow);
}
.code-editor :deep(.cm-tooltip-autocomplete > ul) {
  font-family: var(--pawn-mono);
  font-size: 0.8rem;
}
.code-editor :deep(.cm-tooltip-autocomplete > ul > li) {
  padding: 3px 10px;
}
.code-editor :deep(.cm-tooltip-autocomplete > ul > li[aria-selected]) {
  background: var(--pawn-active);
  color: var(--pawn-ed-heading);
}
.code-editor :deep(.cm-completionDetail) {
  color: var(--pawn-muted);
  font-style: normal;
}
.code-editor :deep(.cm-editor) {
  height: 100%;
}
.code-editor :deep(.cm-editor.cm-focused) {
  outline: none;
}
/* The caret shows the focus; the skin's focus ring would frame the column. */
body .code-editor :deep(.cm-content:focus-visible) {
  outline: none !important;
}
body.body--dark .code-editor :deep(.cm-gutters) {
  background: #1d1d1d;
  border-color: var(--pawn-border);
  color: #888;
}
body.body--dark .code-editor :deep(.cm-activeLine),
body.body--dark .code-editor :deep(.cm-activeLineGutter) {
  background: rgba(255, 255, 255, 0.04);
}
body.pawn-skin-cyberpunk .code-editor :deep(.cm-gutters) {
  background: #0d141c;
  border-color: var(--pawn-border);
  color: #7f9eae;
}
body.pawn-skin-cyberpunk .code-editor :deep(.cm-activeLine),
body.pawn-skin-cyberpunk .code-editor :deep(.cm-activeLineGutter) {
  background: rgba(92, 225, 255, 0.06);
}
body.pawn-skin-cyberpunk.body--light .code-editor :deep(.cm-gutters) {
  background: #e7f3f6;
  color: #3d6270;
}
body.pawn-skin-cyberpunk.body--light .code-editor :deep(.cm-activeLine),
body.pawn-skin-cyberpunk.body--light .code-editor :deep(.cm-activeLineGutter) {
  background: rgba(12, 106, 128, 0.06);
}
</style>
