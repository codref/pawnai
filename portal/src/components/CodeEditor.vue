<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import { EditorState } from "@codemirror/state";
import { EditorView, keymap, lineNumbers, highlightActiveLine, drawSelection } from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { markdown } from "@codemirror/lang-markdown";
import { HighlightStyle, syntaxHighlighting, bracketMatching } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import { minimalChange } from "@/lib/textDiff";

/** `prose`: a centred writing column without line numbers (Markdown notes). */
const props = defineProps<{ modelValue: string; prose?: boolean }>();
const emit = defineEmits<{ "update:modelValue": [value: string]; save: []; blur: [] }>();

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
  { tag: t.quote, color: "var(--pawn-muted)", fontStyle: "italic" },
  { tag: [t.processingInstruction, t.contentSeparator, t.meta, t.comment], color: "var(--pawn-ed-mark)" },
]);

onMounted(() => {
  view = new EditorView({
    parent: host.value!,
    state: EditorState.create({
      doc: props.modelValue,
      extensions: [
        props.prose ? [] : lineNumbers(),
        history(),
        drawSelection(),
        highlightActiveLine(),
        bracketMatching(),
        markdown(),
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
          if (u.docChanged) emit("update:modelValue", u.state.doc.toString());
        }),
        EditorView.domEventHandlers({
          blur: () => {
            emit("blur");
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
          ".cm-content": props.prose ? { maxWidth: "80ch", margin: "0 auto", padding: "24px 16px 40vh" } : {},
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
  view?.destroy();
  view = null;
});
</script>

<template>
  <div ref="host" class="code-editor" :class="{ prose }" />
</template>

<style scoped>
.code-editor {
  height: 100%;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  overflow: hidden;
}
.code-editor.prose {
  border: 0;
  border-radius: 0;
}
.code-editor.prose :deep(.cm-activeLine) {
  background: transparent !important;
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
