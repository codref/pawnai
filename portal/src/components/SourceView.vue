<script setup lang="ts">
// Read-only source of a text file: line numbers and syntax colours. Clicking a
// number copies that line; Shift+click copies from the last clicked line on.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { copyToClipboard } from "quasar";
import { highlightLines, sourceLines, type SourceLang } from "@/lib/sourceView";
import { notifyError } from "@/lib/errors";

const props = defineProps<{ source: string; lang: SourceLang }>();

const root = ref<HTMLElement | null>(null);
const lines = computed(() => sourceLines(props.source));
// Numbers are drawn by CSS from data-line, so textContent is exactly the file.
const html = computed(() =>
  highlightLines(props.source, props.lang)
    .map(
      (line, i) =>
        `<div class="sv-row"><button type="button" class="sv-num" data-line="${i + 1}" tabindex="${i ? -1 : 0}"` +
        ` aria-label="Copy line ${i + 1}" title="Copy line (Shift+click: copy from the last one)"></button>` +
        `<span class="sv-code">${line}\n</span></div>`,
    )
    .join(""),
);
const digits = computed(() => Math.max(2, String(lines.value.length).length));

const said = ref("");
let last = 0;
let timer: ReturnType<typeof setTimeout> | undefined;

function numbers(): HTMLElement[] {
  return Array.from(root.value?.querySelectorAll<HTMLElement>(".sv-num") ?? []);
}

function clearFlash(): void {
  clearTimeout(timer);
  root.value?.querySelectorAll(".sv-row.copied").forEach((el) => el.classList.remove("copied"));
}

async function onClick(ev: MouseEvent): Promise<void> {
  const button = (ev.target as HTMLElement).closest<HTMLElement>(".sv-num");
  if (!button) return;
  const line = Number(button.dataset.line);
  const from = ev.shiftKey && last ? Math.min(last, line) : line;
  const to = ev.shiftKey && last ? Math.max(last, line) : line;
  last = line;
  try {
    await copyToClipboard(lines.value.slice(from - 1, to).join("\n"));
  } catch (e) {
    notifyError(e, "Could not copy");
    return;
  }
  clearFlash();
  for (const el of numbers().slice(from - 1, to)) el.parentElement?.classList.add("copied");
  said.value = from === to ? `Line ${from} copied` : `Lines ${from} to ${to} copied`;
  timer = setTimeout(() => {
    clearFlash();
    said.value = "";
  }, 1200);
}

/** Shift+click must not stretch a text selection. */
function onDown(ev: MouseEvent): void {
  if (ev.shiftKey && (ev.target as HTMLElement).closest(".sv-num")) ev.preventDefault();
}

/** One Tab stop for the whole gutter; the arrow keys move inside it. */
function onKey(ev: KeyboardEvent): void {
  const button = (ev.target as HTMLElement).closest<HTMLElement>(".sv-num");
  if (!button) return;
  const all = numbers();
  const at = Number(button.dataset.line) - 1;
  const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: all.length - 1 }[ev.key];
  if (to === undefined || !all[to]) return;
  ev.preventDefault();
  button.tabIndex = -1;
  all[to].tabIndex = 0;
  all[to].focus();
}

/** Copy the text as it is in the file, whatever the row layout adds. */
function onCopy(ev: ClipboardEvent): void {
  const sel = window.getSelection();
  if (!ev.clipboardData || !sel?.rangeCount || sel.isCollapsed) return;
  const range = sel.getRangeAt(0);
  if (!root.value?.contains(range.commonAncestorContainer)) return;
  ev.clipboardData.setData("text/plain", range.toString());
  ev.preventDefault();
}

watch(
  () => props.source,
  () => {
    last = 0;
    clearFlash();
  },
);
onBeforeUnmount(() => clearTimeout(timer));
</script>

<template>
  <div class="source-view" :style="{ '--sv-digits': digits }">
    <!-- Escaped line by line in lib/sourceView. -->
    <!-- eslint-disable vue/no-v-html -->
    <div
      ref="root"
      class="sv-lines"
      data-pawn-anchor-root
      @click="onClick"
      @mousedown="onDown"
      @keydown="onKey"
      @copy="onCopy"
      v-html="html"
    />
    <!-- eslint-enable vue/no-v-html -->
    <div class="sv-said" role="status">{{ said }}</div>
  </div>
</template>

<style scoped>
.source-view {
  position: relative;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  background: var(--pawn-bg);
  font-family: var(--pawn-mono);
  font-size: 0.84rem;
  line-height: 1.65;
  overflow: hidden;
}
.sv-lines {
  /* The gutter is one strip, also beside wrapped lines. */
  background: linear-gradient(var(--pawn-code-bg), var(--pawn-code-bg)) 0 0 / calc(var(--sv-digits) * 1ch + 26px) 100% no-repeat;
}
.sv-lines :deep(.sv-row) {
  display: flex;
  align-items: stretch;
}
.sv-lines :deep(.sv-row:first-child > *) {
  padding-top: 8px;
}
.sv-lines :deep(.sv-row:last-child > *) {
  padding-bottom: 8px;
}
.sv-lines :deep(.sv-row:hover) {
  background: var(--pawn-hover);
}
.sv-lines :deep(.sv-num) {
  flex: none;
  width: calc(var(--sv-digits) * 1ch + 26px);
  padding: 0 10px 0 0;
  border: 0;
  border-right: 1px solid var(--pawn-border);
  background: none;
  color: var(--pawn-muted);
  font: inherit;
  text-align: right;
  vertical-align: top;
  display: flex;
  justify-content: flex-end;
  align-items: flex-start;
  cursor: copy;
  user-select: none;
}
.sv-lines :deep(.sv-num::before) {
  content: attr(data-line);
  font-variant-numeric: tabular-nums;
}
.sv-lines :deep(.sv-num:hover),
.sv-lines :deep(.sv-num:focus-visible) {
  color: var(--pawn-ed-heading);
  background: var(--pawn-active);
}
.sv-lines :deep(.sv-num:focus-visible) {
  outline: 2px solid var(--pawn-ed-heading);
  outline-offset: -2px;
}
.sv-lines :deep(.sv-code) {
  flex: 1 1 0;
  min-width: 0;
  padding: 0 14px 0 12px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  tab-size: 4;
}
.sv-lines :deep(.sv-row.copied) {
  background: var(--pawn-active);
}
.sv-lines :deep(.sv-row.copied .sv-num) {
  color: var(--pawn-ok);
}
.sv-lines :deep(.sv-row.copied .sv-num::before) {
  content: "✓";
}
.sv-said {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
}
.sv-lines :deep(.sx-heading) {
  color: var(--pawn-ed-heading);
  font-weight: 700;
}
.sv-lines :deep(.sx-strong) {
  font-weight: 700;
}
.sv-lines :deep(.sx-em) {
  font-style: italic;
}
.sv-lines :deep(.sx-strike) {
  text-decoration: line-through;
}
.sv-lines :deep(.sx-link),
.sv-lines :deep(.sx-key) {
  color: var(--pawn-ed-link);
}
.sv-lines :deep(.sx-code),
.sv-lines :deep(.sx-atom) {
  color: var(--pawn-ed-code);
}
.sv-lines :deep(.sx-quote) {
  color: var(--pawn-muted);
  font-style: italic;
}
.sv-lines :deep(.sx-mark) {
  color: var(--pawn-ed-mark);
}
</style>
