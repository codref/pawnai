<script setup lang="ts" generic="T extends TreeItem">
// Flat, VS Code-style tree: chevrons, indentation and hover rows; indent
// guides only appear while the pointer is over the tree. Row content comes
// from the default slot; the component owns indentation, expand/collapse,
// lazy loading and selection highlighting.
//
// Drag and drop: rows re-emit dragover/drop with their node. A parent accepts
// a drag by calling preventDefault() in its row-dragover handler; the tree
// then highlights the row and opens a collapsed branch after a short hover.
//
// Multi-select: Ctrl/Cmd-click toggles a row, Shift-click picks the range from
// the last clicked row (Ctrl+Shift adds it). `picked` is v-model state owned by
// the parent; Delete emits `delete` and Esc clears. Dragging a picked row
// carries every picked key in the DND_MULTI payload.
import { computed, onBeforeUnmount, ref } from "vue";
import type { TreeItem } from "@/lib/tree";
import { DND_MULTI, leftElement, setDragLabel } from "@/lib/dnd";

const props = withDefaults(
  defineProps<{
    nodes: T[];
    expanded: string[];
    selected?: string | null;
    /** A secondary mark (e.g. the folder new files go to). */
    marked?: string | null;
    indent?: number;
    emptyLabel?: string;
    /** Keys of the multi-selection. */
    picked?: string[];
    /** Which rows can join the multi-selection (default: all). */
    pickable?: (node: T) => boolean;
  }>(),
  { selected: null, marked: null, indent: 14, emptyLabel: "", picked: () => [], pickable: undefined },
);
const emit = defineEmits<{
  (e: "update:expanded", value: string[]): void;
  (e: "select", node: T): void;
  (e: "lazy-load", node: T): void;
  (e: "update:picked", value: string[]): void;
  (e: "delete", keys: string[]): void;
  (e: "row-dragover", ev: DragEvent, node: T): void;
  (e: "row-drop", ev: DragEvent, node: T): void;
}>();

interface Row {
  node: T;
  depth: number;
  hasKids: boolean;
  open: boolean;
}

const expandedSet = computed(() => new Set(props.expanded));

const rows = computed<Row[]>(() => {
  const out: Row[] = [];
  const walk = (nodes: T[], depth: number) => {
    for (const node of nodes) {
      const kids = (node.children ?? []) as T[];
      const hasKids = Boolean(node.lazy || node.expandable || kids.length);
      const open = hasKids && expandedSet.value.has(node.key);
      out.push({ node, depth, hasKids, open });
      if (open) walk(kids, depth + 1);
    }
  };
  walk(props.nodes, 0);
  return out;
});

function toggle(row: Row): void {
  if (!row.hasKids) return;
  const key = row.node.key;
  if (row.open) {
    emit(
      "update:expanded",
      props.expanded.filter((k) => k !== key),
    );
  } else {
    emit("update:expanded", [...props.expanded, key]);
    if (row.node.lazy) emit("lazy-load", row.node);
  }
}

// ── multi-select ─────────────────────────────────────────────────────────
const pickedSet = computed(() => new Set(props.picked));
let anchorKey: string | null = null;

function canPick(node: T): boolean {
  return props.pickable ? props.pickable(node) : true;
}

function onRowClickCapture(ev: MouseEvent, row: Row): void {
  if ((ev.target as HTMLElement | null)?.closest(".tree-chevron")) return;
  const additive = ev.ctrlKey || ev.metaKey;
  if (!additive && !ev.shiftKey) {
    anchorKey = row.node.key;
    if (props.picked.length) emit("update:picked", []);
    return;
  }
  if (!canPick(row.node)) return;
  // Swallow the click so the row's own handler (open chat/file) stays quiet.
  ev.stopPropagation();
  ev.preventDefault();
  const key = row.node.key;
  if (ev.shiftKey) {
    const from = rows.value.findIndex((r) => r.node.key === (anchorKey ?? props.selected));
    const to = rows.value.findIndex((r) => r.node.key === key);
    const span =
      from < 0
        ? [row]
        : rows.value.slice(Math.min(from, to), Math.max(from, to) + 1).filter((r) => canPick(r.node));
    const keys = span.map((r) => r.node.key);
    emit("update:picked", additive ? [...new Set([...props.picked, ...keys])] : keys);
    if (from < 0) anchorKey = key;
  } else {
    anchorKey = key;
    emit(
      "update:picked",
      pickedSet.value.has(key) ? props.picked.filter((k) => k !== key) : [...props.picked, key],
    );
  }
}

function onRowDragStart(ev: DragEvent, row: Row): void {
  if (!ev.dataTransfer || props.picked.length < 2 || !pickedSet.value.has(row.node.key)) return;
  ev.dataTransfer.setData(DND_MULTI, JSON.stringify(props.picked));
  setDragLabel(ev, `${props.picked.length} items`);
}

function onClick(row: Row): void {
  if (row.hasKids) toggle(row);
  emit("select", row.node);
}

// ── drag and drop ────────────────────────────────────────────────────────
const AUTO_EXPAND_MS = 600;
const overKey = ref<string | null>(null);
let expandTimer: ReturnType<typeof setTimeout> | undefined;

function onRowDragOver(ev: DragEvent, row: Row): void {
  emit("row-dragover", ev, row.node);
  if (!ev.defaultPrevented) return;
  if (overKey.value === row.node.key) return;
  overKey.value = row.node.key;
  clearTimeout(expandTimer);
  if (row.hasKids && !row.open) expandTimer = setTimeout(() => toggle(row), AUTO_EXPAND_MS);
}

function onRowDragLeave(ev: DragEvent, row: Row): void {
  if (overKey.value !== row.node.key || !leftElement(ev)) return;
  overKey.value = null;
  clearTimeout(expandTimer);
}

function onRowDrop(ev: DragEvent, row: Row): void {
  overKey.value = null;
  clearTimeout(expandTimer);
  emit("row-drop", ev, row.node);
}

function endDrag(): void {
  overKey.value = null;
  clearTimeout(expandTimer);
}
window.addEventListener("dragend", endDrag);
window.addEventListener("drop", endDrag);
onBeforeUnmount(() => {
  window.removeEventListener("dragend", endDrag);
  window.removeEventListener("drop", endDrag);
  clearTimeout(expandTimer);
});

function onKey(ev: KeyboardEvent, row: Row): void {
  if (ev.key === "Escape" && props.picked.length) {
    emit("update:picked", []);
  } else if ((ev.key === "Delete" || ev.key === "Backspace") && !ev.ctrlKey && !ev.metaKey) {
    const keys = props.picked.length ? props.picked : canPick(row.node) ? [row.node.key] : [];
    if (keys.length) {
      ev.preventDefault();
      emit("delete", keys);
    }
  } else if (ev.key === "Enter" || ev.key === " ") {
    ev.preventDefault();
    onClick(row);
  } else if (ev.key === "ArrowRight" && row.hasKids && !row.open) {
    toggle(row);
  } else if (ev.key === "ArrowLeft" && row.open) {
    toggle(row);
  }
}
</script>

<template>
  <div class="tree-list" role="tree" :style="{ '--indent': `${indent}px` }">
    <div
      v-for="row in rows"
      :key="row.node.key"
      class="tree-row"
      :class="{ selected: selected === row.node.key, picked: pickedSet.has(row.node.key), marked: marked === row.node.key, 'drop-into': overKey === row.node.key }"
      :style="{ '--depth': row.depth }"
      role="treeitem"
      :aria-expanded="row.hasKids ? row.open : undefined"
      tabindex="0"
      @click.capture="onRowClickCapture($event, row)"
      @click="onClick(row)"
      @dragstart="onRowDragStart($event, row)"
      @keydown="onKey($event, row)"
      @dragover="onRowDragOver($event, row)"
      @dragleave="onRowDragLeave($event, row)"
      @drop="onRowDrop($event, row)"
    >
      <span class="tree-chevron" @click.stop="toggle(row)">
        <svg v-if="row.hasKids" viewBox="0 0 16 16" :class="{ open: row.open }" aria-hidden="true">
          <path d="M6 4l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      </span>
      <div class="tree-content">
        <slot :node="row.node" :depth="row.depth" :open="row.open" />
      </div>
    </div>
    <div v-if="!rows.length && emptyLabel" class="text-caption text-muted q-pa-sm">{{ emptyLabel }}</div>
  </div>
</template>

<style scoped>
.tree-list {
  padding: 2px 6px 2px 4px;
  --guide: transparent;
}
.tree-list:hover {
  --guide: var(--pawn-guide);
}
.tree-row {
  display: flex;
  align-items: center;
  min-height: 28px;
  padding-left: calc(var(--depth) * var(--indent) + 2px);
  padding-right: 4px;
  border-radius: 6px;
  position: relative;
  cursor: pointer;
  user-select: none;
  outline: none;
  /* Indent guides: one faint line per ancestor level, centered on its chevron. */
  background-image: repeating-linear-gradient(
    90deg,
    transparent 0,
    transparent calc(var(--indent) / 2 + 2px),
    var(--guide) calc(var(--indent) / 2 + 2px),
    var(--guide) calc(var(--indent) / 2 + 3px),
    transparent calc(var(--indent) / 2 + 3px),
    transparent var(--indent)
  );
  background-size: calc(var(--depth) * var(--indent)) 100%;
  background-repeat: no-repeat;
  transition: background-color 0.1s;
}
.tree-row:hover {
  background-color: var(--pawn-hover);
}
.tree-row:focus-visible {
  box-shadow: inset 0 0 0 1px var(--q-primary);
}
.tree-row.selected {
  background-color: var(--pawn-active);
  color: var(--q-primary);
}
.tree-row.picked {
  background-color: var(--pawn-active);
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--q-primary) 45%, transparent);
}
.tree-row.marked::after {
  content: "";
  position: absolute;
  left: 0;
  top: 5px;
  bottom: 5px;
  width: 2px;
  border-radius: 1px;
  background: var(--q-primary);
  opacity: 0.7;
}
.tree-chevron {
  flex: none;
  width: 16px;
  height: 16px;
  margin-right: 2px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--pawn-muted);
}
.tree-chevron svg {
  width: 14px;
  height: 14px;
  transition: transform 0.12s ease;
}
.tree-chevron svg.open {
  transform: rotate(90deg);
}
.tree-content {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
}
</style>
