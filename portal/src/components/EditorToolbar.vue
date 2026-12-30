<script setup lang="ts">
// Formatting bar of the note editor. Buttons never take the focus from the text.
defineProps<{ lineNumbers: boolean }>();
const emit = defineEmits<{ run: [id: string]; "update:lineNumbers": [value: boolean] }>();

const GROUPS: { id: string; icon: string; label: string; keys?: string }[][] = [
  [
    { id: "undo", icon: "undo", label: "Undo", keys: "Ctrl+Z" },
    { id: "redo", icon: "redo", label: "Redo", keys: "Ctrl+Y" },
  ],
  [
    { id: "h1", icon: "looks_one", label: "Heading 1", keys: "Ctrl+Alt+1" },
    { id: "h2", icon: "looks_two", label: "Heading 2", keys: "Ctrl+Alt+2" },
    { id: "h3", icon: "looks_3", label: "Heading 3", keys: "Ctrl+Alt+3" },
  ],
  [
    { id: "bold", icon: "format_bold", label: "Bold", keys: "Ctrl+B" },
    { id: "italic", icon: "format_italic", label: "Italic", keys: "Ctrl+I" },
    { id: "strike", icon: "strikethrough_s", label: "Strikethrough", keys: "Ctrl+Shift+X" },
    { id: "code", icon: "code", label: "Inline code", keys: "Ctrl+E" },
  ],
  [
    { id: "bullet", icon: "format_list_bulleted", label: "Bullet list" },
    { id: "ordered", icon: "format_list_numbered", label: "Numbered list" },
    { id: "task", icon: "checklist", label: "Task list (Ctrl+Enter ticks a task)" },
    { id: "quote", icon: "format_quote", label: "Quote" },
  ],
  [
    { id: "link", icon: "link", label: "Link", keys: "Ctrl+Alt+K" },
    { id: "wiki", icon: "note_add", label: "Link to a note", keys: "[[" },
    { id: "block", icon: "data_object", label: "Code block" },
    { id: "table", icon: "table_chart", label: "Table" },
  ],
];
</script>

<template>
  <div class="ed-bar" role="toolbar" aria-label="Formatting" @mousedown.prevent>
    <div class="ed-tools">
      <div v-for="(group, i) in GROUPS" :key="i" class="ed-group">
        <button v-for="b in group" :key="b.id" type="button" class="ed-btn" :aria-label="b.label" @click="emit('run', b.id)">
          <q-icon :name="b.icon" />
          <q-tooltip :delay="400">{{ b.label }}<template v-if="b.keys"> · {{ b.keys }}</template></q-tooltip>
        </button>
      </div>
    </div>
    <button type="button" class="ed-btn" aria-label="Find and replace" @click="emit('run', 'find')">
      <q-icon name="search" />
      <q-tooltip :delay="400">Find and replace · Ctrl+F</q-tooltip>
    </button>
    <button
      type="button"
      class="ed-btn"
      :class="{ on: lineNumbers }"
      :aria-pressed="lineNumbers"
      aria-label="Line numbers"
      @click="emit('update:lineNumbers', !lineNumbers)"
    >
      <q-icon name="tag" />
      <q-tooltip :delay="400">Line numbers; click one to copy its line</q-tooltip>
    </button>
    <slot />
  </div>
</template>

<style scoped>
.ed-bar {
  flex: none;
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 3px 10px;
  border-bottom: 1px solid var(--pawn-border);
}
/* Only the formatting part scrolls; the view switches stay in reach. */
.ed-tools {
  flex: 1 1 0;
  min-width: 0;
  display: flex;
  overflow-x: auto;
  scrollbar-width: none;
}
.ed-group {
  display: flex;
  flex: none;
  gap: 1px;
  padding-right: 5px;
  margin-right: 3px;
  border-right: 1px solid var(--pawn-border);
}
.ed-group:last-of-type {
  border-right: 0;
}
.ed-bar :deep(.ed-btn) {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border: 0;
  border-radius: 5px;
  background: none;
  color: var(--pawn-muted);
  font-size: 18px;
  cursor: pointer;
}
.ed-bar :deep(.ed-btn:hover) {
  background: var(--pawn-hover);
  color: var(--pawn-ed-heading);
}
.ed-bar :deep(.ed-btn.on) {
  background: var(--pawn-active);
  color: var(--pawn-ed-heading);
}
.ed-bar :deep(.ed-btn:focus-visible) {
  outline: 2px solid var(--pawn-ed-heading);
  outline-offset: -2px;
}
body.pawn-skin-cyberpunk .ed-bar :deep(.ed-btn) {
  border-radius: 0;
}
</style>
