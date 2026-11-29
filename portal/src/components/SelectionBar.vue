<script setup lang="ts">
// Appears above a tree while rows are multi-selected (Ctrl/Shift-click).
defineProps<{ count: number; noun?: string }>();
defineEmits<{ (e: "delete"): void; (e: "clear"): void }>();
</script>

<template>
  <div v-if="count > 0" class="selection-bar row items-center no-wrap">
    <span class="col text-caption ellipsis-1">{{ count }} {{ noun ?? "selected" }}</span>
    <q-btn flat dense no-caps size="sm" color="negative" icon="delete" label="Delete" @click="$emit('delete')" />
    <q-btn flat dense round size="sm" icon="close" aria-label="Clear selection" @click="$emit('clear')">
      <q-tooltip>Clear selection (Esc)</q-tooltip>
    </q-btn>
  </div>
</template>

<style scoped>
.selection-bar {
  position: sticky;
  top: 0;
  z-index: 2;
  gap: 4px;
  padding: 2px 6px 2px 10px;
  background: var(--pawn-active);
  border-bottom: 1px solid var(--pawn-border);
}
</style>
