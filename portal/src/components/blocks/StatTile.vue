<script setup lang="ts">
// One number with a label (entries, unread, new in the last run). Clickable
// when it filters something.
withDefaults(
  defineProps<{ label: string; value: string | number; hint?: string; tone?: "neon" | "hot" | "ok" | "muted"; active?: boolean }>(),
  { hint: "", tone: "neon", active: false },
);
defineEmits<{ (e: "click"): void }>();
</script>

<template>
  <button type="button" class="pawn-stat" :class="[tone, { active }]" :title="hint" @click="$emit('click')">
    <span class="value">{{ value }}</span>
    <span class="label">{{ label }}</span>
  </button>
</template>

<style scoped>
.pawn-stat {
  --tone: var(--pawn-neon, var(--q-primary));
  display: inline-flex;
  flex-direction: column;
  align-items: flex-start;
  min-width: 72px;
  padding: 4px 10px;
  border: 1px solid var(--pawn-border);
  border-left: 2px solid var(--tone);
  background: transparent;
  color: inherit;
  cursor: pointer;
  clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 0 100%);
  transition: background 0.12s, border-color 0.12s;
}
.pawn-stat:hover {
  background: var(--pawn-hover);
}
.pawn-stat.active {
  background: color-mix(in srgb, var(--tone) 14%, transparent);
  border-color: var(--tone);
}
.pawn-stat.hot {
  --tone: var(--pawn-hot, var(--q-accent));
}
.pawn-stat.ok {
  --tone: var(--pawn-ok, var(--q-positive));
}
.pawn-stat.muted {
  --tone: var(--pawn-muted);
}
.value {
  font-family: var(--pawn-mono, monospace);
  font-size: 16px;
  line-height: 1.1;
  color: var(--tone);
  text-shadow: 0 0 6px color-mix(in srgb, var(--tone) 45%, transparent);
}
.label {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--pawn-muted);
}
</style>
