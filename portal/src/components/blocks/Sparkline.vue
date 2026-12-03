<script setup lang="ts">
// A tiny line of a value over time (an HN score, a price). Neon on the
// cyberpunk skin, theme ink elsewhere; up is ok-green, down is hot-pink.
import { computed } from "vue";
import { linePoints, trend } from "@/lib/blocks";

const props = withDefaults(defineProps<{ values: number[]; width?: number; height?: number; label?: string }>(), {
  width: 56,
  height: 16,
  label: "",
});

const points = computed(() => linePoints(props.values, props.width, props.height));
const dir = computed(() => trend(props.values));
const last = computed(() => {
  const p = points.value.split(" ").pop();
  return p ? p.split(",").map(Number) : null;
});
const title = computed(() => {
  const v = props.values.filter((x) => Number.isFinite(x));
  if (v.length < 2) return props.label;
  return `${props.label ? `${props.label}: ` : ""}${v[0]} → ${v[v.length - 1]} (${v.length} points)`;
});
</script>

<template>
  <svg
    v-if="values.length > 1"
    class="pawn-spark"
    :class="dir"
    :width="width"
    :height="height"
    :viewBox="`0 0 ${width} ${height}`"
    role="img"
    :aria-label="title"
  >
    <title>{{ title }}</title>
    <polyline :points="points" fill="none" stroke-width="1.4" stroke-linejoin="round" stroke-linecap="round" />
    <circle v-if="last" :cx="last[0]" :cy="last[1]" r="1.8" />
  </svg>
</template>

<style scoped>
.pawn-spark {
  vertical-align: middle;
  overflow: visible;
  --spark: var(--pawn-neon, var(--q-primary));
}
.pawn-spark.up {
  --spark: var(--pawn-ok, #21ba45);
}
.pawn-spark.down {
  --spark: var(--pawn-hot, var(--q-negative));
}
.pawn-spark polyline {
  stroke: var(--spark);
  filter: drop-shadow(0 0 2px color-mix(in srgb, var(--spark) 70%, transparent));
}
.pawn-spark circle {
  fill: var(--spark);
}
</style>
