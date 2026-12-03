<script setup lang="ts">
// A small line or bar chart over time (a pulse's runs). Inline SVG, no chart
// library: a label, the latest value, min/max ticks, hover readout.
import { computed, ref } from "vue";
import { bars, formatNumber, linePoints, type ChartPoint } from "@/lib/blocks";
import { fullTime, relativeTime } from "@/lib/time";

const props = withDefaults(
  defineProps<{ points: ChartPoint[]; kind?: "line" | "bar"; label: string; width?: number; height?: number }>(),
  { kind: "line", width: 220, height: 56 },
);

const values = computed(() => props.points.map((p) => p.v));
const finite = computed(() => values.value.filter((v) => Number.isFinite(v)));
const lo = computed(() => (finite.value.length ? Math.min(...finite.value) : 0));
const hi = computed(() => (finite.value.length ? Math.max(...finite.value) : 0));
const line = computed(() => linePoints(values.value, props.width, props.height, 3));
const area = computed(() => (line.value ? `3,${props.height - 3} ${line.value} ${props.width - 3},${props.height - 3}` : ""));
const barRects = computed(() => bars(values.value, props.width, props.height - 2));
const hover = ref<number | null>(null);
const shown = computed(() => {
  const i = hover.value ?? props.points.length - 1;
  return props.points[i] ?? null;
});

function onMove(ev: MouseEvent): void {
  const el = ev.currentTarget as SVGElement;
  const rect = el.getBoundingClientRect();
  const x = (ev.clientX - rect.left) / rect.width;
  hover.value = Math.max(0, Math.min(props.points.length - 1, Math.round(x * (props.points.length - 1))));
}
</script>

<template>
  <div class="pawn-minichart">
    <div class="head">
      <span class="label">{{ label }}</span>
      <span v-if="shown" class="value" :title="fullTime(new Date(shown.t).toISOString())">
        {{ formatNumber(shown.v) }}
        <span class="when">{{ relativeTime(new Date(shown.t).toISOString()) }}</span>
      </span>
    </div>
    <svg
      v-if="points.length"
      :width="width"
      :height="height"
      :viewBox="`0 0 ${width} ${height}`"
      preserveAspectRatio="none"
      class="plot"
      role="img"
      :aria-label="`${label}: ${formatNumber(lo)} to ${formatNumber(hi)}`"
      @mousemove="onMove"
      @mouseleave="hover = null"
    >
      <line class="grid" x1="0" :x2="width" :y1="height - 1" :y2="height - 1" />
      <template v-if="kind === 'bar'">
        <rect
          v-for="(b, i) in barRects"
          :key="i"
          :x="b.x"
          :y="b.y"
          :width="b.w"
          :height="Math.max(b.h, values[i] ? 1 : 0)"
          :class="{ on: hover === i }"
        />
      </template>
      <template v-else>
        <polygon :points="area" class="area" />
        <polyline :points="line" class="stroke" fill="none" />
      </template>
    </svg>
    <div v-else class="empty">no runs yet</div>
    <div v-if="points.length" class="ticks">
      <span>min {{ formatNumber(lo) }}</span><span>max {{ formatNumber(hi) }}</span>
    </div>
  </div>
</template>

<style scoped>
.pawn-minichart {
  border: 1px solid var(--pawn-border);
  padding: 6px 8px 4px;
  background: color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 4%, transparent);
  clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
  min-width: 0;
}
.head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.label {
  color: var(--pawn-muted);
}
.value {
  font-family: var(--pawn-mono, monospace);
  color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 50%, transparent);
}
.when {
  color: var(--pawn-muted);
  text-shadow: none;
  margin-left: 4px;
  text-transform: none;
  letter-spacing: 0;
}
.plot {
  display: block;
  width: 100%;
  margin-top: 4px;
  cursor: crosshair;
}
.grid {
  stroke: var(--pawn-border);
}
.stroke {
  stroke: var(--pawn-neon, var(--q-primary));
  stroke-width: 1.5;
  filter: drop-shadow(0 0 3px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 70%, transparent));
  vector-effect: non-scaling-stroke;
}
.area {
  fill: color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 12%, transparent);
}
rect {
  fill: color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 55%, transparent);
}
rect.on {
  fill: var(--pawn-hot, var(--q-accent));
}
.ticks {
  display: flex;
  justify-content: space-between;
  font-size: 10px;
  color: var(--pawn-muted);
  font-family: var(--pawn-mono, monospace);
}
.empty {
  font-size: 11px;
  color: var(--pawn-muted);
  padding: 12px 0;
}
</style>
