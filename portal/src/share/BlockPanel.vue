<script setup lang="ts">
// Inline pawn-blocks only (table, chart, stat): their data is in the document.
import { computed } from "vue";
import type { BlockSpec } from "@/lib/markdown";

const props = defineProps<{ spec: BlockSpec }>();

const table = computed(() => {
  if (props.spec.type !== "table") return null;
  const { rows, columns } = props.spec;
  const cols = columns?.length
    ? columns.map((c) => (typeof c === "string" ? { field: c, label: c } : { field: c.field, label: c.label ?? c.field }))
    : Object.keys(rows[0] ?? {}).map((k) => ({ field: k, label: k }));
  return { cols, rows: rows.slice(0, 200) };
});

const bars = computed(() => {
  if (props.spec.type !== "chart") return [];
  const points = props.spec.points.map((p) => ({ label: String(p.t ?? p.x ?? ""), value: Number(p.v ?? p.y ?? 0) }));
  const top = Math.max(1, ...points.map((p) => Math.abs(p.value)));
  return points.slice(-60).map((p) => ({ ...p, height: Math.max(2, (Math.abs(p.value) / top) * 100) }));
});
</script>

<template>
  <div v-if="table" class="dd-scroll">
    <table>
      <thead>
        <tr>
          <th v-for="c in table.cols" :key="c.field">{{ c.label }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(row, i) in table.rows" :key="i">
          <td v-for="c in table.cols" :key="c.field">{{ row[c.field] }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div v-else-if="spec.type === 'stat'" class="dd-stats">
    <div v-for="(s, i) in spec.items" :key="i" class="dd-stat">
      <span>{{ s.label }}</span><b>{{ s.value }}</b>
    </div>
  </div>
  <div v-else-if="spec.type === 'chart'" class="dd-bars" role="img" :aria-label="spec.label || 'chart'">
    <i v-for="(b, i) in bars" :key="i" :style="{ height: b.height + '%' }" :title="`${b.label}: ${b.value}`" />
  </div>
  <p v-else class="dd-muted">(live block not shared)</p>
</template>
