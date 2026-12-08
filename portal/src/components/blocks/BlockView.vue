<script setup lang="ts">
// One `pawn-block` fence from an answer or a note: a live pulse feed, a
// sortable/filterable table, a chart, a row of numbers, or a map of a phone's
// places (lib/markdown.ts).
import { computed } from "vue";
import { guessColumns, toTime, type BlockColumn, type BlockColumnType } from "@/lib/blocks";
import type { BlockSpec } from "@/lib/markdown";
import DataTable from "./DataTable.vue";
import MiniChart from "./MiniChart.vue";
import PlacesMap from "@/components/places/PlacesMap.vue";
import PulseBlock from "./PulseBlock.vue";
import StatTile from "./StatTile.vue";

const props = withDefaults(defineProps<{ spec: BlockSpec; chatId?: string }>(), { chatId: "" });

const TYPES: BlockColumnType[] = ["title", "text", "number", "link", "date", "image", "tag"];

const table = computed(() => {
  if (props.spec.type !== "table") return null;
  const rows = props.spec.rows.map((r, i) => ({ __key: String(i), ...r }));
  const guessed = guessColumns(rows);
  let columns: BlockColumn[] = guessed;
  if (props.spec.columns?.length) {
    columns = props.spec.columns.map((c) => {
      const col = typeof c === "string" ? { field: c } : c;
      const g = guessed.find((x) => x.field === col.field);
      const type = TYPES.includes(col.type as BlockColumnType) ? (col.type as BlockColumnType) : (g?.type ?? "text");
      return { field: col.field, label: col.label || col.field, type };
    });
  }
  // A "title" column links to a url/link field when there is one.
  const link = guessed.find((c) => c.type === "link")?.field ?? null;
  const titled = columns.findIndex((c) => ["title", "name"].includes(c.field.toLowerCase()) && c.type === "text");
  if (titled >= 0) columns[titled] = { ...columns[titled], type: "title", link };
  const sort = props.spec.sort ? { field: props.spec.sort.replace(/^-/, ""), desc: props.spec.sort.startsWith("-") } : null;
  return { rows, columns, sort };
});

const chart = computed(() => {
  if (props.spec.type !== "chart") return null;
  const points = props.spec.points
    .map((p, i) => {
      const raw = p.t ?? p.x;
      const t = typeof raw === "number" ? raw : toTime(raw);
      return { t: Number.isFinite(t) ? t : i, v: Number(p.v ?? p.y) };
    })
    .filter((p) => Number.isFinite(p.v));
  return { points, kind: props.spec.kind === "bar" ? ("bar" as const) : ("line" as const), label: props.spec.label ?? "" };
});
</script>

<template>
  <div class="pawn-block-view">
    <PulseBlock
      v-if="spec.type === 'pulse'"
      :pulse-id="spec.pulse"
      :mode="spec.mode === 'full' ? 'full' : 'compact'"
      :status="(spec.status as never) || undefined"
      :chat-id="chatId"
      max-height="420px"
    />
    <template v-else-if="table">
      <div v-if="spec.type === 'table' && spec.title" class="caption">{{ spec.title }}</div>
      <DataTable :columns="table.columns" :rows="table.rows" :sort="table.sort" max-height="420px" dense />
    </template>
    <MiniChart v-else-if="chart" :points="chart.points" :kind="chart.kind" :label="chart.label" :width="520" :height="90" />
    <PlacesMap
      v-else-if="spec.type === 'map'"
      :device="spec.device ?? ''"
      :from="spec.trace?.from ?? null"
      :to="spec.trace?.to ?? null"
      :points="spec.points ?? []"
      :title="spec.title ?? ''"
    />
    <div v-else-if="spec.type === 'stat'" class="row q-gutter-xs">
      <StatTile v-for="(it, i) in spec.items" :key="i" :label="it.label" :value="it.value" :hint="it.hint ?? ''" />
    </div>
  </div>
</template>

<style scoped>
.pawn-block-view {
  margin: 8px 0;
  max-width: 100%;
  overflow-x: auto;
}
.caption {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--pawn-muted);
  margin-bottom: 4px;
}
</style>
