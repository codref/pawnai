<script setup lang="ts">
// A data table block: click a header to sort, type to filter every column,
// per-column filters (contains / number range), show/hide columns, pick rows.
// Typed cells: title (linked), link (host), number (+ sparkline), date
// (relative), image, tag. Generic over rows; pulses feed it through
// lib/pulseDisplay.ts, `pawn-block` fences through MarkdownView.
import { computed, ref, watch } from "vue";
import {
  filterRows,
  formatNumber,
  hostOf,
  isUrl,
  sortRows,
  type BlockColumn,
  type ColumnFilter,
  type Row,
} from "@/lib/blocks";
import { fullTime, relativeTime } from "@/lib/time";
import Sparkline from "./Sparkline.vue";

const props = withDefaults(
  defineProps<{
    columns: BlockColumn[];
    rows: Row[];
    rowKey?: string;
    sort?: { field: string | null; desc: boolean } | null;
    rowClass?: (row: Row) => string | Record<string, boolean>;
    selectable?: boolean;
    searchable?: boolean;
    maxHeight?: string;
    pageSize?: number;
    dense?: boolean;
    emptyText?: string;
  }>(),
  {
    rowKey: "__key",
    sort: null,
    rowClass: undefined,
    selectable: false,
    searchable: true,
    maxHeight: "",
    pageSize: 100,
    dense: false,
    emptyText: "Nothing here.",
  },
);

const emit = defineEmits<{
  /** A plain click on a link cell (preview it); modifier clicks open the browser. */
  (e: "open", row: Row, url: string): void;
  /** A link was opened in the browser (modifier / middle click). */
  (e: "visit", row: Row, url: string): void;
  (e: "update:sort", sort: { field: string; desc: boolean }): void;
  (e: "update:hidden", hidden: string[]): void;
  (e: "selection", keys: string[]): void;
}>();

defineSlots<{
  /** Badges before the title cell (NEW, ALERT…). */
  badges?: (p: { row: Row }) => unknown;
  /** The last column: row actions. */
  actions?: (p: { row: Row }) => unknown;
  /** Extra toolbar buttons (left of the column menu). */
  toolbar?: (p: { shown: number; total: number; selected: string[] }) => unknown;
}>();

const search = ref("");
const filters = ref<Record<string, ColumnFilter>>({});
const sortField = ref<string | null>(props.sort?.field ?? null);
const sortDesc = ref(props.sort?.desc ?? true);
const hidden = ref<string[]>(props.columns.filter((c) => c.hidden).map((c) => c.field));
const selected = ref<string[]>([]);
const limit = ref(props.pageSize);

watch(
  () => props.sort,
  (s) => {
    if (s?.field) {
      sortField.value = s.field;
      sortDesc.value = s.desc;
    }
  },
);
watch(
  () => props.columns.map((c) => `${c.field}:${c.hidden ? 1 : 0}`).join(","),
  () => {
    hidden.value = props.columns.filter((c) => c.hidden).map((c) => c.field);
  },
);

const visible = computed(() => props.columns.filter((c) => !hidden.value.includes(c.field)));
const sortColumn = computed(() => props.columns.find((c) => c.field === sortField.value));
const filtered = computed(() => filterRows(props.rows, visible.value, search.value, filters.value));
const sorted = computed(() => sortRows(filtered.value, sortColumn.value, sortDesc.value));
const page = computed(() => sorted.value.slice(0, limit.value));
const activeFilters = computed(
  () =>
    Object.entries(filters.value).filter(([, f]) => !!f.contains?.trim() || f.min != null || f.max != null).length,
);

function keyOf(row: Row): string {
  return String(row[props.rowKey] ?? "");
}

function toggleSort(c: BlockColumn): void {
  if (sortField.value === c.field) sortDesc.value = !sortDesc.value;
  else {
    sortField.value = c.field;
    sortDesc.value = c.type === "number" || c.type === "date";
  }
  emit("update:sort", { field: c.field, desc: sortDesc.value });
}

function toggleColumn(field: string): void {
  hidden.value = hidden.value.includes(field) ? hidden.value.filter((f) => f !== field) : [...hidden.value, field];
  emit("update:hidden", hidden.value);
}

function filterFor(field: string): ColumnFilter {
  if (!filters.value[field]) filters.value = { ...filters.value, [field]: { contains: "", min: null, max: null } };
  return filters.value[field];
}

function clearFilters(): void {
  filters.value = {};
  search.value = "";
}

function toggleRow(row: Row): void {
  const k = keyOf(row);
  selected.value = selected.value.includes(k) ? selected.value.filter((x) => x !== k) : [...selected.value, k];
  emit("selection", selected.value);
}

const allPicked = computed(() => page.value.length > 0 && page.value.every((r) => selected.value.includes(keyOf(r))));

function toggleAll(): void {
  selected.value = allPicked.value ? [] : page.value.map(keyOf);
  emit("selection", selected.value);
}

function clearSelection(): void {
  selected.value = [];
  emit("selection", []);
}

defineExpose({ clearSelection });

function linkOf(row: Row, c: BlockColumn): string | null {
  if (c.type === "title") return c.link && isUrl(row[c.link]) ? (row[c.link] as string) : null;
  return isUrl(row[c.field]) ? (row[c.field] as string) : null;
}

function onLink(ev: MouseEvent, row: Row, url: string): void {
  if (ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) {
    emit("visit", row, url);
    return;
  }
  ev.preventDefault();
  emit("open", row, url);
}

function text(value: unknown): string {
  if (value === null || value === undefined) return "";
  return typeof value === "string" ? value : JSON.stringify(value);
}

function spark(row: Row, field: string): number[] {
  const h = row.__history as Record<string, number[]> | undefined;
  return h?.[field] ?? [];
}
</script>

<template>
  <div class="pawn-datatable" :class="{ dense }">
    <div class="toolbar row items-center no-wrap q-gutter-x-xs">
      <q-input
        v-if="searchable"
        v-model="search"
        dense
        borderless
        clearable
        placeholder="Filter…"
        class="search col"
        input-class="search-input"
      >
        <template #prepend><q-icon name="filter_list" size="16px" /></template>
      </q-input>
      <span class="count text-caption">
        {{ filtered.length === rows.length ? rows.length : `${filtered.length} / ${rows.length}` }}
      </span>
      <q-btn v-if="activeFilters || search" flat dense round size="sm" icon="filter_alt_off" @click="clearFilters">
        <q-tooltip>Clear filters</q-tooltip>
      </q-btn>
      <slot name="toolbar" :shown="filtered.length" :total="rows.length" :selected="selected" />
      <q-btn flat dense round size="sm" icon="view_column" aria-label="Columns">
        <q-tooltip>Columns</q-tooltip>
        <q-menu anchor="bottom right" self="top right">
          <q-list dense style="min-width: 180px">
            <q-item v-for="c in columns" :key="c.field" clickable @click="toggleColumn(c.field)">
              <q-item-section side>
                <q-icon :name="hidden.includes(c.field) ? 'check_box_outline_blank' : 'check_box'" size="18px" />
              </q-item-section>
              <q-item-section>{{ c.label }}</q-item-section>
              <q-item-section side class="text-caption text-muted">{{ c.type }}</q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
    </div>

    <div class="scroll pawn-scroll" :style="maxHeight ? { maxHeight } : undefined">
      <table>
        <thead>
          <tr>
            <th v-if="selectable" class="pick">
              <q-checkbox dense size="xs" :model-value="allPicked" @update:model-value="toggleAll" />
            </th>
            <th
              v-for="c in visible"
              :key="c.field"
              :class="[`t-${c.type}`, { sorted: sortField === c.field }]"
              :aria-sort="sortField === c.field ? (sortDesc ? 'descending' : 'ascending') : 'none'"
            >
              <span class="th row no-wrap items-center">
                <button type="button" class="sort" @click="toggleSort(c)">
                  {{ c.label }}
                  <q-icon
                    :name="sortField === c.field ? (sortDesc ? 'arrow_downward' : 'arrow_upward') : 'unfold_more'"
                    size="12px"
                    class="arrow"
                  />
                </button>
                <q-btn
                  flat
                  dense
                  round
                  size="xs"
                  icon="filter_alt"
                  class="colfilter"
                  :class="{ on: !!(filters[c.field]?.contains?.trim() || filters[c.field]?.min != null || filters[c.field]?.max != null) }"
                  :aria-label="`Filter ${c.label}`"
                >
                  <q-menu anchor="bottom left" self="top left">
                    <div class="q-pa-sm column q-gutter-y-xs" style="min-width: 200px">
                      <template v-if="c.type === 'number'">
                        <q-input
                          :model-value="filterFor(c.field).min ?? ''"
                          dense
                          outlined
                          type="number"
                          label="at least"
                          @update:model-value="(v) => (filterFor(c.field).min = v === '' || v === null ? null : Number(v))"
                        />
                        <q-input
                          :model-value="filterFor(c.field).max ?? ''"
                          dense
                          outlined
                          type="number"
                          label="at most"
                          @update:model-value="(v) => (filterFor(c.field).max = v === '' || v === null ? null : Number(v))"
                        />
                      </template>
                      <q-input
                        v-else
                        v-model="filterFor(c.field).contains"
                        dense
                        outlined
                        autofocus
                        clearable
                        :label="`${c.label} contains`"
                      />
                    </div>
                  </q-menu>
                </q-btn>
              </span>
            </th>
            <th v-if="$slots.actions" class="actions" />
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="row in page"
            :key="keyOf(row)"
            :class="[rowClass ? rowClass(row) : '', { picked: selected.includes(keyOf(row)) }]"
          >
            <td v-if="selectable" class="pick">
              <q-checkbox dense size="xs" :model-value="selected.includes(keyOf(row))" @update:model-value="toggleRow(row)" />
            </td>
            <td v-for="c in visible" :key="c.field" :class="`t-${c.type}`">
              <template v-if="c.type === 'title'">
                <span class="title-cell">
                  <slot name="badges" :row="row" />
                  <a
                    v-if="linkOf(row, c)"
                    class="ext-link title-link"
                    :href="linkOf(row, c)!"
                    target="_blank"
                    rel="noopener noreferrer"
                    :title="linkOf(row, c)!"
                    @click="onLink($event, row, linkOf(row, c)!)"
                    @auxclick="emit('visit', row, linkOf(row, c)!)"
                    >{{ text(row[c.field]) }}</a
                  >
                  <span v-else class="title-text">{{ text(row[c.field]) }}</span>
                  <span v-if="linkOf(row, c)" class="host">{{ hostOf(linkOf(row, c)) }}</span>
                </span>
              </template>
              <template v-else-if="c.type === 'link'">
                <a
                  v-if="isUrl(row[c.field])"
                  class="ext-link"
                  :href="row[c.field] as string"
                  target="_blank"
                  rel="noopener noreferrer"
                  :title="row[c.field] as string"
                  @click="onLink($event, row, row[c.field] as string)"
                  @auxclick="emit('visit', row, row[c.field] as string)"
                  >{{ hostOf(row[c.field]) }}</a
                >
                <span v-else>{{ text(row[c.field]) }}</span>
              </template>
              <template v-else-if="c.type === 'number'">
                <span class="num">{{ formatNumber(row[c.field]) }}</span>
                <Sparkline v-if="c.spark" :values="spark(row, c.field)" :label="c.label" class="q-ml-xs" />
              </template>
              <template v-else-if="c.type === 'date'">
                <span :title="fullTime(text(row[c.field]))">{{ row[c.field] ? relativeTime(text(row[c.field])) : "" }}</span>
              </template>
              <template v-else-if="c.type === 'image'">
                <img v-if="isUrl(row[c.field])" :src="row[c.field] as string" alt="" loading="lazy" class="thumb" />
              </template>
              <template v-else-if="c.type === 'tag'">
                <span v-if="text(row[c.field])" class="tag">{{ text(row[c.field]) }}</span>
              </template>
              <span v-else class="text" :title="text(row[c.field])">{{ text(row[c.field]) }}</span>
            </td>
            <td v-if="$slots.actions" class="actions">
              <slot name="actions" :row="row" />
            </td>
          </tr>
          <tr v-if="!page.length">
            <td :colspan="visible.length + (selectable ? 1 : 0) + ($slots.actions ? 1 : 0)" class="empty">
              {{ rows.length ? "No row matches the filters." : emptyText }}
            </td>
          </tr>
        </tbody>
      </table>
      <div v-if="sorted.length > page.length" class="more">
        <q-btn flat dense no-caps size="sm" :label="`Show ${Math.min(pageSize, sorted.length - page.length)} more`" @click="limit += pageSize" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.pawn-datatable {
  border: 1px solid var(--pawn-border);
  min-width: 0;
}
.toolbar {
  padding: 2px 6px;
  border-bottom: 1px solid var(--pawn-border);
  background: color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 4%, transparent);
}
.search :deep(.search-input) {
  font-size: 13px;
}
.count {
  color: var(--pawn-muted);
  font-family: var(--pawn-mono, monospace);
  white-space: nowrap;
}
.scroll {
  overflow: auto;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 13px;
}
thead th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: var(--pawn-bg, var(--q-dark-page));
  border-bottom: 1px solid var(--pawn-neon, var(--q-primary));
  text-align: left;
  font-weight: 500;
  white-space: nowrap;
  padding: 0 4px 0 8px;
}
.sort {
  border: 0;
  background: transparent;
  color: var(--pawn-muted);
  font: inherit;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 6px 0;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 2px;
}
th.sorted .sort {
  color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 50%, transparent);
}
.arrow {
  opacity: 0.5;
}
th.sorted .arrow {
  opacity: 1;
}
.colfilter {
  opacity: 0;
  color: var(--pawn-muted);
}
th:hover .colfilter,
.colfilter.on {
  opacity: 1;
}
.colfilter.on {
  color: var(--pawn-hot, var(--q-accent));
}
td {
  border-bottom: 1px solid color-mix(in srgb, var(--pawn-border) 60%, transparent);
  padding: 5px 8px;
  vertical-align: middle;
}
.dense td {
  padding: 3px 6px;
}
tbody tr:hover {
  background: var(--pawn-hover);
}
tbody tr.picked {
  background: var(--pawn-active);
}
td.t-number,
th.t-number {
  text-align: right;
  white-space: nowrap;
}
td.t-date,
td.t-link,
td.t-tag {
  white-space: nowrap;
}
td.t-title {
  min-width: 240px;
}
.title-cell {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  flex-wrap: wrap;
}
.title-link {
  color: inherit;
  text-decoration: none;
  border-bottom: 1px solid color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 40%, transparent);
}
.title-link:hover {
  color: var(--pawn-neon, var(--q-primary));
  border-bottom-color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 45%, transparent);
}
.title-link:visited {
  color: var(--pawn-muted);
}
.host {
  font-size: 11px;
  color: var(--pawn-muted);
  font-family: var(--pawn-mono, monospace);
}
td.t-link a {
  color: var(--pawn-neon, var(--q-primary));
  font-family: var(--pawn-mono, monospace);
  font-size: 12px;
  text-decoration: none;
}
.num {
  font-family: var(--pawn-mono, monospace);
}
.text {
  display: inline-block;
  max-width: 360px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  vertical-align: bottom;
}
.tag {
  font-size: 11px;
  padding: 1px 6px;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-chip);
}
.thumb {
  height: 36px;
  max-width: 64px;
  object-fit: cover;
  border: 1px solid var(--pawn-border);
}
td.pick,
th.pick {
  width: 28px;
  padding: 0 4px;
}
td.actions,
th.actions {
  width: 1%;
  white-space: nowrap;
  text-align: right;
  padding-right: 4px;
}
.empty {
  color: var(--pawn-muted);
  padding: 16px 8px;
}
.more {
  padding: 4px;
  text-align: center;
}
</style>
